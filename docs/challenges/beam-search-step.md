### [beam-search-step](https://leetgpu.com/challenges/beam-search-step)

**官方 T4 实测**（2026-11-30）：优化版通过全部测试，耗时 **0.40 ms**，提交时位于第 **87.5** 百分位。
*环境: CUDA*

对 `B` 个独立序列各自的 `K` 条活跃束与词表大小 `V` 的下一词元对数概率展开全部 `K * V` 个候选（分数 `cand[b, k, v] = beam_scores[b, k] + token_logprobs[b, k, v]`），在每个批次内按分数从高到低选出前 `K` 个候选，分别写出累积新分数 `new_beam_scores`、父束下标 `parent_beam_indices` 和词元下标 `next_tokens`。

用官方样例（`B = 1, K = 2, V = 4`，`beam_scores = [[-0.5, -1.0]]`，`token_logprobs = [[[-0.3, -1.2, -2.0, -2.5], [-0.4, -0.1, -1.6, -3.2]]]`）走一遍：

- **第 0 条父束展开**：给 `[-0.3, -1.2, -2.0, -2.5]` 统一加上 `-0.5`，得到 `[-0.8, -1.7, -2.5, -3.0]`。
- **第 1 条父束展开**：给 `[-0.4, -0.1, -1.6, -3.2]` 统一加上 `-1.0`，得到 `[-1.4, -1.1, -2.6, -4.2]`。
- **挑出前 `K = 2` 大**：全部 8 个候选里最高的是 `-0.8`（来自父束 `0`、词元 `0`），第二高的是 `-1.1`（来自父束 `1`、词元 `1`），因此输出 `new_beam_scores = [[-0.8, -1.1]]`、`parent_beam_indices = [[0, 1]]`、`next_tokens = [[0, 1]]`。

> baseline

每个线程块负责一个批次 `b`，循环 `K` 轮扫描整张 `K * V` 候选表：每轮跳过已选中的 `(k, v)` 位置，在共享内存（shared memory，线程块内高速片上内存）里折半归约出当前最高分及其对应的父束与词元下标。

```cuda
for (int sel = 0; sel < K; ++sel) {
  float best_v = -INFINITY;
  int best_i = kv;
  for (int idx = tid; idx < kv; idx += kThreads) {
    int k = idx / V, v = idx - k * V;
    if (!already_picked(k, v, sel)) {
      float score = b_scores[k] + b_logprobs[idx];
      if (best_i == kv || is_better(score, idx, best_v, best_i)) {
        best_v = score; best_i = idx;
      }
    }
  }
  // 共享内存折半归约选出第 sel 名写回 out_scores / out_parents / out_tokens
}
```

> optimized：首尾对齐剥离 `float4` 全覆盖 + 单点冷分支树形快筛 + 单屏障两级洗牌锦标赛

同一条父束 `(b, k)` 对全局前 `K` 名的贡献至多只有 `K` 个词元，且 `beam_scores[b, k]` 在整行内恒定。优化版将全流程收敛进**单次核函数启动**且仅流式扫描一遍词表：

- **任意词表长度首尾剥离实现全量 `float4` 向量化**：当词表长度 `V` 无法被 4 整除（如常见词表 `50,257`）时，不同行的起始地址相对 16 字节边界存在 `0..3` 个元素的偏移。核函数在每个切分段首尾剥离至多 3 个标量元素，使中间主体段无论 `V` 取何值都能严格命中 16 字节对齐的 128 位只读缓存加载 `__ldg`；热路径连续预取 4 个 `float4`（16 个词元）并用 `fmaxf` 树与当前第 `K` 名门槛比对，99% 以上的词元块在单条比较指令内快速跳过，同时采用单参数 `__launch_bounds__` 确保默认编译架构下零本地显存溢出。
- **单屏障两级线程束洗牌锦标赛**：先在 8 个线程束内部纯靠洗牌指令 `__shfl_down_sync` 选出各自有序的前 `K` 名写入共享内存，经全块唯一一次 `__syncthreads()` 后，再由 0 号线程束的前 8 条通道用 3 步子束洗牌合并出全块前 `K` 名并加上 `beam_scores[b, k]`，将块内同步屏障次数从 `2K` 次压缩至 `1` 次。
- **批次末块单线程束原子收尾**：各分块将前 `K` 名写入常驻二级缓存（L2 cache）的静态候选区并执行全局栅栏后递增 `g_batch_retired[b]`；批次 `b` 内最后到达的线程块由第 0 号线程束直接从二级缓存读取全部段内优胜者，通过零同步屏障的洗牌锦标赛合并写出排好序的三路输出（`K > 16` 时自动切至片上共享内存队列）。

```cuda
// 首尾剥离对齐至 16B 边界后，热路径 4 路 float4 预取 + fmaxf 树快筛，冷分支降序插入
const float m0 = vec4_max(q0), m1 = vec4_max(q1), m2 = vec4_max(q2), m3 = vec4_max(q3);
if (fmaxf(fmaxf(m0, m1), fmaxf(m2, m3)) >= top_v[kCap - 1]) {
  #pragma unroll 1
  for (int u = 0; u < 4; ++u) {
    const float4 q = (u == 0) ? q0 : ((u == 1) ? q1 : ((u == 2) ? q2 : q3));
    if (vec4_max(q) >= top_v[kCap - 1]) {
      const int base_v = v_vec_start + ((idx4 + u * kThreads) << 2);
      insert_register_topk<kCap>(top_v, top_i, q.x, base_v);
      insert_register_topk<kCap>(top_v, top_i, q.y, base_v + 1);
      insert_register_topk<kCap>(top_v, top_i, q.z, base_v + 2);
      insert_register_topk<kCap>(top_v, top_i, q.w, base_v + 3);
    }
  }
}
```

在官方性能测试规模 `B = 16, K = 8, V = 50,000`（`25.6 MB` 输入）下，本地 Tesla T4 刷空二级缓存实测中位耗时从基线 `8.46 ms` 降至 **`0.27 ms`**（`8.4589 ms -> 0.2688 ms`，提速 **`31.5x`**）。

完整代码：[`beam-search-step-baseline.cu`](../../solutions/reduction/beam-search-step-baseline.cu) · [`beam-search-step-opt.cu`](../../solutions/reduction/beam-search-step-opt.cu)
