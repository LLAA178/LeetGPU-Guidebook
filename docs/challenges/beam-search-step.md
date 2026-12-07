### [beam-search-step](https://leetgpu.com/challenges/beam-search-step)

**官方 T4 实测**（2026-12-08）：优化版通过全部测试，耗时 **0.21 ms**（较前版 `0.40 ms` 提速 **1.90x**），提交时位于第 **91.7** 百分位。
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

> optimized：同切片全父束降序联扫 + 首束前不相交束极值下界预剪枝 + 流式 `float4` 加载与单屏障洗牌锦标赛

若将每条父束 `(b, k)` 拆成独立线程块各自扫描词表，低分父束在不知道高分父束候选分布的情况下仍会对大量不可能进入全局前 `K` 名的词元执行寄存器队列插入，且每个词表切分段需要跑 `K` 次全块锦标赛并写出 `K * K` 个局部候选。优化版将全流程收敛进**单次核函数启动**，对主流长词表区间（`2 <= K <= 16, V >= 4,096`）按批次分配约 `128` 个词表切片线程块（`B = 16` 时每批次 `8` 个切分段，每块覆盖 `6,250` 个词元），采用同切片全父束联合扫描核 `beam_search_allbeams_slice_kernel`：

- **父束降序排列、首束前 8 束不相交极值下界预剪枝与同加法口径门槛过滤**：每个 `256` 线程块（`K = 8` 模板设置 `__launch_bounds__(256, 4)`，在 `-arch=sm_75` 下占 `61` 个寄存器、`584 B` 共享内存、`0` 溢出，单流式多处理器满配驻留 `4` 块 = `1,024` 线程；默认虚拟架构编译下占 `64` 个寄存器、`0` 溢出）负责批次 `b` 的一个词表切分段 `[v_start, v_end)` 内全部 `K` 条父束。块入口先在片上共享内存把 `K` 个 `beam_scores` 从高到低排序，优先扫描先验最高分父束 `ki = 0`。当 `K <= 8` 时，正式遍历 `ki = 0` 之前先由块内 `8` 个线程束各自抽样 `2` 组互不相交的 `float4`（共 `2,048` 个词元），用束内洗牌求出 `8` 个不相交子集各自的最大值并取这 `8` 个最大值的最小值作为初始严格下界 `cutoff`（`8` 个互不相交集合的各自最大值中的最小者必定小于或等于全集第 `8` 大元素），从而在首束扫描阶段即滤除约 `98%` 的冷分支寄存器插入；扫完首束后再对各线程的寄存器榜首 `top_v[0]` 执行一次 `8` 束不相交最大值之最小归约（`K > 8` 时回退完整单屏障块内第 `K` 名归约），以单次块同步刷新紧致下界（保留等值 `>= cutoff` 以严格维持并列分数按扁平下标 `k * V + v` 升序打破平局的确定性规则）。扫描全部父束时，热循环统一通过单一冷插入调用点配合单精度加法 `bs + q16_max >= fmaxf(top_v[kCap - 1], cutoff)` 在 `4` 路 `float4`（`16` 个词元）预取树入口快速跳过低分词元块（避免减法反推门槛引入单精度舍入偏差，同时消除主循环/尾循环双插入点造成的寄存器膨胀）。
- **任意词表长度首尾剥离与流式 `ld.global.cs.v4.f32` 向量化加载**：当词表长度 `V` 无法被 `4` 整除（如 `50,257`）时，不同父束行的起始地址相对 `16` 字节边界存在 `0..3` 个元素的偏移。核函数在每个切分段首尾剥离至多 `3` 个标量元素，使中间主体段无论 `V` 取何值都能严格命中 `16` 字节对齐的 `128` 位向量加载；在 SM 7.0+ 架构上对只读一遍的大体积 `token_logprobs`（`24.41 MiB` / `25.60 MB`）显式采用流式缓存提示 `ld.global.cs.v4.f32`，防止一次性词表流冲刷二级缓存中常驻的 `beam_scores` 与跨块归约缓冲。
- **单屏障两级洗牌锦标赛、批次末块单束收尾与动态工作区回退**：块内先在 `8` 个线程束内部靠 `__shfl_down_sync` 选出各自前 `K` 名写入共享内存，经一次 `__syncthreads()` 后由 `0` 号线程束合并出全块前 `K` 名写入候选区，并以 `__threadfence()` 配合 `atomicAdd(&batch_retired[b], 1u)` 选出该批次最后完成的线程块，由其 `0` 号线程束直接用零共享内存屏障的洗牌锦标赛写出最终排好序的三路输出并重置计数器；当 `B <= 64` 且 `K <= 32` 时直接复用零分配静态设备工作区（`8.00 MiB` / `8.39 MB`），当 `B > 64`（`K <= 32`）时按需动态分配候选缓冲，而当 `K > 32`（满足 `K * V <= INT_MAX` 的 `32` 位有符号扁平下标范围）时自动切入无固定 `K` 共享数组的动态位图归约核 `beam_search_general_k_kernel`（`34` 寄存器、`96 B` 共享内存、`0` 溢出）：

```cuda
// 流式加载 4 路 float4，首束与后续父束统一以同口径 FP32 加法下界剪枝并收束至单一寄存器插入点
const float cur_cut = fmaxf(top_v[kCap - 1], cutoff);
const float q16_max = fmaxf(fmaxf(vec4_max(q0), vec4_max(q1)),
                            fmaxf(vec4_max(q2), vec4_max(q3)));
if (bs + q16_max >= cur_cut) {
  #pragma unroll 1
  for (int u = 0; u < 4; ++u) {
    if (idx4 + u * kThreads < num_vec4) {
      const float4 q = (u == 0) ? q0 : ((u == 1) ? q1 : ((u == 2) ? q2 : q3));
      if (bs + vec4_max(q) >= fmaxf(top_v[kCap - 1], cutoff)) {
        const int flat0 = kv_off + v_vec_start + ((idx4 + u * kThreads) << 2);
        #pragma unroll 1
        for (int lane4 = 0; lane4 < 4; ++lane4) {
          const float qv = (lane4 == 0) ? q.x : ((lane4 == 1) ? q.y : ((lane4 == 2) ? q.z : q.w));
          if (bs + qv >= fmaxf(top_v[kCap - 1], cutoff))
            insert_register_topk<kCap>(top_v, top_i, bs + qv, flat0 + lane4);
        }
      }
    }
  }
}
```

在 Tesla T4 上针对官方性能测试规模 `B = 16, K = 8, V = 50,000`（`6,400,000` 个候选对数概率，输入体积 `24.41 MiB` / `25.60 MB`）三轮配对实测（全路径零寄存器溢出，`atol = 0` 逐位一致）：基线耗时 `8.46 ms`；按单束拆块的单核寄存器前 `K` 版热缓存中位为 `0.295 ms`（官方实测 `0.40 ms` / 第 `87.5` 百分位）；引入同切片全父束降序联扫后同分布标准正态父束热缓存耗时降至 `0.131 ms`，叠加首束前 `8` 束不相交极值下界预剪枝、流式 `ld.global.cs.v4.f32` 加载与单一插入点收束后进一步降至 **`0.114 ms`**（较单束拆块版提速 **`2.59x`**）；提交 LeetGPU 官方 Tesla T4 实测耗时从 `0.40 ms` 降至 **`0.21 ms`**，跃升至 **第 91.7 百分位**。

完整代码：[`beam-search-step-baseline.cu`](../../solutions/reduction/beam-search-step-baseline.cu) · [`beam-search-step-opt.cu`](../../solutions/reduction/beam-search-step-opt.cu)
