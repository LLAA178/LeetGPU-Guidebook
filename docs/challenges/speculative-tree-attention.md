### [speculative-tree-attention](https://leetgpu.com/challenges/speculative-tree-attention)

**官方 T4 实测**（2026-11-30）：优化版通过全部测试，耗时 **3.21 ms**，提交时位于第 **85.7** 百分位。
*环境: CUDA*

一句话：树状推测解码（Speculative Decoding）验证注意力要求每个树节点同时关注全部长度为 `P` 的共享上下文 KV Cache，以及它在候选树中从根到自身的祖先路径；优化的关键在于让同一批次的树节点共享读取上下文 `K_cache / V_cache`，并把稀疏的树祖先注意力与 Split-KV 归约融合在一起。

先看一个小例子：假设上下文有 `P = 1` 个 token，候选树有 `T = 3` 个节点，`parents = [-1, 0, 0]`（节点 0 接在上下文后，节点 1 和 2 都是节点 0 的子节点）。
- 节点 0 的可见范围是 `{ctx, 0}`；
- 节点 1 的可见范围是 `{ctx, 0, 1}`；
- 节点 2 的可见范围是 `{ctx, 0, 2}`。

如果按朴素做法逐节点独立算注意力，所有 `T` 个节点会把整份 `K_cache / V_cache` 重复读 `T` 遍；而当 `P = 8192, T = 64, H = 32, D = 128` 时，上下文 KV Cache 本身就超过 260 MB，重复访存会直接把带宽打满。

> baseline
```cuda
__global__ void speculative_tree_attention_baseline_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K_cache,
    const float* __restrict__ V_cache,
    const float* __restrict__ K_tree,
    const float* __restrict__ V_tree,
    const int* __restrict__ parents,
    float* __restrict__ output,
    int P, int T, int H, int D) {
  int warp_id = blockIdx.x * kWarpsPerBlock + (threadIdx.x / kWarpSize);
  int lane = threadIdx.x & (kWarpSize - 1);
  if (warp_id >= T * H) return;

  int t = warp_id / H;
  int h = warp_id % H;
  float scale = rsqrtf(static_cast<float>(D));

  // 每个 warp（32 个线程组成的执行单元）负责一个 (t, h)
  // 先在寄存器里缓存 Q[t, h, :]，再用在线 softmax 扫完 P 个上下文 token
  for (int p = 0; p < P; ++p) {
    ...
  }

  // 再沿 parents 指针向上回溯，只计算节点 t 及其祖先，跳过无关分支
  int cur = t;
  while (cur != -1) {
    ...
    cur = parents[cur];
  }
}
```

这一版逻辑很直观：每个 warp 负责一个 `(树节点 t, 注意力头 h)`，先用在线 softmax 扫描 `P` 个上下文 token，再沿 `parents` 链表只遍历 `t` 的祖先节点。它数值稳定且不需要额外显存，但每个 `(t, h)` 都独立读取整段上下文 KV Cache，导致 `K_cache / V_cache` 被重复读取 `T` 次。

> 优化点
- **共享前缀 KV 复用（`BM = 64`）**：把同一注意力头下的 `64` 个树节点查询 `Q` 打包到同一个线程块（CTA）内。每个上下文 KV 分块（`BN = 32`）只需从全局显存加载到 shared memory（片上共享内存）一次，即可同时服务 64 个树节点，把全局显存读取量直接压低到理论下界附近。
- **Split-KV 切分上下文**：当注意力头数 `H` 较小而上下文长度 `P` 很大时，把 `P` 切成多个分片并行计算，避免大量流多处理器闲置，随后再把各分片的部分和 `(m, l, O)` 归约合并。
- **Tensor Core 3-MMA 精度拆分**：对 `D = 128` 路径，将 FP32 的 `Q / K / V / P` 拆成高、低两个 FP16 分量（`x = x_hi + x_lo`），用 3 次 FP16 矩阵乘累加指令（Tensor Core，硬件矩阵计算单元）完成 `Q @ K^T` 与 `P @ V`，兼顾 FP32 级别精度与高计算吞吐；同时通过 `exp2f` 配合预缩放 `scale * log2(e)` 降低指数开销，并用 XOR swizzle 排布消除 shared memory 的 bank conflict（存储体冲突）。对其他维度或不支持该指令的架构，自动回退到完整的 SIMT 路径。
- **归约与树祖先注意力融合**：把稀疏的树节点注意力直接融合进 Split-KV 归约核函数。每个 warp 在合并完上下文分片后，顺着 `parents` 链只访问当前节点的祖先，完全跳过非祖先节点，也不给上下文主循环增加任何掩码分支开销。

> tensor core
```cuda
// 1) 上下文主循环：每个线程块处理 BM=64 个查询与一段 P 分片
//    Q_hi/Q_lo 常驻 shared memory，K/V 按 BN=32 分块复用同一块 shared memory
for (int p_base = p_start; p_base < p_end; p_base += kBN) {
  // float4 合并加载 K_cache 并拆分 FP16 hi/lo 写入 swizzle 后的 s_kv
  // 3-MMA 计算 S = Q @ K^T (16x32 / warp)
  // 寄存器内在线 softmax（exp2f + 4 线程 shuffle 归约），直接得到 P_hi/P_lo
  // float4 合并加载 V_cache，3-MMA 累加 O += P @ V
}

// 2) 融合核函数：合并各 Split-KV 分片，并沿 parents[] 只计算树祖先注意力
__global__ void reduce_splits_and_tree_attention_kernel(...) {
  // 合并 num_splits 个上下文分片的 (partial_m, partial_l, partial_O)
  // 沿 cur = parents[cur] 累加 K_tree / V_tree，最后除以 l 写回 output
}
```

完整代码：
- Baseline：[speculative_tree_attention_baseline.cu](../../solutions/transformer/speculative_tree_attention_baseline.cu)
- Optimized：[speculative_tree_attention_opt.cu](../../solutions/transformer/speculative_tree_attention_opt.cu)
