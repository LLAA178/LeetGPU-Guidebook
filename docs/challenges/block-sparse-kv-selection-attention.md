### [Block-Sparse KV Selection Attention](https://leetgpu.com/challenges/block-sparse-kv-selection-attention)

**官方 T4 实测**（2026-11-30）：优化版通过全部测试，耗时 **0.71 ms**，提交时位于第 **85.7** 百分位。
*环境: CUDA*

一句话：长上下文解码时读取全部 KV 缓存带宽开销过大，本题先把每个头的 `K` 按 `block_size` 分块求均值并用 `Q` 打分，选出得分最高的 `num_selected` 个块（平分时优先选下标更小的块），最后只在这些选中块的位置上做单步缩放点积注意力。

举个小例子：设 `num_heads = 2`、`seq_len = 4`、`head_dim = 2`、`block_size = 2`、`num_selected = 1`。
- `K` 分成 2 块：块 0 覆盖位置 `0..1`，均值向量为 `[1, 0]`；块 1 覆盖位置 `2..3`，均值向量为 `[0, 1]`。
- 若头 0 的 `Q_0 = [1, 0]`，两块得分分别为 `1` 和 `0`，只选中块 0，再在位置 `0..1` 上做 softmax 注意力；头 1 同理独立选块并计算。

> baseline

最朴素的两遍实现：第一个 kernel 按 `(block, head)` 计算每个块的均值键向量与 `Q` 的点积，得到块分数；第二个 kernel 在每个头内串行挑出 top-`num_selected` 块，再对选中块里的位置重新读取 `K` 和 `V` 做三遍 softmax（求最大值、求指数和、加权累加 `V`）。

```CUDA
__global__ void compute_block_scores_kernel(
    const float* __restrict__ Q, const float* __restrict__ K,
    float* __restrict__ block_scores,
    int num_heads, int seq_len, int head_dim, int block_size, int num_blocks) {
  int b = blockIdx.x, h = blockIdx.y;
  if (b >= num_blocks || h >= num_heads) return;

  int t_start = b * block_size;
  int t_end = min(t_start + block_size, seq_len);
  float inv_count = 1.0f / static_cast<float>(t_end - t_start);

  const float* q_ptr = Q + static_cast<size_t>(h) * head_dim;
  const float* k_head = K + static_cast<size_t>(h) * seq_len * head_dim;

  float partial = 0.0f;
  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
    float k_sum = 0.0f;
    for (int t = t_start; t < t_end; ++t) {
      k_sum += k_head[static_cast<size_t>(t) * head_dim + d];
    }
    partial += q_ptr[d] * (k_sum * inv_count);
  }
  // block 内归约写入 block_scores[h * num_blocks + b]
}
```

> 优化点

单步解码注意力是典型的访存带宽受限（memory-bound）算子，优化的核心是把全局显存读取量压到理论下界并打满流多处理器并行度：

- **利用点积线性性，把 `K` 从读两遍降为只读一遍**：块分数满足
  $$Q_h \cdot \left(\frac{1}{|b|}\sum_{t \in b} K_{h,t}\right) = \frac{1}{|b|}\sum_{t \in b}(Q_h \cdot K_{h,t})$$
  第一阶段用 128-bit 向量化（`float4`）遍历一次 `K`，每个 warp（32 条同步执行的线程）负责一个 token 的完整 `head_dim` 点积，把每个位置的点积直接缓存到仅占 1~2 MB 的 `token_scores` 缓冲区，同时顺手归约出 `block_scores`。后续注意力阶段直接复用 `token_scores`，完全不再重读 `K`，在 `num_selected / num_blocks = 1/4` 的典型稀疏比下直接省掉 20% 的全局显存读流量。
- **共享内存双调排序（Bitonic Sort）确定性选块**：块数 `<= 1024` 时在 shared memory（片上高速共享内存）内并行做双调排序，比较器按“分数高优先、同分下标小优先”严格满足确定性平分规则；块数超过 `1024` 时回退到 block 内并行 argmax 迭代选取；当 `num_selected >= num_blocks` 时直接跳过选块阶段进入稠密路径。
- **Split-KV 并行稀疏 `V` 聚合 + `exp2f`**：只按头数启动线程块在头数较少时无法打满所有计算单元，因此把选中的 `num_selected` 个块再沿序列维切成 `num_splits` 份并发执行。每个分片先扫一遍缓存好的 `token_scores` 得到局部最大值，再用 `exp2f` 搭配 `float4` 合并访存一遍扫完对应分片的 `V`，最后用一个极轻量的 `reduce_splits_kernel` 做在线 softmax 合并。
- **复用静态工作区**：所有中间缓冲合并为一次按 256 字节对齐的持久化显存分配，热路径零 `cudaMalloc`/`cudaFree` 开销。

> optimized

```CUDA
// Stage 1: 单遍读取 K，同时写出 token_scores[h, t] 与 block_scores[h, b]
template <bool kVec4>
__global__ void score_keys_and_blocks_kernel(
    const float* __restrict__ Q, const float* __restrict__ K,
    float* __restrict__ token_scores, float* __restrict__ block_scores,
    int num_heads, int seq_len, int head_dim, int block_size, int num_blocks) {
  int b = blockIdx.x, h = blockIdx.y;
  int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int t_start = b * block_size;
  int t_end = min(t_start + block_size, seq_len);

  const float* q_ptr = Q + static_cast<size_t>(h) * head_dim;
  const float* k_head = K + static_cast<size_t>(h) * seq_len * head_dim;
  float* t_scores = token_scores + static_cast<size_t>(h) * seq_len;

  float warp_block_sum = 0.0f;
  if (kVec4) {
    int vec_dim = head_dim >> 2;
    float4 q4 = (lane < vec_dim) ? reinterpret_cast<const float4*>(q_ptr)[lane]
                                 : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int t = t_start + warp_id; t < t_end; t += kWarps) {
      float dot = 0.0f;
      if (lane < vec_dim) {
        float4 k4 = reinterpret_cast<const float4*>(
            k_head + static_cast<size_t>(t) * head_dim)[lane];
        dot = fmaf(q4.x, k4.x, fmaf(q4.y, k4.y, fmaf(q4.z, k4.z, q4.w * k4.w)));
      }
      dot = warp_reduce_sum(dot);
      if (lane == 0) {
        t_scores[t] = dot;
        warp_block_sum += dot;
      }
    }
  }
  // 8 个 warp 归约后除以块长度，写入 block_scores[h * num_blocks + b]
}
```

完整代码：
- [block_sparse_kv_selection_attention_baseline.cu](../../solutions/transformer/block_sparse_kv_selection_attention_baseline.cu)
- [block_sparse_kv_selection_attention_opt.cu](../../solutions/transformer/block_sparse_kv_selection_attention_opt.cu)
