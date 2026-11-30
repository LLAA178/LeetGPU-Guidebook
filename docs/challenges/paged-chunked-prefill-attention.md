### [paged-chunked-prefill-attention](https://leetgpu.com/challenges/paged-chunked-prefill-attention)

**官方 T4 实测**（2026-11-30）：优化版通过全部测试，耗时 **15.13 ms**，提交时位于第 **87.5** 百分位。
*环境: CUDA*

一句话：在分块预填充（chunked prefill）和分页 KV 缓存（paged KV cache）混合批次下，对每条序列最新一段 query 做带因果掩码的分组查询注意力（GQA），所有分数与累加均保持 FP32 精度。

先看一个小例子理解索引关系：假设某条序列的上下文总长度 `context_len = 8`，本次送入的 query 块长度 `q_len = 3`，分页块大小 `block_size = 4`。那么这 3 个 query 对应的逻辑位置是 `5, 6, 7`，第 `i` 个 query 只能看到逻辑位置 `0 .. (context_len - q_len + i)` 的 K/V。逻辑位置 `t` 对应的物理块号是 `block_table[s, t / block_size]`，块内偏移是 `t % block_size`；对于 GQA，query head `h` 读取的 KV head 是 `h / (num_q_heads / num_kv_heads)`。

> baseline

最朴素的做法是给每个 `(q_row, q_head)` 分配一个 thread block（线程块）：先在 `cu_seqlens_q` 上二分找到所属序列 `s` 和当前 query 的因果边界 `q_pos`，再逐个遍历 `t = 0 .. q_pos`，通过 `block_table` 寻址 `K_cache` / `V_cache`，用在线 softmax（online softmax，边扫边维护当前最大值和归一化分母）完成累加。

```CUDA
__global__ void paged_chunked_prefill_baseline_kernel(
    const float* __restrict__ Q, const float* __restrict__ K_cache,
    const float* __restrict__ V_cache, const int* __restrict__ block_table,
    const int* __restrict__ context_lens, const int* __restrict__ cu_seqlens_q,
    float* __restrict__ output, int num_seqs, int num_q_heads,
    int num_kv_heads, int head_dim, int block_size, int max_blocks_per_seq,
    float scale) {
    const int q_row = blockIdx.x;
    const int q_head = blockIdx.y;
    const int tid = threadIdx.x;

    const int seq_idx = find_seq_idx(cu_seqlens_q, num_seqs, q_row);
    const int q_start = cu_seqlens_q[seq_idx];
    const int q_len = cu_seqlens_q[seq_idx + 1] - q_start;
    const int q_pos = context_lens[seq_idx] - q_len + (q_row - q_start);
    const int kv_head = q_head / (num_q_heads / num_kv_heads);

    // 逐 token 查页表并做在线 softmax
    for (int t = 0; t <= q_pos; ++t) {
        const int phys_block = seq_block_table[t >> block_shift];
        const int slot = t & block_mask;
        // 计算 Q · K、更新在线 softmax 并累加 P · V
        ...
    }
}
```

这个版本逻辑直接，但在混合批次下有两个明显瓶颈：
- **Prefill 阶段重复读 KV 且算力利用率低**：每个 query 单独读一遍整段 KV 缓存，无法在多个 query 之间复用，也没有用到矩阵乘指令。
- **Decode 阶段浪费带宽**：同一组 GQA query head 共享完全相同的 KV head，按 `q_head` 拆块会把同一份 `K_cache` / `V_cache` 重复读 `num_q_heads / num_kv_heads` 遍。

> optimized

针对 chunked prefill 混合批次中 prefill（算力受限）和 decode（带宽受限）截然不同的特征，优化版将两者拆开处理，同时保证任意合法尺寸与低架构编译都能正确回退：

- **Decode 专用 GQA 合并核函数**：对 `q_len == 1` 的序列按 `(seq, kv_head)` 分配线程块，每次读取一份 `K_cache` / `V_cache`（使用 `float4` 合并访存），同时为共享该 KV head 的最多 4 个 query head 计算点积和在线 softmax，将 decode 的 KV 访存量直接压缩为原来的 `1 / gqa_ratio`；4 个 warp（线程束，32 线程一组）按 token 交错并行，最后在 shared memory（共享内存）里做一次在线 softmax 归并。
- **Prefill 阶段 3-MMA FP16 拆分 Tensor Core FlashAttention**：对 `head_dim = 64 / 128` 的 prefill 块，采用 `Br = 64, Bc = 32` 的分块 FlashAttention。题目要求注意力分数达到 ±100 时仍保持 FP32 精度（直接用 FP16/TF32 乘积会超差），因此把每个 FP32 数拆成高位和低位两个 FP16（`x = hi + lo`），用 3 次 `mma.sync.aligned.m16n8k8`（Tensor Core，矩阵乘加单元）计算 `hi·hi + hi·lo + lo·hi` 并累加到 FP32，兼顾 Tensor Core 吞吐与 FP32 级精度。
- **细节优化与通用回退**：`K` 和 `V` 复用同一块 shared memory；完全落在因果对角线左侧的整块 tile 走无分支路径跳过逐元素掩码判断；用 `exp2f` 配合 `scale * log2(e)` 替代 `expf`；对非 64/128 维度或不支持该 Tensor Core 指令的编译目标，提供完整的 SIMT FlashAttention 回退路径。

```CUDA
// 3-MMA FP16 拆分：将 FP32 拆为 hi + lo，用 3 次 FP16 MMA 累加到 FP32
mma_m16n8k8_f32(s0[j], s1[j], s2[j], s3[j], q_hi0[ks], q_hi1[ks], kb_hi);
mma_m16n8k8_f32(s0[j], s1[j], s2[j], s3[j], q_hi0[ks], q_hi1[ks], kb_lo);
mma_m16n8k8_f32(s0[j], s1[j], s2[j], s3[j], q_lo0[ks], q_lo1[ks], kb_hi);
```

完整代码：
- [baseline 实现](../../solutions/transformer/paged_chunked_prefill_attention_baseline.cu)
- [优化实现](../../solutions/transformer/paged_chunked_prefill_attention_opt.cu)
