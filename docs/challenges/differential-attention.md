### [differential-attention](https://leetgpu.com/challenges/differential-attention)

**官方 T4 实测**（2026-11-30）：优化版通过全部测试，耗时 **26.52 ms**，提交时位于第 **80.0** 百分位。
*环境: CUDA*

一句话：把每个头的查询 `Q` 和键 `K` 按特征维对半拆成两组，分别做因果 softmax 得到两组注意力权重 `A1`、`A2`，用差分权重 `A1 - lambda * A2` 去加权值矩阵 `V`，最后沿 `2 * head_dim` 维做 RMSNorm 并乘以 `1 - lambda_init`。

先用一个极小例子走一遍计算步骤：设 `seq_len = 2, num_heads = 1, head_dim = 1, lambda = 0.5, lambda_init = 0.2`，每个 token 有 `2 * head_dim = 2` 个特征。
- 第 0 行只能看到键 0：`A1 = [1]`、`A2 = [1]`，差分权重为 `1 - 0.5 = 0.5`，得到 `O[0] = 0.5 * V[0]`，再做 RMSNorm（加上 `eps = 1e-5`）并乘 `0.8`。
- 第 1 行可以看到键 0 和键 1：分别用 `Q1, K1` 算 `A1 = softmax([s1_0, s1_1])`，用 `Q2, K2` 算 `A2 = softmax([s2_0, s2_1])`，合并权重 `A1 - 0.5 * A2` 加权 `V[0], V[1]`，最后同样做 RMSNorm 并乘 `0.8`。

> baseline

朴素实现给每个 `(query_row, head)` 分配一个 warp（32 个并行线程组成的执行单元），按时间步 `t = 0..q_row` 依次读取 `K[t]` 和 `V[t]`，在寄存器里同时维护 `A1` 和 `A2` 两套在线 softmax 状态（最大值 `m`、归一化分母 `l`、加权累加器 `o`），循环结束后合并 `o1 / l1 - lambda * (o2 / l2)` 并做 warp 内归约完成 RMSNorm。

```CUDA
__global__ void differential_attention_baseline_kernel(
    const float* __restrict__ Q, const float* __restrict__ K,
    const float* __restrict__ V, const float* __restrict__ lambdas,
    float* __restrict__ output, int seq_len, int num_heads, int head_dim,
    float scale, float out_scale) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int q_row = blockIdx.x * kWarpsPerBlock + warp_id;
    const int head = blockIdx.y;
    if (q_row >= seq_len) return;

    const int d2 = head_dim * 2;
    const size_t row_stride = static_cast<size_t>(num_heads) * d2;
    const float lam = lambdas[head];
    // ... 按 t = 0..q_row 依次更新 (m1, l1, o1) 与 (m2, l2, o2) ...
    // 合并差分输出并做 RMSNorm：
    // val = o1 / l1 - lam * (o2 / l2)
    // norm_scale = out_scale * rsqrtf(warp_reduce_sum(val * val) / d2 + 1e-5f)
}
```

> 优化点

- **FlashAttention 分块与共享内存复用**：当 `head_dim == 64`（`2 * head_dim == 128`）时，每个线程块处理 `Br = 64` 行查询（4 个 warp，每个 warp 负责 16 行），每次从全局内存协作搬运 `Bc = 32` 行键/值到 shared memory（片上高速共享内存）。先搬运 `K1 | K2` 算完两组分数与 softmax，再把同一块 shared memory 复用给转置后的 `V`，控制片上内存占用以维持每 SM 2 个活跃线程块。
- **融合 `(A1, A2) @ V` 共享 `V` 读取**：差分注意力的两组权重 `A1`、`A2` 乘的是同一个宽度为 `2 * head_dim` 的 `V` 矩阵。将两路 `P @ V` 放在同一循环内，每个 `V` 分块只从全局内存和 shared memory 各读一次，直接省掉一半 `V` 访存。
- **FP16 拆分 3-MMA Tensor Core**：题目要求 FP32 精度（直接用 FP16 或 TF32 会超误差容限）。将每个 FP32 数拆为高位和低位两个 FP16（`x = x_hi + x_lo`），用 Tensor Core（硬件矩阵乘加单元）的 `mma.sync.aligned.m16n8k8` 执行 `hi*hi + hi*lo + lo*hi` 三次乘加并在 FP32 累加，兼顾高吞吐与约 `1e-6` 级精度；同时在 `#else` 分支保留完整标量回退路径以兼容低架构编译。
- **`exp2f` 与反向块调度**：预先把 `Q1, Q2` 乘上 `log2(e) / sqrt(d)`，在线 softmax 改用单指令 `exp2f`；按 `q_block_idx = gridDim.x - 1 - blockIdx.x` 反向发射线程块，让计算量最大的尾部因果块先执行，避免最后阶段负载不均。

> tensor core

```CUDA
// 在共享内存复用区先算 S1 = Q1 @ K1^T、S2 = Q2 @ K2^T 与在线 softmax，
// 再载入转置后的 V，融合完成 P1 @ V 与 P2 @ V：
#pragma unroll 1
for (int ks = 0; ks < 4; ++ks) {
    const uint32_t p1h0 = sP1_hi[warp_id][ks][0][lane], p1h1 = sP1_hi[warp_id][ks][1][lane];
    const uint32_t p1l0 = sP1_lo[warp_id][ks][0][lane], p1l1 = sP1_lo[warp_id][ks][1][lane];
    const uint32_t p2h0 = p2_hi[ks][0], p2h1 = p2_hi[ks][1];
    const uint32_t p2l0 = p2_lo[ks][0], p2l1 = p2_lo[ks][1];
    #pragma unroll
    for (int n = 0; n < 16; ++n) {
        const uint32_t vh = *reinterpret_cast<const uint32_t*>(&smem.v.hi[n * 8 + g][ks * 8 + 2 * t]);
        const uint32_t vl = *reinterpret_cast<const uint32_t*>(&smem.v.lo[n * 8 + g][ks * 8 + 2 * t]);
        mma_m16n8k8_f32(o1_reg[n][0], o1_reg[n][1], o1_reg[n][2], o1_reg[n][3], p1h0, p1h1, vh);
        mma_m16n8k8_f32(o1_reg[n][0], o1_reg[n][1], o1_reg[n][2], o1_reg[n][3], p1h0, p1h1, vl);
        mma_m16n8k8_f32(o1_reg[n][0], o1_reg[n][1], o1_reg[n][2], o1_reg[n][3], p1l0, p1l1, vh);
        mma_m16n8k8_f32(o2_reg[n][0], o2_reg[n][1], o2_reg[n][2], o2_reg[n][3], p2h0, p2h1, vh);
        mma_m16n8k8_f32(o2_reg[n][0], o2_reg[n][1], o2_reg[n][2], o2_reg[n][3], p2h0, p2h1, vl);
        mma_m16n8k8_f32(o2_reg[n][0], o2_reg[n][1], o2_reg[n][2], o2_reg[n][3], p2l0, p2l1, vh);
    }
}
```

完整代码：
- [differential_attention_baseline.cu](../../solutions/transformer/differential_attention_baseline.cu)
- [differential_attention_opt.cu](../../solutions/transformer/differential_attention_opt.cu)
