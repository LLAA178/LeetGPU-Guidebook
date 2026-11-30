### [softmax-attention-backward](https://leetgpu.com/challenges/softmax-attention-backward)

**官方 T4 实测**（2026-11-30）：优化版通过全部测试，耗时 **22.64 ms**，提交时位于第 **76.5** 百分位。
*环境: CUDA*

一句话：给定查询矩阵 `Q`（`M×d`）、键矩阵 `K`（`N×d`）、值矩阵 `V`（`N×d`）和上游梯度 `dO`（`M×d`），在不保存 `M×N` 完整注意力矩阵的前提下，算出 Softmax Attention 反向传播的三个梯度 `dQ`（`M×d`）、`dK`（`N×d`）和 `dV`（`N×d`）。

举个小例子（`M=2, N=3, d=4`）：先对每一行 `Q[i]` 和所有 `K[j]` 算缩放点积 `S[i,j] = (Q[i]·K[j]) / sqrt(d)` 并做行内 softmax 得到权重 `P[i,j]`，同时算出 `dP[i,j] = dO[i]·V[j]` 以及每行加权均值 `D[i] = sum_j P[i,j] * dP[i,j]`；随后 `dV = P^T dO`，`dS[i,j] = P[i,j] * (dP[i,j] - D[i]) / sqrt(d)`，最后 `dQ = dS K`、`dK = dS^T Q`。

> baseline

直接把 `M×N` 的 `P` 和 `dS` 写进全局显存在 `M, N <= 100,000` 时会直接爆显存。baseline 只额外分配长度为 `M` 的两个一维数组 `L`（每行 logsumexp，对数指数和）和 `D`（每行 `sum_j P[i,j] * dP[i,j]`），分三趟无原子加完成计算：
- 第一趟：每个 warp（线程束，GPU 上同步执行的 32 个线程）负责一行 `Q[i]` 和 `dO[i]`，顺序扫描 `K`、`V`，用 Online Softmax（在线 softmax，一边扫一边维护最大值和指数和）流式算出 `L[i]` 和 `D[i]`。
- 第二趟：每个 warp 负责一行 `dQ[i]`，重算 `P[i,j]` 和 `dS[i,j]` 并累加 `dS[i,j] * K[j]`。
- 第三趟：每个 warp 负责一行 `dK[j]` 和 `dV[j]`，遍历所有 `Q[i]` 和 `dO[i]`，在寄存器里累加后一次写回。

```CUDA
for (int j = 0; j < N; ++j) {
    float qk = 0.0f, dov = 0.0f;
    for (int i = 0; i < kElemsPerLane; ++i) {
        const int col = lane + i * 32;
        if (col < d) {
            qk = fmaf(q_reg[i], k_row[col], qk);
            dov = fmaf(do_reg[i], v_row[col], dov);
        }
    }
    float score = __shfl_sync(0xffffffff, warp_reduce_sum(qk), 0) * scale;
    float dp = __shfl_sync(0xffffffff, warp_reduce_sum(dov), 0);
    float m_new = fmaxf(m, score);
    float alpha = expf(m - m_new);
    float p = expf(score - m_new);
    l = l * alpha + p;
    num = num * alpha + p * dp;
    m = m_new;
}
```

> tensor core

baseline 里每个 warp 每次只算一行，同一份 `K/V` 或 `Q/dO` 要被反复从全局显存读出，而且 9 次 `M×N×d` 矩阵乘全走普通 FP32 标量单元，在 T4 上很快撞上算力上限。优化版把 FlashAttention-2 反向分块和 SM 7.5（Turing 架构，如 T4）Tensor Core（张量核心，专门做小矩阵乘加的硬件单元）结合起来，并在 `__CUDA_ARCH__ < 750` 时保留完整的 SIMT 回退路径：

- **3-MMA FP16 拆分高精度矩阵乘**：T4 的 Tensor Core 原生支持 FP16 输入、FP32 累加（`mma.sync.aligned.m16n8k8`）。把每个 FP32 数拆成高位和低位两个 FP16（`x = x_hi + x_lo`），用 3 次 MMA 累加 `a_hi*b_hi + a_hi*b_lo + a_lo*b_hi`，在保持 `~1e-6` 级 FP32 精度的同时获得远高于普通标量单元的吞吐。
- **第一趟（`L, D`）纯寄存器在线归约**：每个 128 线程 block 处理 64 行 `Q/dO`（每 warp 16 行），`Q` 和 `dO` 拆成 FP16 常驻寄存器，shared memory（片上共享内存，速度远快于全局显存）只放一块 `32×d` 的 `K` 或 `V` 复用；Online Softmax 和 `D` 分子直接在 `m16n8k8` 的 4 线程行分组内用 warp shuffle 归约，不占共享内存。
- **第二、三趟（`dK/dV` 与 `dQ`）`2×2` warp 分块零原子加**：每个 block 组织成 `2×2` 共 4 个 warp，分别负责 `32` 行 `K/V`（算 `dK/dV`）或 `32` 行 `Q/dO`（算 `dQ`），每个 warp 持有 `16×64` 的梯度累加器，用 `float4` 向量化加载全局显存分块，并在共享内存里加 padding 消除 bank conflict（存储体冲突，多线程同时访问同一存储体导致的串行化）。

```CUDA
__device__ __forceinline__ void mma_3x_m16n8k8_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0_hi, uint32_t a1_hi, uint32_t a0_lo, uint32_t a1_lo,
    uint32_t b0_hi, uint32_t b0_lo) {
    mma_m16n8k8_f32(d0, d1, d2, d3, a0_hi, a1_hi, b0_hi);
    mma_m16n8k8_f32(d0, d1, d2, d3, a0_hi, a1_hi, b0_lo);
    mma_m16n8k8_f32(d0, d1, d2, d3, a0_lo, a1_lo, b0_hi);
}
```

> 省了哪一步与实测效果
- **从标量逐行扫描到分块 Tensor Core**：`32×32` 分块复用共享内存中的 `Q/K/V/dO`，配合 `float4` 向量加载与 3-MMA Tensor Core，大幅降低全局显存流量并释放矩阵乘算力；三趟均保持零原子加、零寄存器溢出（`0 bytes spill`）。
- **本地实测（T4 GPU0，`M=8192, N=4096, d=128`，带 L2 cache 刷新）**：baseline 中位数 `126.142 ms`，优化版降到 `22.526 ms`（提速 `5.60x`）；与 FP64 CPU 参考实现对比，`sm_75` 最大绝对误差 `1.32e-6`，默认 PTX 回退路径最大绝对误差 `1.97e-7`。

完整代码：
- baseline：[`solutions/transformer/softmax_attention_backward_baseline.cu`](../../solutions/transformer/softmax_attention_backward_baseline.cu)
- optimized：[`solutions/transformer/softmax_attention_backward_opt.cu`](../../solutions/transformer/softmax_attention_backward_opt.cu)
