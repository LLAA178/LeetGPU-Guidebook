### [INT4 Weight-Only Quantized MatMul](https://leetgpu.com/challenges/int4-weight-only-quantized-matmul)
*环境: CUDA*

一句话：W4A16 矩阵乘 $y = x W^T$ 中，按 `uint32_t` 合并读取 8 个压缩 INT4 权重，利用 FP16 魔数位运算零分支反量化进共享内存 `sW[N][K]`，直接复用 `ldmatrix.x4` 与 `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32` 在 Tensor Core 上完成 FP32 累加。

> baseline

每个线程计算一个输出元素 `y[row, col]`，沿 `K` 维每次解包 1 个字节（高 4 位为 `w[n, 2i]`，低 4 位为 `w[n, 2i+1]`），减去偏置 8 并乘以对应分组缩放因子 `scales[col, k / group_size]` 后在 FP32 中累加。

```cuda
__global__ void int4_woq_matmul_baseline_kernel(const __half* __restrict__ x,
                                                const uint8_t* __restrict__ w_q,
                                                const __half* __restrict__ scales,
                                                __half* __restrict__ y,
                                                int M,
                                                int N,
                                                int K,
                                                int group_size) {
    const int row = blockIdx.y * kTile + threadIdx.y;
    const int col = blockIdx.x * kTile + threadIdx.x;
    if (row >= M || col >= N) return;

    const int half_k = K >> 1;
    const int num_groups = K / group_size;
    float acc = 0.0f;
    for (int k = 0; k < K; k += 2) {
        const uint8_t packed = w_q[static_cast<size_t>(col) * half_k + (k >> 1)];
        const int w0 = static_cast<int>(packed >> 4) - 8;
        const int w1 = static_cast<int>(packed & 0x0F) - 8;
        const float scale = __half2float(scales[static_cast<size_t>(col) * num_groups + (k / group_size)]);
        acc = fmaf(__half2float(x[static_cast<size_t>(row) * K + k]), w0 * scale, acc);
        acc = fmaf(__half2float(x[static_cast<size_t>(row) * K + k + 1]), w1 * scale, acc);
    }
    y[static_cast<size_t>(row) * N + col] = __float2half(acc);
}
```

> 优化点

- **零转置共享内存布局**：题目计算 $y = x W^T$，其中 $W$ 按行主序 `[N, K]` 存储，正好等价于列主序的 $B = W^T$（`[K, N]`）。反量化后直接写入 `sW[2][64][32 + 8]`，后续 `ldmatrix.sync.aligned.m8n8.x4.shared.b16` 无需 `.trans` 即可直接喂给 `mma.sync.aligned.m16n8k8.row.col`。
- **FP16 魔数位运算反量化**：IEEE-754 FP16 中 `0x6400` 表示 `1024.0h`（ULP 恰好为 `1.0`），因此 `0x6400 | u`（$u \in [0, 15]$）精确等于 `1024.0h + u`。每线程每次读取 1 个 `uint32_t`（8 个 INT4 权重），用位运算拼出 4 个 `half2`，执行 `__hsub2(..., 1032.0h)` 与 `__hmul2(..., scale2)` 即可零分支、零整型转浮点开销生成 1 个 `uint4`（8 个 `half`）写入共享内存。
- **双缓冲与 128×64 分块**：采用 `BM = 128, BN = 64, BK = 32`、8 个 warp（4×2 网格，每 warp 负责 32×32 输出），`sA` 与 `sW` 均加 8 个 `half` padding 消除 bank conflict；主循环在计算当前 `BK = 32` 块的同时预取下一块的 `x`（`uint4`）、`w_q`（`uint32_t`）和 `scales`，并在满足对齐与 `group_size >= 8` 时走 Tensor Core 快路径，其余边界形状自动回退到标量 kernel。

> tensor core

```cuda
__device__ __forceinline__ uint4 dequant_u32_to_half8(uint32_t q, __half scale) {
    const __half2 bias = __halves2half2(__short_as_half(0x6408), __short_as_half(0x6408));
    const __half2 s2 = __half2half2(scale);

    uint32_t u01 = ((q >> 4) & 0x000Fu) | ((q & 0x000Fu) << 16) | 0x64006400u;
    uint32_t u23 = ((q >> 12) & 0x000Fu) | ((q & 0x0F00u) << 8) | 0x64006400u;
    uint32_t u45 = ((q >> 20) & 0x000Fu) | (q & 0x000F0000u) | 0x64006400u;
    uint32_t u67 = ((q >> 28) & 0x000Fu) | ((q & 0x0F000000u) >> 8) | 0x64006400u;

    __half2 h01 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&u01), bias), s2);
    __half2 h23 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&u23), bias), s2);
    __half2 h45 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&u45), bias), s2);
    __half2 h67 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&u67), bias), s2);

    uint4 out;
    out.x = *reinterpret_cast<const uint32_t*>(&h01);
    out.y = *reinterpret_cast<const uint32_t*>(&h23);
    out.z = *reinterpret_cast<const uint32_t*>(&h45);
    out.w = *reinterpret_cast<const uint32_t*>(&h67);
    return out;
}
```

> 实测效果

- **本地实测（`M=N=K=4096, group_size=128`，L2 清空配对计时）**：平均耗时从 baseline 的 `939.958 ms` 降到优化版的 `7.064 ms`（`19.46 TFLOPS`，提速 **`133.1x`**；稳态频率下 `10.765 ms` / `87.3x`），官方样例最大绝对误差 `0.000000`。
- **平台实测（LeetGPU T4）**：全部测试通过，耗时 **`8.20 ms`**（提交时第 **`98.5`** 百分位）。

完整代码：
- [baseline](../../solutions/matmul/int4_weight_only_quantized_matmul_baseline.cu)
- [optimized](../../solutions/matmul/int4_weight_only_quantized_matmul_opt.cu)
