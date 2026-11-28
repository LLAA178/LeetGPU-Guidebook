### [Fused LayerNorm Linear GELU](https://leetgpu.com/challenges/fused-layernorm-linear-gelu)
*环境: CUDA*

对输入矩阵 `x`（形状 `[M, K]`）逐行执行带偏置与缩放的层归一化 `xn = (x - mean) / sqrt(var + eps) * gamma + beta`，再乘上权重矩阵 `W`（形状 `[K, N]`）加上偏置 `bias`，最后经基于误差函数的精确激活函数 `y = 0.5 * h * (1 + erf(h / sqrt(2)))` 写入 `y`（形状 `[M, N]`）。

用官方样例（`M = 2, K = 2, N = 2, eps = 1e-5`，`x = [[1, 3], [2, 2]]`，`gamma = [1, 1]`，`beta = [0, 0]`，`W = [[1, -1], [0, 2]]`，`bias = [0, 1]`）走一遍：
1. **逐行层归一化**：第 0 行 `[1, 3]` 的均值 `mean = 2`、方差 `var = ((1 - 2)^2 + (3 - 2)^2) / 2 = 1`，除以 `sqrt(1 + 1e-5)` 得 `xn_0 ≈ [-1, 1]`；第 1 行 `[2, 2]` 的均值 `mean = 2`、方差 `var = 0`，因分子全为 `0` 且 `eps` 在根号内保护，得 `xn_1 = [0, 0]`。
2. **线性投影与精确激活**：`xn_0 @ W + bias ≈ [-1, 4]`，代入 `0.5 * h * (1 + erf(h / sqrt(2)))` 得 `y[0] ≈ [-0.158655, 3.999873]`；`xn_1 @ W + bias = [0, 1]`，经精确激活后得到 `y[1] ≈ [0, 0.841345]`。

> baseline

基础版分为两个核函数：第一阶段每个线程块分两趟扫描一行 `x`，先求行均值再求减均值后的中心方差并写出 `xn`；第二阶段启动 `16 × 16` 共享内存（shared memory，线程块内高速片上内存）分块单精度矩阵乘法累加 `xn @ W`，在写回前加上 `bias` 并调用 `erff` 计算激活值：

```cuda
// 16x16 分块累加单精度内积，末尾叠加偏置并调用精确误差函数激活
for (int k0 = 0; k0 < K; k0 += 16) {
    sA[ty][tx] = (row < M && k0 + tx < K) ? xn[row * K + k0 + tx] : 0.0f;
    sB[ty][tx] = (k0 + ty < K && col < N) ? W[(k0 + ty) * N + col] : 0.0f;
    __syncthreads();
    for (int kk = 0; kk < 16; ++kk) acc = fmaf(sA[ty][kk], sB[kk][tx], acc);
    __syncthreads();
}
const float h = acc + bias[col];
y[row * N + col] = 0.5f * h * (1.0f + erff(h * 0.7071067811865475244f));
```

> optimized：单趟去均值防消去预拆分归一化 + 零填充异或双缓冲 3-MMA 张量核心融合激活

在官方性能规模 `M = 4,096, K = 4,096, N = 4,096`（共 `137.4 GFLOP` 矩阵乘加与 `201 MB` 输入输出显存）下，优化版打通了层归一化与矩阵乘之间的数据表示与片上吞吐：
- **单趟寄存器驻留中心化归一化与前置半精度拆分**：当 `K <= 4,096` 时，`256` 线程块用 `float4` 指令只从全局显存读取一遍 `x` 驻留在 16 个寄存器中；先通过线程束洗牌归约出均值，紧接着在寄存器内直接减去行均值再求平方和（彻底避开大直流偏置输入如 `[-1003, -997]` 下的大数相减有效位灾难性抵消），并在写出阶段直接把归一化激活拆成主部 `hi` 与放大 `2048` 倍的残差 `lo` 半精度缓冲区，省去后续矩阵乘在 64 个列分块中重复做 64 遍浮点转半精度拆分的工作。
- **零填充异或无冲突双缓冲 3-MMA Tensor Core + 尾部精确激活融合**：矩阵乘按 `64 × 64 × 16` 分块并对行块做 8 路二级缓存（L2 cache）重排，双缓冲共享内存采用无填充字节的异或地址映射（总占用仅 `16 KiB`，支持单流式多处理器并发驻留多个线程块且零寄存器溢出）；每步由单条 `ldmatrix.x4` 与硬件片上转置指令 `ldmatrix.x4.trans` 驱动 `mma.sync.aligned.m16n8k8` 张量核心（Tensor Core）三次乘加累加，最后在寄存器尾部直接融合 `+ bias` 与精确 `erff` 激活一次写回 `y`（未开启张量核心编译时自动路由至零溢出的 `128 × 128 × 8` 双缓冲单精度寄存器分块流水核函数）。

```cuda
// 零填充异或地址重排加载预拆分的激活片段与硬件转置权重片段，执行 3-MMA 张量核心累加
#pragma unroll
for (int ks = 0; ks < 2; ++ks) {
    const int swz_a = ks ^ ((a_rd_r >> 2) & 1);
    const int swz_b = (warp_n_t8 + tile_idx) ^ row_in_tile;
    ldmatrix_x4(ah[0][0], ah[0][1], ah[1][0], ah[1][1], &sAh[cur][a_rd_r][swz_a]);
    ldmatrix_x4(al[0][0], al[0][1], al[1][0], al[1][1], &sAl[cur][a_rd_r][swz_a]);
    ldmatrix_tr_x4(bh[0], bh[1], bh[2], bh[3], &sBh[cur][ks * 8 + row_in_tile][swz_b]);
    ldmatrix_tr_x4(bl[0], bl[1], bl[2], bl[3], &sBl[cur][ks * 8 + row_in_tile][swz_b]);
}
```

在 Tesla T4 上每次计时前刷空 `16 MiB` 二级缓存，对官方性能规模 `M = 4,096, K = 4,096, N = 4,096` 取 15 轮中位数：基础版耗时 `196.79 ms`（`0.70 TFLOPS`），双缓冲单精度流水回退路径降至 `31.60 ms`（`4.35 TFLOPS`），原生 `sm_75` 3-MMA Tensor Core 优化版进一步降至 **`24.30 ms`**（最快单轮 **`14.31 ms`**，等效单精度算力 **`5.65 TFLOPS`**，相比基础版提速 **`8.10x`**，与双精度参考实现的最大误差仅 `1.76e-5`）；提交 LeetGPU 官方 Tesla T4 实测耗时 **`24.08 ms`**，位列 **第 90.9 百分位**。

完整代码：[分块基线实现](../../solutions/matmul/fused-layernorm-linear-gelu-baseline.cu) · [前置残差拆分与双缓冲 3-MMA Tensor Core 优化实现](../../solutions/matmul/fused-layernorm-linear-gelu-opt.cu)
