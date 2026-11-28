### [Fused RMSNorm and W8A8 Linear](https://leetgpu.com/challenges/fused-rmsnorm-and-w8a8-linear)
*环境: CUDA*

对输入激活矩阵 `x`（形状 `[M, K]`）逐行执行带缩放权重 `gamma` 的均方根归一化（RMSNorm，`eps = 1e-6`），按每行最大绝对值动态做对称 8 位有符号整数量化（W8A8，量化区间 `[-127, 127]`），再与预量化的 8 位权重矩阵 `W`（形状 `[N, K]`）完成整数矩阵乘法，最后乘回每行激活缩放因子 `x_scale` 与每列权重缩放因子 `w_scale` 写入 `output`（形状 `[M, N]`）。

用官方样例（`M = 2, N = 3, K = 4`，`gamma = [1, 1, 1, 1]`，`W = [[1, 0, 0, 0], [0, 2, -2, 0], [10, 10, 10, 10]]`，`w_scale = [0.5, 0.25, 0.01]`）走一遍：
1. **逐行归一化与对称量化**：第 0 行 `x_0 = [3, -1, 0, 1]` 的平方均值为 `(9 + 1 + 0 + 1) / 4 = 2.75`，除以 `sqrt(2.75 + 1e-6) ≈ 1.65831` 得到 `y_0 ≈ [1.80907, -0.60302, 0, 0.60302]`；行最大绝对值为 `1.80907`，对应缩放因子 `x_scale_0 = 1.80907 / 127 ≈ 0.0142446`，四舍五入量化为 `q_0 = [127, -42, 0, 42]`。第 1 行 `x_1 = [1, 1, 1, 1]` 归一化后约为 `1`，得 `x_scale_1 ≈ 1 / 127`、`q_1 = [127, 127, 127, 127]`。
2. **8 位整数内积与双侧反量化**：`q_0` 与 `W` 三行分别做整数点积得 `[127, -84, 1270]`，乘上 `x_scale_0` 与各自的 `w_scale` 得到 `output[0] ≈ [0.9045, -0.2991, 0.1809]`；`q_1` 点积得 `[127, 0, 5080]`，反量化后得到 `output[1] ≈ [0.5, 0, 0.4]`（若遇到全零输入行，`x_scale = 0`，整行输出直接置零）。

> baseline

基础版拆成两个直观核函数：第一个核函数每个线程块处理一行，分三趟从全局显存重复读取 `x` 依次归约平方和、最大绝对值并写出 8 位量化激活 `qx`；第二个核函数用标准的 `16 × 16` 共享内存（shared memory，线程块内高速片上内存）分块逐元素做 32 位整数累加点积，在末尾乘上两侧缩放因子写回 `output`：

```cuda
// 16x16 分块逐元素累加 int8 点积，末尾乘回行列缩放因子
for (int k0 = 0; k0 < K; k0 += 16) {
    sA[ty][tx] = (row < M && k0 + tx < K) ? int(qx[row * K + k0 + tx]) : 0;
    sB[ty][tx] = (col < N && k0 + ty < K) ? int(W[col * K + k0 + ty]) : 0;
    __syncthreads();
    for (int kk = 0; kk < 16; ++kk) acc += sA[ty][kk] * sB[kk][tx];
    __syncthreads();
}
output[row * N + col] = float(acc) * x_scale[row] * w_scale[col];
```

> optimized：单趟寄存器驻留量化 + 异或无冲突双缓冲 INT8 Tensor Core 融合反量化

在官方计时规模 `M = 4,096, N = 4,096, K = 4,096` 下，整层包含 `1,374` 亿次乘加运算，同时 `x` 与 `output` 合计读写 `134.2 MB`。优化版把两阶段的冗余访存与指令瓶颈一并消除：
- **单趟寄存器驻留归一化量化**：当 `K <= 4,096` 时，`256` 线程块通过 128 位 `float4` 指令只读加载一次 `x` 与 `gamma`，把 16 个元素的乘积常驻在线程寄存器内；随后借由线程束洗牌指令 `__shfl_xor_sync` 完成平方和与行极值两次片上归约，在寄存器内直接用 `rintf` 量化打包成 16 字节 `uint4` 一次性写出，省掉基础版对 `67.1 MB` 输入张量的后两趟重复显存读取。
- **零填充异或交错共享内存 + 双缓冲 INT8 Tensor Core 矩阵乘**：矩阵乘阶段按 `128 × 128 × 64` 分块并对行块做 8 路二级缓存（L2 cache）局部性重排。由于 `qx` 与 `W` 均沿 `K` 维连续存储，恰好契合 Turing 架构原生 `mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32` 张量核心（Tensor Core）指令；共享内存采用 `c16 ^ ((row >> 1) & 3)` 异或列重排，在不增加任何填充字节（双缓冲共 `32 KiB`）的前提下同时消除 128 位写入与 `ldmatrix.m8n8.x4` 矩阵读取的存储体冲突，并在累加结束后直接于寄存器内乘上 `x_scale[m] * w_scale[n]` 向量化写出。当运行在未开启张量核心指令集的编译模式下时，核函数通过运行时属性检测自动切换至零溢出的 `128 × 128 × 16` 双缓冲 `8 × 8` 寄存器分块流水路径。

```cuda
// 异或地址重排消除存储体冲突，单条 ldmatrix.x4 加载 4 块 8x16 int8 片段送入 m8n8k16 张量核心
const int swz_a = ks ^ ((a_row_lane >> 1) & 3);
ldmatrix_s8_x4(frag_a[0], frag_a[1], frag_a[2], frag_a[3], &sA[cur][a_row_lane][swz_a]);
ldmatrix_s8_x4(frag_b[0], frag_b[1], frag_b[2], frag_b[3], &sB[cur][b_row0_lane][swz_b0]);
ldmatrix_s8_x4(frag_b[4], frag_b[5], frag_b[6], frag_b[7], &sB[cur][b_row1_lane][swz_b1]);
#pragma unroll
for (int mi = 0; mi < 4; ++mi)
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni)
        mma_m8n8k16_s8(acc[mi][ni][0], acc[mi][ni][1], frag_a[mi], frag_b[ni]);
```

在 Tesla T4 上每次计时前刷空 `16 MiB` 二级缓存，对官方性能规模 `M = 4,096, N = 4,096, K = 4,096` 取 15 轮中位数：基础版耗时 `208.86 ms`（`0.66 TOPS`），双缓冲寄存器分块回退路径降至 `26.02 ms`（`5.28 TOPS`），原生 `sm_75` INT8 Tensor Core 优化版进一步降至 **`2.33 ms`**（折算吞吐达 **`58.92 TOPS`**，相比基础版提速 **`89.52x`**，与双精度参考实现的最大误差仅 `8.13e-7`）；提交 LeetGPU 官方 Tesla T4 实测耗时 **`2.68 ms`**，位列 **第 93.8 百分位**。

完整代码：[分块基线实现](../../solutions/quantization/fused-rmsnorm-and-w8a8-linear-baseline.cu) · [单趟量化与双缓冲 INT8 Tensor Core 优化实现](../../solutions/quantization/fused-rmsnorm-and-w8a8-linear-opt.cu)
