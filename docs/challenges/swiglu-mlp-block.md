### [SwiGLU MLP Block](https://leetgpu.com/challenges/swiglu-mlp-block)
*环境: CUDA*

给定形状为 `[M, d_model]` 的输入激活矩阵 `x`、两个形状为 `[d_model, d_ffn]` 的前馈上投影权重 `W_gate` 与 `W_up` 以及形状为 `[d_ffn, d_model]` 的下投影权重 `W_down`，计算带门控线性单元的两阶段前馈网络输出 `output = (SiLU(x @ W_gate) * (x @ W_up)) @ W_down`（其中 `SiLU(z) = z / (1 + exp(-z))`），写入 `[M, d_model]`。

拿官方示例（`M = 2, d_model = 2, d_ffn = 4`）走一遍计算流程：输入 `x = [[1, 0], [0, 1]]` 为二阶单位阵，`W_gate` 与 `W_up` 的前两列为单位阵、后两列全 `0`，`W_down` 的前两行为单位阵、后两行全 `0`：
- 上投影得到 `gate = x @ W_gate = [[1, 0, 0, 0], [0, 1, 0, 0]]`，`up = x @ W_up` 与之相同；
- 逐元素门控激活：`SiLU(1) = 1 / (1 + e^-1) ≈ 0.7311`，`SiLU(0) = 0`，与 `up` 逐项相乘得到中间隐藏层 `hidden ≈ [[0.7311, 0, 0, 0], [0, 0.7311, 0, 0]]`；
- 下投影乘上 `W_down` 抽出前两维，最终 `output ≈ [[0.7311, 0], [0, 0.7311]]`。

> baseline：三趟独立矩阵乘 + 独立逐元素激活

基线版按公式拆成四个串行核函数：先调两次 `16×16` 共享内存分块矩阵乘分别算出完整的 `d_gate` 与 `d_up`（各占 `[M, d_ffn]` 全局显存），再启动一趟逐元素核函数读取两者写出 `d_hidden`，最后调第三次分块矩阵乘算出 `output`：

```cuda
gemm_tiled_baseline_kernel<<<grid_ffn, block>>>(x, W_gate, d_gate, M, d_model, d_ffn);
gemm_tiled_baseline_kernel<<<grid_ffn, block>>>(x, W_up,   d_up,   M, d_model, d_ffn);
swiglu_elem_baseline_kernel<<<elem_blocks, 256>>>(d_gate, d_up, d_hidden, hidden_elems);
gemm_tiled_baseline_kernel<<<grid_out, block>>>(d_hidden, W_down, output, M, d_ffn, d_model);
```

> optimized：门控双路融合投影 + `BM = 256` 权重减半读取 + 三重残差 Tensor Core 自动分派

在官方性能评测规模 `M = 512, d_model = 4,096, d_ffn = 14,336`（总浮点运算量 `180.39 GFLOP`）下，三张权重矩阵 `W_gate, W_up, W_down` 各自高达 `234.9 MB`（合计 `704.6 MB`），而输入 `x`（`8.4 MB`）与中间层 `hidden`（`29.4 MB`）要小得多，因此性能同时受制于算力吞吐与巨型权重的重复显存读取次数：
- **成对门控上投影与片上激活融合**：第一阶段每个线程块将 `x` 的分块读入片上共享内存一次，上半线程块加载 `W_gate`、下半线程块并行加载 `W_up`，在寄存器中同步累加 `gate` 与 `up` 两路内积；归约结束后直接在寄存器内完成 `SiLU(gate) * up` 并一次性写入复用的 `hidden` 缓冲区，省去了 `x` 的二次读取以及 `88 MB` 的 `d_gate, d_up` 显存往返。
- **`BM = 256` 宽行分块将 `705 MB` 权重流量减半**：当采用常规 `BM = 128` 分块时，`M = 512` 被切成 4 个行块，导致 `704.6 MB` 权重被全局重复读取 4 遍（达 `2.82 GB`）。优化版将两阶段 Tensor Core 核函数的行分块拉宽至 `BM = 256`（第一阶段 `256×32×16`，片上共享内存 `29.0 KiB`；第二阶段 `256×64×16`，片上共享内存 `28.5 KiB`），使整批 `M = 512` 仅需 2 个行块，直接砍掉 `1.41 GB` 的权重显存读取流量。
- **零转置 `ldmatrix.trans` 三重 `mma` Tensor Core 与双缓冲 `float4` SIMT 自动分派**：在支持 `sm_75` 的编译目标下，通过 `cudaFuncGetAttributes` 检测 `ptxVersion >= 75`，将精确 2 的幂次预缩放后的单精度输入拆成主半精度项 `hi` 与残差半精度项 `lo`，利用行主序直存配合硬件转置加载指令 `ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16` 消除片上标量转置，用三次 `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32`（`hi*hi + hi*lo + lo*hi`）逼近单精度尾数精度，且仅需单一累加寄存器组（每线程 `64` 个累加寄存器，零溢出）；在默认 `compute_52` 编译目标及任意非对齐/零碎尺寸下，自动回退至零溢出的双缓冲 `128×64` 与 `128×128` 向量化单精度外积核函数。

```cuda
// 行主序权重通过 ldmatrix.trans 硬件零冲突转置入寄存器，三重 mma 复用同一组 64 个单精度累加器
ldmatrix_x4_trans(b_hi[0], b_hi[1], b_hi[2], b_hi[3], &sB_hi[kk + r8][warp_col + j4 * 8]);
ldmatrix_x4_trans(b_lo[0], b_lo[1], b_lo[2], b_lo[3], &sB_lo[kk + r8][warp_col + j4 * 8]);
mma_m16n8k8_f32_f16(acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3], ah0, ah1, b_hi[in]);
mma_m16n8k8_f32_f16(acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3], ah0, ah1, b_lo[in]);
mma_m16n8k8_f32_f16(acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3], al0, al1, b_hi[in]);
```

在 Tesla T4 上对官方性能规模 `M = 512, d_model = 4,096, d_ffn = 14,336` 实测（每次计时前刷空 `16 MiB` L2 缓存，取 15 轮中位数）：三阶段基线耗时 `259.84 ms`（`0.69 TFLOPS`）；双缓冲融合 SIMT 回退路径降至 `43.61 ms`（`4.14 TFLOPS`）；启用权重流量减半的 `BM = 256` Tensor Core 核函数后进一步降至 **`25.24 ms`**（提速 **`10.30x`**，等效单精度吞吐达 **`7.15 TFLOPS`**，与全单精度基线最大绝对偏差仅 `1.10e-5`）；提交 LeetGPU 官方 Tesla T4 实测耗时 **`19.86 ms`**，位列 **第 97.0 百分位**。

完整代码：[baseline](../../solutions/matmul/swiglu-mlp-block-baseline.cu) · [opt](../../solutions/matmul/swiglu-mlp-block-opt.cu)
