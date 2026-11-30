### [Multi-LoRA Batched Linear](https://leetgpu.com/challenges/multi-lora-batched-linear)
*环境: CUDA*

#### 题目理解与核心难点

在线推理服务常在同一批请求中混跑多个微调任务：所有 token 共享同一份冻结基座权重 $W \in \mathbb{R}^{K \times N}$，同时每个 token $t \in [0, T)$ 根据 `adapter_ids[t]` 动态挂载第 $l$ 套低秩适配器 $(A_l \in \mathbb{R}^{K \times R}, B_l \in \mathbb{R}^{R \times N})$，或当 `adapter_ids[t] == -1` 时仅执行基座线性层：

$$y_t = \begin{cases} x_t W + \text{scale} \cdot (x_t A_l) B_l, & l = \text{adapter\_ids}[t] \ge 0 \\ x_t W, & \text{adapter\_ids}[t] = -1 \end{cases}$$

以题目给出的示例（$T=3, K=2, N=2, R=1, L=2, \text{scale}=0.5, \text{adapter\_ids}=[0, 1, -1]$，$W = I_2$）走一遍：
- 第 $0$ 个 token $x_0 = [1, 2]$ 使用适配器 $0$（$A_0 = [[1],[0]], B_0 = [[1, 1]]$）：先做降维投影 $x_0 A_0 = [1]$，乘缩放因子得 $s_0 = 0.5 \times [1] = [0.5]$，再升维叠加到基座输出 $[1, 2] + [0.5] \cdot [1, 1] = [1.5, 2.5]$；
- 第 $1$ 个 token $x_1 = [3, 4]$ 使用适配器 $1$（$A_1 = [[0],[1]], B_1 = [[1, -1]]$）：降维缩放得 $s_1 = 0.5 \times [4] = [2.0]$，叠加后得 $[3, 4] + [2.0] \cdot [1, -1] = [5.0, 2.0]$；
- 第 $2$ 个 token $x_2 = [1, 1]$ 的适配器编号为 $-1$，跳过 LoRA 分支，直接输出 $x_2 W = [1.0, 1.0]$。

在真实负载规格（$T=1024, K=4096, N=4096, R=16, L=8$）下，总计算量约为 $34.63\text{ GFLOP}$，其中基座矩阵乘 $x W$ 占 $99.2\%$（$34.36\text{ GFLOP}$），LoRA 两条低秩路径合计仅占 $0.8\%$（$0.27\text{ GFLOP}$）。朴素实现慢在三处：
1. **散乱访存与额外全局读写**：若把基座 $x W$ 与 LoRA 升维拆成两个独立核函数，中间结果 $y \in \mathbb{R}^{T \times N}$（$16\text{ MiB}$）必须先写穿 DRAM 再重新读回，凭空多出 $32\text{ MiB}$ 显存往返；
2. **不同 token 指向不同适配器**：同一线程块内的 $128$ 行 token 可能混杂任意适配器编号甚至 `-1`，无法直接把 $B_l$ 当成统一静态权重做常规大块 GEMM；
3. **编译目标差异**：默认无 `-arch` 编译会生成 `compute_52` PTX 并在运行时 JIT，不能依赖仅在 `sm_75` 才展开的 Tensor Core 内联指令，必须同时提供高吞吐 Tensor Core 通路与高带宽双缓冲 SIMT 通路。

---

#### 两阶段架构：预缩放降维 + 尾声融合基座 GEMM

针对“基座占大头、LoRA 秩极小（$R \le 64$）”的特征，我们将算子组织为两个紧密衔接的阶段，中间仅通过一块静态驻留 L2 缓存的紧凑缓冲区 `g_shrink`（最大 $4096 \times 64 \times 4\text{ B} = 1\text{ MiB}$，零运行时 `cudaMalloc` 开销）传递低秩隐向量：

##### 1. 阶段一：按 Token 协作归约并预乘 `scale`（`lora_shrink_kernel`）
每个线程块负责单个 token $t$（共启动 $T$ 个线程块，每块 $256$ 线程）。线程块首先读取 `id = adapter_ids[t]`：若 `id < 0` 则整块立即退出，不产生任何无效访存。对于有效适配器：
- 当 $R = 16$ 且 $K$ 对齐 $4$（典型推理规格）时，将 $256$ 个线程划分为 $64$ 组、每组 $4$ 个连续线程，沿 $K$ 维以 `float4` 合并加载 $x_t$，同时组内 $4$ 个线程一次用 `float4` 满带宽读取 $A_{\text{id}}[k, 0..15]$ 的全部 $16$ 个秩分量，在寄存器内累加后经共享内存树状归约；
- 归约写回 `g_shrink[t, r]` 时直接乘上 `scale`，省去升维阶段的重复标量乘法。整个阶段耗时不足 $0.07\text{ ms}$，生成的 `g_shrink` 仅 $64\text{ KiB}$（$1024 \times 16 \times 4\text{ B}$），完整常驻于 Tesla T4 的 $4\text{ MiB}$ L2 缓存。

##### 2. 阶段二：2D L2 分块重排基座 GEMM + 寄存器尾声融合 LoRA 升维
主核函数计算 $x W$ 并在写回 $y$ 前直接在寄存器尾声中完成 $s_t B_{\text{id}}$ 累加，使 $y$ 全程只写一次全局显存：
- **2D L2 Tile Swizzling（`GROUP_M = 8`）**：按 8 行线程块为一组沿 $N$ 维横向扫描，令同组线程块高度复用相同的 $W$ 列块，大幅降低 $64\text{ MiB}$ 基座权重的 L2 缓存缺失率；
- **尾声融合 LoRA 升维**：基座 $K$ 循环结束后，每条输出行 $t$ 若 `adapter_ids[t] >= 0`，无需同步栅栏，直接从 L2 命中读取 `g_shrink[t, 0..R-1]`，按 `float2` / `float4` 流式读取对应适配器的 $B_{\text{id}}[r, \text{col}]$ 累加到基座累加器上，最后一次性向量化写出到 $y$。

##### 3. 双架构自适应分发（`sm_75` 3-MMA Tensor Core 与双缓冲 `8x8` SIMT）
主机端在首次调用时通过 `cudaFuncGetAttributes` 检查 `ptxVersion >= 75` 且静态共享内存已分配，自动选择最优核函数：
- **SM 7.5 Tensor Core 通路（`BM=128, BN=64, BK=32`）**：采用两级软件流水线（全局加载预取进寄存器，与当前共享内存块的 `ldmatrix` + `mma.sync.aligned.m16n8k16` 计算重叠）。为了在 FP16 Tensor Core 上严格保持 FP32 精度（权重标准差约 $0.02$ 时直接做残差会落入 FP16 次正规数区间），将尾数残差乘以 $2048$（$2^{11}$）提升至正规数范围：
  $$\hat{a}_{\text{hi}} = \text{fp16}(a),\quad \hat{a}_{\text{lo}} = \text{fp16}((a - \hat{a}_{\text{hi}}) \times 2048)$$
  主循环内用两组独立的 `mma.sync` 累加器分别累积 $\hat{A}_{\text{hi}}\hat{B}_{\text{hi}}$ 与交叉修正项 $(\hat{A}_{\text{hi}}\hat{B}_{\text{lo}} + \hat{A}_{\text{lo}}\hat{B}_{\text{hi}})$，避免在紧循环内混入标量 `FFMA` 阻塞 Tensor Core 累加器转发流水线；循环结束后统一执行一次 `fmaf(acc_lo, 1.0f/2048.0f, acc_hi)` 合并，误差压至 $1.42 \times 10^{-5}$；
- **默认 PTX 双缓冲 SIMT 通路（`BM=128, BN=128, BK=8`）**：$256$ 线程采用双缓冲共享内存（`sA[2][8][132]`、`sB[2][8][132]`，消除 Bank 冲突），每线程维护 $8 \times 8$ 寄存器累加块，在无 Tensor Core 的 PTX JIT 环境下依然跑满单精度指令吞吐；
- **任意边界回退通路**：当 $K, N$ 非整块对齐或输入指针未满足 $16\text{ B}$ 对齐时，平滑切换至带边界掩码的 $16 \times 16$ 分块融合核函数，确保任意合法形状 $100\%$ 精确。

---

#### 实测性能与精度对比

在 Tesla T4（$T=1024, K=4096, N=4096, R=16, L=8, \text{scale}=2.0$，每次迭代前刷空 $16\text{ MiB}$ L2 缓存，取 15 次中位数）上的实测结果如下：

| 实现版本 | 编译选项 | 中位延迟 (ms) | 等效吞吐 (TFLOPS) | 相对基线加速比 | 最大绝对误差 (vs FP64) | 寄存器溢出 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 朴素分步基线 (`baseline.cu`) | `-O3` / `-arch=sm_75` | `48.258` | `0.72` | `1.00x` | `3.34e-6` | `0 B` |
| 双缓冲 SIMT + 尾声融合 (`opt.cu`) | 默认 `-O3` (`compute_52` PTX) | `9.562` | `3.62` | `5.05x` | `3.22e-6` | `0 B` |
| 2048x 3-MMA TC + 尾声融合 (`opt.cu`) | `-O3 -arch=sm_75` | `5.149` | `6.73` | **`9.37x`** | `1.42e-5` | `0 B` |

全部 12 组功能与极端边界测试（含全 `-1` 跳过适配器、负缩放因子、素数维度、最大秩 $R=64$ 及非对齐偏移指针）均一次通过，最大误差远低于题目要求的 `1e-3` 容差；提交 LeetGPU 官方 Tesla T4 实测耗时 **`8.45 ms`**，位列 **第 90.0 百分位**。

完整代码：[分步基线实现](../../solutions/matmul/multi-lora-batched-linear-baseline.cu) · [两阶段预缩放降维与尾声融合优化实现](../../solutions/matmul/multi-lora-batched-linear-opt.cu)
