### [Diffusion Transformer Block](https://leetgpu.com/challenges/diffusion-transformer-block)

**官方 T4 实测**（2026-12-07）：优化版通过全部测试，耗时 **3.50 ms**（较上一版 `9.13 ms` 提速 **2.61x**），提交时位于第 **90.0** 百分位。
*环境: CUDA*

#### 题目理解与数据流拆解

Diffusion Transformer（DiT）用自适应层归一化（adaLN-Zero）把扩散时间步与类别条件向量 $c \in \mathbb{R}^{B \times D}$ 注入到自注意力（MSA）和前馈网络（MLP）两条主干子层中。本题固定隐藏维 $D=512$、注意力头数 $H=8$（单头维度 $D_h=64$）、前馈扩展维 $M_{\text{mlp}}=2048$、归一化偏置 $\epsilon=10^{-6}$，所有二维权重矩阵均按 `(out_dim, in_dim)` 行主序紧凑打包在长度为 $4,726,272$ 的一维数组 `weights` 中（即统一执行 $Y = X W^\top + b$）。

对输入潜变量序列 $x \in \mathbb{R}^{B \times S \times 512}$ 与条件向量 $c \in \mathbb{R}^{B \times 512}$，完整前向包含八步：
1. **条件调制投影**：$\text{mod} = \text{SiLU}(c) W_{\text{ada}}^\top + b_{\text{ada}} \in \mathbb{R}^{B \times 3072}$，按最后一维均分为 6 份长度为 $512$ 的调制向量：`shift_msa`、`scale_msa`、`gate_msa`、`shift_mlp`、`scale_mlp`、`gate_mlp`；
2. **注意力前置调制层归一化**：对每个 token 做无仿射参数的 LayerNorm，再按样本索引 $b$ 逐通道调制：
   $$h_1[b, s, :] = \text{LayerNorm}(x[b, s, :]) \odot (1 + \text{scale\_msa}[b]) + \text{shift\_msa}[b]$$
3. **QKV 线性投影**：$[Q, K, V] = h_1 W_{\text{qkv}}^\top + b_{\text{qkv}} \in \mathbb{R}^{B \times S \times 1536}$，切分并重排为多头布局 $(B, 8, S, 64)$；
4. **双向多头自注意力**：扩散潜空间补丁之间全局互见，无因果掩码，按缩放因子 $1/\sqrt{64} = 0.125$ 计算 $\text{Attn} = \text{Softmax}(0.125 \cdot Q K^\top) V$，合并回 $(B, S, 512)$；
5. **输出投影与门控残差**：$x_1 = x + \text{gate\_msa} \odot (\text{Attn}\, W_o^\top + b_o)$；
6. **MLP 前置调制层归一化**：$h_2[b, s, :] = \text{LayerNorm}(x_1[b, s, :]) \odot (1 + \text{scale\_mlp}[b]) + \text{shift\_mlp}[b]$；
7. **MLP 升维与 Tanh 近似 GELU**：$f = \text{GELU}_{\tanh}(h_2 W_{\text{fc1}}^\top + b_{\text{fc1}}) \in \mathbb{R}^{B \times S \times 2048}$；
8. **MLP 降维与门控残差**：$\text{output} = x_1 + \text{gate\_mlp} \odot (f W_{\text{fc2}}^\top + b_{\text{fc2}})$。

用一个小例子直观看门控残差的作用：当网络刚初始化、$b_{\text{ada}} = 0$ 且条件输入 $c = 0$ 时，$\text{SiLU}(0) = 0 \Rightarrow \text{mod} = 0$，此时 `scale_msa`、`shift_msa`、`gate_msa`、`gate_mlp` 全为 $0$，两次门控残差直接退化为恒等映射 $x_1 = x$、$\text{output} = x_1 = x$，这正是 adaLN-Zero 让深层扩散模型稳定起步的数学机制。

在性能评测规格（$B=4, S=1024$，总 token 数 $M = B \cdot S = 4096$，容差 $\text{atol} = \text{rtol} = 10^{-3}$）下，整块算力需求达 $34.37\text{ GFLOP}$：四次大矩阵乘（QKV $6.44\text{ GFLOP}$、$W_o$ $2.15\text{ GFLOP}$、FC1 $8.59\text{ GFLOP}$、FC2 $8.59\text{ GFLOP}$）占 $75\%$，双向自注意力（$Q K^\top$ 与 $P V$ 合计 $8.59\text{ GFLOP}$）占 $25\%$。若按公式逐算子拆成十余个核函数，不仅要反复转置 QKV 与注意力输出，还会具象化 $32 \times 1024 \times 1024 \times 4\text{ B} = 128\text{ MiB}$ 的注意力分数矩阵；而上一版虽然用八核融合省去了显式转置，但全链路中间张量以单精度落盘，且在线性层与注意力中采用 `2048x` 残差拆分 `3-MMA`，既增加了三倍张量核心指令，又让每次分块反复做单精度到半精度的拆分转换。

---

#### 全链路半精度紧致数据流与 1-MMA 双缓冲流水加速

围绕 $10^{-3}$ 容差窗口与完整 DiT 计算图，优化版在 SM 7.5+ 通路将中间张量全面收紧为 `uint4`（8 个连续 `FP16`）紧致流转，把四次主干矩阵乘和双向 FlashAttention 全部升级为**无残差拆分的单精度累加 `1-MMA` 异或交错流水**（共 **9 次核函数启动**，标准对齐输入下动态工作区缩减至仅 $32.05\text{ MiB}$，默认虚拟架构编译仍无缝回退至零溢出的双缓冲单精度 SIMT 通路）：

##### 1. 主干权重一次性半精度打包与跨样本单次流式 `adaLN` 投影
- **四层主干权重单次半精度预打包（`dit_pack_weights_h8_kernel`，26 个寄存器）**：先把 `W_qkv`、`W_o`、`W_fc1`、`W_fc2` 合计 $3,145,728$ 个权重参数一次性流式转换为 $393,216$ 个 `uint4`（占 `6,291,456` 字节，即 **`6.00 MiB` / `6.29 MB`**，较原单精度 `12.00 MiB` 带宽需求减半），彻底省去后续四个矩阵乘共 $32$ 个行块对单精度权重的重复读取与在线类型转换；
- **跨样本共享的 `adaLN` 调制投影（`silu_adaln_proj_kernel`，44 个寄存器，`32,768 B` 共享内存）**：先在片上缓存全部样本的 $\text{SiLU}(c)$，随后每个线程束用 `float4` 读取一次 `W_ada[n, :]` 驻留寄存器并循环点乘全部 $B$ 个样本的条件向量，使 $3072 \times 512$（占 `6,291,456` 字节，即 **`6.00 MiB` / `6.29 MB`**，超出 Tesla T4 的 `4 MiB` 二级缓存）调制权重只从显存读取唯一一次。

##### 2. 双线程束单次规约 LayerNorm + 调制直出 `uint4`（`fused_ln_modulate_kernel`）
每个 token 缩减为 $64$ 个线程（仅 $2$ 个线程束，$42$ 个寄存器，$24\text{ B}$ 共享内存），每线程通过两次 `float4` 加载 $8$ 个特征并常驻寄存器，单轮线程束异或洗牌同时归约一阶和与平方和，完成 `(x - mean) * rstd * (1 + scale) + shift` 调制后直接打包写出 `uint4`（8 个半精度数），既消除了二次跨束同步，也让下游 QKV 与 FC1 投影直接以 16 字节满带宽馈入共享内存。

##### 3. `128 × 128 × 32` 异或交错双缓冲 `1-MMA` 统一 NT-GEMM 与半精度直连尾声
四次大线性层统一由 `gemm_nt_tc_1mma_db_kernel`（`256` 线程，每线程严格控制在 `128` 个寄存器、`0` 溢出，静态双缓冲共享内存 `32,768 B`，单流式多处理器并发驻留 **`2` 个线程块 = `512` 线程 / `16` 个活跃线程束**）驱动：
- **步长翻倍的异或交错无冲突双缓冲**：两侧输入均已预打包为 `uint4`，分块沿规约维步长从 `16` 扩大一倍至 `BK = 32`，写入与无转置 `ldmatrix.sync.aligned.m8n8.x4` 读取统一按 `col ^ (row & 3)` 异或交错，零存储体冲突喂给 `mma.sync.aligned.m16n8k8` 单精度累加器，张量核心指令数较 `3-MMA` 直接缩减至 $1/3$；
- **三类寄存器尾声直连下游格式**：
  - **`kEpiQKVHeadMajorH8`**：QKV 累加加偏置后直接按多头坐标打包为 `half2`（`uint32_t`）写入 `[B*8, S, 64]`，让后续 FlashAttention 直接以 `uint4` 读取半精度 `Q/K/V`，中间流量减半；
  - **`kEpiGeluTanhH8`**：FC1 累加加偏置后在寄存器内用有理指数式计算 $\text{GELU}_{\tanh}$ 并直接打包为 `half2` 落盘，无缝衔接 FC2 输入；
  - **`kEpiGatedResF32`**：$W_o$ 与 FC2 尾声直接融合门控系数与单精度残差基底（`x` 或 `x1`），以 `float2` 写回主干状态。

##### 4. `Q` 寄存器常驻 + `K/V` 并行双加载的 `1-MMA` 双向 FlashAttention
`flash_attn_d64_tc_1mma_kernel`（`128` 线程 = `4` 个线程束各负责 `16 × 64` 查询分块，`128` 个寄存器、`0` 溢出，共享内存 `sK + sV` 共 `16,384 B`，单流式多处理器可并发驻留 **`4` 个线程块 = `512` 线程**）进一步压缩片上同步与指令开销：
- **查询分块一次性驻留寄存器 + 每步屏障从 3 次减至 2 次**：循环开始前先借用 `sK` 缓冲通过 `ldmatrix.x4` 把整个 `64 × 64` 半精度 `Q` 分块一次性装入寄存器组 `q_frag[4][4]`；主循环中 `128` 个线程同时把当前 `64 × 64` 的 `K` 与 `V` 并行装入各自的异或交错共享内存缓冲，每轮迭代仅需 **2 次 `__syncthreads()`**；
- **`exp2f` 底数融合在线 Softmax 与半精度 Token 主序写回**：预先把注意力缩放系数与自然对数换底合并为 $0.125 \cdot \log_2 e$，内层在线 Softmax 直接调用单指令周期级 `exp2f` 更新最大值与归一化累加器，输出就地按 token 主序 `[B*S, 512]` 写出 `half2` 直连 $W_o$ 投影。

---

#### 实测性能与精度对比

在 Tesla T4（评测规格 $B=4, S=1024$，总算力 $34.37\text{ GFLOP}$，取 15 次中位数，全路径 `0 B` 寄存器溢出）上的配对实测表现如下：

| 实现版本 | 编译选项 | 冷缓存 / 热缓存中位延迟 (ms) | 等效吞吐 (TFLOPS) | 相对基线加速比 | 最大绝对误差 (vs FP64) | 官方 T4 成绩 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 分步具象化基线 (`baseline.cu`) | `-O3 -arch=sm_75` | `45.773` / — | `0.75` | `1.00x` | `1.54e-6` | — |
| 八核融合 + 双缓冲无冲突 SIMT (`opt.cu`) | 默认 `-O3` (`compute_52` PTX) | `11.978` / — | `2.87` | `3.82x` | `1.60e-6` | — |
| 上一版：FP32 中间态 + 2048x 3-MMA TC | `-O3 -arch=sm_75` | `5.114` / `5.188` | `6.72` / `6.63` | `8.95x` | `6.41e-6` | `9.13 ms` (87.5%) |
| 新版：全链路 FP16x8 + 1-MMA 双缓冲 TC + Q 常驻 FlashAttn (`opt.cu`) | `-O3 -arch=sm_75` | **`2.069` / `2.064`** | **`16.61` / `16.65`** | **`22.12x`** | `4.40e-4` | **`3.50 ms` (90.0%)** |

全部功能与边界测试（含单样本单 token `B=1, S=1`、全零隐藏态、全零条件向量、素数/奇数序列长度、`16x16` 与 `14x14` 视觉潜空间网格以及非对齐偏移指针）在两种编译模式下均全部通过，最大误差 `4.40e-4` 远低于题目 `1e-3` 容差要求。

完整代码：[分步具象化基线实现](../../solutions/transformer/diffusion-transformer-block-baseline.cu) · [全链路半精度紧致流转与 1-MMA 双缓冲 FlashAttention 优化实现](../../solutions/transformer/diffusion-transformer-block-opt.cu)
