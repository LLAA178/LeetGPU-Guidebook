### [Diffusion Transformer Block](https://leetgpu.com/challenges/diffusion-transformer-block)

**官方 T4 实测**（2026-11-30）：优化版通过全部测试，耗时 **9.13 ms**，提交时位于第 **87.5** 百分位。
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

在性能评测规格（$B=4, S=1024$，总 token 数 $M = B \cdot S = 4096$）下，整块算力需求达 $34.37\text{ GFLOP}$：四次大矩阵乘（QKV $6.44\text{ GFLOP}$、$W_o$ $2.15\text{ GFLOP}$、FC1 $8.59\text{ GFLOP}$、FC2 $8.59\text{ GFLOP}$）占 $75\%$，双向自注意力（$Q K^\top$ 与 $P V$ 合计 $8.59\text{ GFLOP}$）占 $25\%$。若按公式逐算子拆成十余个核函数，不仅要反复转置 QKV 与注意力输出，还会具象化 $32 \times 1024 \times 1024 \times 4\text{ B} = 128\text{ MiB}$ 的注意力分数矩阵，严重拖慢端到端吞吐。

---

#### 端到端八核融合与双架构自适应加速

我们将整个 DiT Block 压缩为紧凑的 **8 次核函数启动**，彻底消除所有独立转置核、独立激活核、独立残差核以及 $O(S^2)$ 注意力中间显存，并通过生命周期复用将动态工作区压缩至仅 $48\text{ MiB}$（`Q/K/V` 缓冲区在注意力结束后直接复用于 MLP 的 $2048$ 维中间层）：

##### 1. 跨样本单次流式读取的 `adaLN` 调制核（`silu_adaln_proj_kernel`）
$W_{\text{ada}}$ 尺寸为 $3072 \times 512$（$6.29\text{ MiB}$，超过 Tesla T4 的 $4\text{ MiB}$ L2 缓存）。我们先由线程块协作计算全部样本的 $\text{SiLU}(c)$ 并缓存在共享内存 `s_csilu[B][512]` 中，随后每个 Warp 绑定一行输出通道 $n \in [0, 3072)$，以 `float4` 合并读取一次 `W_ada[n, :]` 驻留于寄存器，循环点乘全部 $B$ 个样本的条件向量，使 $6.29\text{ MiB}$ 权重在整个阶段只从显存读取唯一一次。

##### 2. 寄存器驻留的单遍 LayerNorm + 调制融合（`fused_ln_modulate_kernel`）
每个 token 分配 $128$ 个线程，每线程恰好用一次 `float4` 读取 $4$ 个特征分量（$128 \times 4 = 512$）并常驻寄存器，经 Warp 内异或洗牌求均值与中心化方差后，直接读取对应样本 `b = m / seq_len` 的 `scale` 与 `shift`（注意批步长为 $3072$）完成调制并一次写出。

##### 3. 统一 NT-GEMM 模板与三类寄存器尾声融合
注意到全部四个大线性层均满足 $C[M, N] = A[M, K] B[N, K]^\top + b$，输入矩阵 $A$ 与权重矩阵 $B$ 的内积维 $K$ 在内存中全部连续对齐！我们将其统一为一个参数化尾声模板 `Mode`：
- **`kEpiQKVHeadMajor`**：QKV 投影累加完成后，在尾声中直接按 `qkv_part = col >> 9`、`h = (col & 511) >> 6`、`dh = col & 63` 计算目标偏移，将结果直接以对齐 `float2` 写入多头连续布局 `[B*8, S, 64]`，省去独立 `split + transpose` 核函数；
- **`kEpiGeluTanh`**：FC1 累加加偏置后直接在寄存器中完成 $0.5 z (1 + \tanh(\sqrt{2/\pi}(z + 0.044715 z^3)))$ 激活再落盘；
- **`kEpiGatedRes`**：$W_o$ 与 FC2 累加后直接读取 `gate_msa` / `gate_mlp` 与残差基底（`x` 或 `x1`），一条融合乘加完成门控残差更新。

##### 4. 在线 Softmax 双向 FlashAttention + 直接交错写回
自注意力阶段按 `(bh, q_tile)` 并行切分，完全不落地 $S \times S$ 矩阵：
- 在线维护每行局部最大值 $m$ 与归一化分母 $l$，对跨出 `seq_len` 尾部的列填充 $-10^{30}$ 掩码，天然兼容 $S=1, 3, 30, 255$ 等任意非对齐序列长度；
- 所有 KV 分块累加完毕并除以 $l$ 后，直接写回到 token 主序 `[B*S, 512]` 的对应头切片 `h * 64 + dh`，省去注意力后的二次转置核函数。

##### 5. `sm_75` 2048x 3-MMA Tensor Core 与无冲突双缓冲 SIMT 自动分发
主机端首次调用时通过 `cudaFuncGetAttributes` 检测编译目标：
- **SM 7.5+ Tensor Core 通路**：由于权重满足 $\mathcal{N}(0, 0.02^2)$，直接做 FP16 截断残差会落入次正规数区间。我们将残差放大 $2048$ 倍后编码为第二个正规 FP16 分量，同时利用 $A[M, K]$ 与 $B[N, K]$ 均按 $K$ 连续的天然优势，两侧共享内存全部采用非转置 `ldmatrix.sync.aligned.m8n8.x4` 满吞吐喂给 Tensor Core（在 Turing 上展开为双 `m16n8k8` 指令，在 Ampere+ 上使用 `m16n8k16`）；FlashAttention 的 $Q K^\top$ 同样采用 2048x 3-MMA 保持精确注意力分布，$P V$ 则通过 `ldmatrix.x4.trans` 直接硬件转置读取 $V$ 分块；
- **默认 PTX 双缓冲 SIMT 通路**：NT-GEMM 采用 Warp 内 $4 \times 8$ 线程块映射消除共享内存 `float4` 读取的 Bank 冲突；SIMT FlashAttention 让同组 $4$ 个线程交错持有 `v * 16 + sub * 4` 列段，实现全局合并读写与无冲突共享内存广播。

---

#### 实测性能与精度对比

在 Tesla T4（评测规格 $B=4, S=1024$，总算力 $34.37\text{ GFLOP}$，每次计时前刷空 $16\text{ MiB}$ L2 缓存，取 15 次中位数）上的实测表现如下：

| 实现版本 | 编译选项 | 中位延迟 (ms) | 等效吞吐 (TFLOPS) | 相对基线加速比 | 最大绝对误差 (vs FP64) | 寄存器溢出 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 分步具象化基线 (`baseline.cu`) | `-O3` / `-arch=sm_75` | `45.773` | `0.75` | `1.00x` | `1.54e-6` | `0 B` |
| 八核融合 + 双缓冲无冲突 SIMT (`opt.cu`) | 默认 `-O3` (`compute_52` PTX) | `12.138` | `2.83` | `3.81x` | `1.60e-6` | `0 B` |
| 八核融合 + 2048x 3-MMA TC + FlashAttn (`opt.cu`) | `-O3 -arch=sm_75` | `5.428` | `6.33` | **`8.43x`** | `6.41e-6` | `0 B` |

全部 12 组功能与边界测试（含单样本单 token `B=1, S=1`、全零隐藏态、全零条件向量、素数/奇数序列长度、`16x16` 与 `14x14` 视觉潜空间网格以及非对齐偏移指针）在两种编译模式下均全部通过，最大误差比题目容差 `1e-3` 小两个数量级以上。

完整代码：[分步具象化基线实现](../../solutions/transformer/diffusion-transformer-block-baseline.cu) · [八核全融合与双引擎 FlashAttention 优化实现](../../solutions/transformer/diffusion-transformer-block-opt.cu)
