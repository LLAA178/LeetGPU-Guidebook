# [GPT-2 Transformer Block](https://leetgpu.com/challenges/gpt-2-transformer-block)

这题不是某一个 kernel 难，而是整条计算图怎么串起来。

如果直接看 packed weights 很容易乱，最稳的方式是先把 block 拆成五段：

1. `LN1`
2. `QKV -> attention -> output projection`
3. 第一次 residual
4. `LN2`
5. `FC -> GELU -> projection -> residual`

当前实现走的是很朴素但清晰的分段流水：

- LayerNorm 单独 kernel
- QKV projection 单独 kernel
- attention 按 `(token, head)` 展开
- 输出投影走通用线性层
- FFN 再走一遍 `up -> GELU -> proj`

```cuda
extern "C" void solve(const float* x, float* output, const float* weights, int seq_len) {
  // allocate ln1 / qkv / attn / residual / ln2 / ffn buffers

  layerNorm<<<seq_len, 1>>>(x, ln1, weights, seq_len);
  qkv<<<seq_len, 256>>>(ln1, qkv_buf, weights, seq_len);

  attn<<<dim3(seq_len, kNumHeads), kHeadDim,
         static_cast<size_t>(seq_len) * sizeof(float)>>>(qkv_buf, attn_concat, weights, seq_len);

  linear_bias<<<linear_grid, 256>>>(
      attn_concat, attn_proj, weights + kWAttnOffset, weights + kBAttnOffset,
      seq_len, kDModel, kDModel);

  add_residual<<<(token_count + 255) / 256, 256>>>(x, attn_proj, residual1, token_count);
  layerNorm2<<<seq_len, 1>>>(residual1, ln2, weights, seq_len);
  ffn<<<seq_len, 256>>>(ln2, ff2, weights, seq_len);
  add_residual<<<(token_count + 255) / 256, 256>>>(residual1, ff2, output, token_count);
}
```

这一版的价值主要在于把 GPT-2 block 的结构完整跑通，而不是把每一层都做到最优。

里面最值得单独看的是 attention 这步：实现按 `(row, head)` 展开，一个 block 处理一个 query token 的一个 head，先算整行 score，再做 softmax，再拿权重去乘 `V`。

```cuda
__global__ void attn(const float* qkv, float* output, const float* weights, int seq_len) {
  int row = blockIdx.x;
  int head = blockIdx.y;
  int lane = threadIdx.x;
  if (row >= seq_len || head >= kNumHeads || lane >= kHeadDim) return;

  extern __shared__ float scores[];

  if (lane == 0) {
    // compute full score row
    // softmax over seq_len
  }
  __syncthreads();

  float acc = 0.0f;
  for (int j = 0; j < seq_len; ++j) {
    acc += scores[j] * V(row=j, head, lane);
  }
  output[row * kDModel + head * kHeadDim + lane] = acc;
}
```

所以这题的重点不是某一个花哨技巧，而是先把 transformer block 的数据流理顺：

- packed weights 怎么拆
- 中间 buffer 怎么接
- residual 放在什么位置
- attention 的 `(token, head, dim)` 映射怎么落到 kernel

完整代码：[`solutions/transformer/gpt-2-transformer-block.cu`](../../solutions/transformer/gpt-2-transformer-block.cu)

## 优化版

*环境: CUDA*

#### 题目理解与数据流分析

GPT-2（124M 规格）采用经典的 **Pre-Norm** 残差结构：每次进入多头自注意力（MHA）与前馈网络（FFN）之前先做带仿射参数的 LayerNorm，子层输出直接叠加回主干残差流。本题固定隐藏维 $D=768$、注意力头数 $H=12$（单头维度 $D_h=64$）、前馈维 $M_{\text{ffn}}=3072$、归一化偏置 $\epsilon=10^{-5}$，全部 $7,087,872$ 个参数（约 $27.04\text{ MiB}$）按 `(in_dim, out_dim)` 行主序紧凑打包在一维缓冲区 `weights` 中（线性层统一为 $Y = X W + b$，自注意力无因果掩码）。

对输入序列 $x \in \mathbb{R}^{S \times 768}$，完整计算流程共八个逻辑步骤：
1. **前置归一化 1**：$x_{\text{norm}} = \text{LN}_1(x; \gamma_1, \beta_1, \epsilon=10^{-5})$；
2. **QKV 融合线性层**：$[Q \mid K \mid V] = x_{\text{norm}} W_{\text{qkv}} + b_{\text{qkv}} \in \mathbb{R}^{S \times 2304}$，重排为多头布局 $(12, S, 64)$；
3. **多头缩放点积注意力**：每个头按缩放因子 $1/\sqrt{64} = 0.125$ 计算 $\text{head}_h = \text{Softmax}(0.125 \cdot Q_h K_h^\top) V_h$，拼接回 $(S, 768)$；
4. **注意力输出投影与残差 1**：$x' = x + (\text{Concat}(\text{head}_{0..11}) W_{\text{attn}} + b_{\text{attn}})$；
5. **前置归一化 2**：$h_{\text{norm}} = \text{LN}_2(x'; \gamma_2, \beta_2, \epsilon=10^{-5})$；
6. **FFN 升维与 Tanh 近似 GELU**：$f = \text{GELU}_{\tanh}(h_{\text{norm}} W_{\text{fc}} + b_{\text{fc}}) \in \mathbb{R}^{S \times 3072}$；
7. **FFN 降维与残差 2**：$\text{output} = x' + (f W_{\text{proj}} + b_{\text{proj}}) \in \mathbb{R}^{S \times 768}$。

以单 token 退化情形（$S=1$）快速核验数据流：当序列只有 1 个 token 时，任意头上的注意力分数标量经 Softmax 归一化后权重恒为 $1.0$，注意力输出直接等于该 token 的价值向量拼接 $V$，随即叠加线性投影回到 $x'$ 并进入两层 FFN。这也成为检验多头切分偏移与残差链路是否对齐的理想边界用例。

在评测规格 $S=1024$ 下，整块总算力为 $17.72\text{ GFLOP}$（四个 NN-GEMM 合计 $14.50\text{ GFLOP}$ 占 $81.8\%$，12 头自注意力 $3.22\text{ GFLOP}$ 占 $18.2\%$）。分步朴素实现慢在三处：多次启动独立转置/激活/残差核函数反复读写全局显存、具象化 $12 \times 1024 \times 1024 \times 4\text{ B} = 48\text{ MiB}$ 的注意力矩阵、以及默认无 `-arch` 编译与 `sm_75` 编译下的硬件指令集差异。

---

#### 七核端到端融合与双架构自适应加速

我们将整块 GPT-2 前向压缩为 **7 次核函数启动**，消除所有独立 `split/transpose`、独立 `GELU` 与独立残差核函数，并通过工作区生命周期复用（`Q/K/V` 的 $2304 S$ 空间在自注意力完成后直接复用于 FFN 的 $3072 S$ 中间激活）将 $S=1024$ 时的动态工作区降至仅 $18\text{ MiB}$：

##### 1. 精确匹配置换宽度的单遍寄存器 LayerNorm（`fused_ln_affine_768_kernel`）
针对 $D = 768 = 192 \times 4$ 的几何特性，每个 token 启动一个 $192$ 线程（$6$ 个 Warp）的线程块：每个线程恰好用一条 `float4` 指令读取 $4$ 个特征分量并驻留寄存器，通过 Warp 内异或洗牌与 $6$ 元素共享内存汇总一步算出均值 $\mu$ 与中心化逆标准差 $(\sigma^2 + 10^{-5})^{-1/2}$，随后合并读取 `gamma`、`beta` 完成仿射变换并向量化写回，全程只读一次输入、只写一次输出。

##### 2. 参数化尾声 NN-GEMM 模板（消除转置、激活与残差核函数）
四个大矩阵乘均为 $C[M, N] = A[M, K] B[K, N] + b$，且列宽 $N \in \{2304, 768, 3072\}$ 恒为 $128$ 的整数倍、内积维 $K \in \{768, 3072\}$ 恒为 $64$ 的整数倍。我们通过编译期模板参数融合三类寄存器尾声：
- **`kEpiQKVHeadMajor`**：QKV 累加加偏置后，按 `col < 768` / `col < 1536` 切分 $Q, K, V$，再按 `h = rem >> 6`、`dh = rem & 63` 直接以 `float2` 写入多头连续布局 `[12, S, 64]`；
- **`kEpiGeluTanh`**：FFN 第一层累加后直接在寄存器内完成 $0.5 z (1 + \tanh(\sqrt{2/\pi}(z + 0.044715 z^3)))$ 激活；
- **`kEpiResidualAdd`**：注意力输出投影与 FFN 降维投影直接在尾声中读取主干残差基底（`x` 或 `d_hidden`）完成原位相加输出。

##### 3. 在线 Softmax FlashAttention 与直接交错写回
12 个注意力头并行分块流式扫描 $K, V$，在寄存器内维护行最大值 $m$ 与指数和 $l$，对越过 `seq_len` 的尾部列施加 $-10^{30}$ 掩码以支持任意非对齐长度（如 $S=1, 2, 30, 100, 333$）。归一化后直接写回 `[S, 768]` 的 `h * 64 + dh` 槽位，完全省去注意力后的拼接转置核与 $48\text{ MiB}$ 中间矩阵。

##### 4. `cudaFuncGetAttributes` 运行时双通路自适应分发
- **SM 7.5+ Tensor Core 通路**：采用两级软件流水线（`BM=128, BN=64, BK=32`，$29.0\text{ KiB}$ 共享内存）。针对权重 $\mathcal{N}(0, 0.02^2)$ 易使直接残差落入 FP16 次正规数的问题，将残差放大 $2048$ 倍编码为正规 FP16 分量（2048x 3-MMA），左矩阵用 `ldmatrix.x4`、右矩阵用硬件转置 `ldmatrix.x4.trans` 直接送入 Tensor Core（Turing 双 `m16n8k8` / Ampere+ `m16n8k16`）；FlashAttention 的 $Q K^\top$ 同样使用 2048x 3-MMA 确保注意力权重分布精确无损；
- **默认 PTX 双缓冲 SIMT 通路**：NN-GEMM 采用 `BM=128, BN=128, BK=8` 双缓冲与 Warp 内 $4 \times 8$ 无 Bank 冲突分块，$B[8, 128]$ 按整 Warp $512\text{ B}$ 满带宽合并直写共享内存；SIMT FlashAttention 采用 $4$ 线程交错列段 `v * 16 + sub * 4` 实现无冲突共享内存广播。

---

#### 实测性能与精度对比

在 Tesla T4（$S=1024$，总算力 $17.72\text{ GFLOP}$，每次迭代前刷空 $16\text{ MiB}$ L2 缓存，取 15 次中位数）上的实测结果如下：

| 实现版本 | 编译选项 | 中位延迟 (ms) | 等效吞吐 (TFLOPS) | 相对分块基线加速比 | 最大绝对误差 (vs FP64) | 寄存器溢出 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 朴素逐行参考核 (`gpt-2-transformer-block.cu`) | `-O3 -arch=sm_75` | `80.308` | `0.22` | `0.31x` | — | `0 B` |
| 分步分块基线 (`baseline.cu`) | `-O3` / `-arch=sm_75` | `25.268` | `0.70` | `1.00x` | `4.28e-6` | `0 B` |
| 七核融合 + 无冲突双缓冲 SIMT (`opt.cu`) | 默认 `-O3` (`compute_52` PTX) | `6.038` | `2.93` | `4.19x` | `4.04e-6` | `0 B` |
| 七核融合 + 2048x 3-MMA TC + FlashAttn (`opt.cu`) | `-O3 -arch=sm_75` | `2.467` | **`7.18`** | **`10.24x`**（较逐行版 **`32.55x`**） | `2.05e-5` | `0 B` |

全部 12 组功能与极端边界测试（含 $S=1$ 单 token、全零输入、素数/奇数序列长度及非对齐偏移指针）在两种编译目标下均一次通过，最大误差远优于 `1e-3` 容差；提交 LeetGPU 官方 Tesla T4 实测耗时 **`5.03 ms`**，位列 **第 98.9 百分位**。

完整代码：[分步分块基线实现](../../solutions/transformer/gpt-2-transformer-block-baseline.cu) · [七核全融合与双引擎 FlashAttention 优化实现](../../solutions/transformer/gpt-2-transformer-block-opt.cu)
