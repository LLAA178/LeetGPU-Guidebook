### [Llama Transformer Block](https://leetgpu.com/challenges/llama-transformer-block)
*环境: CUDA*

给定形状为 `[seq_len, 512]` 的单精度序列输入 `x`、紧凑拼接的全部层权重 `weights`（含两套 RMSNorm 缩放向量、`W_Q [512, 512]`、`W_K [128, 512]`、`W_V [128, 512]`、`W_O [512, 512]`、`W_gate [1408, 512]`、`W_up [1408, 512]`、`W_down [512, 1408]`，二维投影矩阵均按 `(out_dim, in_dim)` 行主序存储）以及预计算旋转位置编码表 `cos, sin [seq_len, 32]`，执行一层完整的 Llama 解码器块（前置 RMSNorm + 对半拆分旋转位置编码 RoPE + `8` 个查询头共享 `2` 个键值头的因果分组查询注意力 GQA + 残差连接 + 前置 RMSNorm + SwiGLU 前馈网络 + 残差连接），输出形状为 `[seq_len, 512]`。

用一组简化的双位置单键值对例子（`seq_len = 2, D = 2, head_dim = 2`，RMSNorm 缩放全为 `1`、各投影矩阵取单位阵、`eps = 0`）走一遍核心步骤：令输入 `x = [[3, 4], [0, 2]]`，位置 `0` 的旋转角为 `0`（`cos = 1, sin = 0`），位置 `1` 的旋转角为 `π/2`（`cos = 0, sin = 1`）：
- **前置 RMSNorm**：第 0 行均方根 `sqrt((9 + 16) / 2) = sqrt(12.5) ≈ 3.5355`，归一化后为 `[0.8485, 1.1314]`；第 1 行均方根 `sqrt((0 + 4) / 2) = 1.4142`，归一化后为 `[0, 1.4142]`。
- **对半拆分 RoPE**：对向量 `[u_0, u_1]` 施加 `[u_0 cos - u_1 sin, u_1 cos + u_0 sin]`。位置 0 保持 `q_0 = k_0 = [0.8485, 1.1314]`；位置 1 旋转 `90°` 得到 `q_1 = k_1 = [-1.4142, 0]`，而值向量不旋转，保持 `v_0 = [0.8485, 1.1314], v_1 = [0, 1.4142]`。
- **因果 GQA 与残差前馈**：位置 0 受因果掩码限制仅关注自身，注意力输出即 `v_0`（所有归属同一键值组的 4 个查询头复用同一份 `k, v`）；位置 1 对位置 `0, 1` 的内积乘上 `1 / sqrt(head_dim)` 后做 Softmax 加权求和，再叠加上残差 `x`，最后经第二道 RMSNorm 与 `SiLU(gate) * up` 门控前馈网络回加到残差主干。

> baseline：14 趟逐阶段拆分核函数 + 两遍扫描朴素因果注意力

基线版按计算图逐算子拆成 14 次串行核函数启动：两道 RMSNorm、三次独立 `Q / K / V` 朴素矩阵乘、两次 RoPE 原地旋转、按 `(seq, head)` 逐行两遍重读全局键值向量的 `O(S^2)` 因果 GQA 核函数、`W_O` 投影、残差相加、两次独立 `gate / up` 投影、SwiGLU 逐元素激活，以及 `W_down` 投影与最终残差相加。在 `seq_len = 2048` 时，10 份中间激活缓冲反复落盘全局显存，两遍扫描注意力与 `16×16` 标量矩阵乘均无法利用硬件张量核心吞吐。

```cuda
linear_nt_baseline_kernel<<<dim3((kQDim + 15) / 16, (seq_len + 15) / 16), blk16>>>(
    d_xnorm, weights + kOWq, d_q, seq_len, kQDim, kD);
linear_nt_baseline_kernel<<<dim3((kKVDim + 15) / 16, (seq_len + 15) / 16), blk16>>>(
    d_xnorm, weights + kOWk, d_k, seq_len, kKVDim, kD);
linear_nt_baseline_kernel<<<dim3((kKVDim + 15) / 16, (seq_len + 15) / 16), blk16>>>(
    d_xnorm, weights + kOWv, d_v, seq_len, kKVDim, kD);
// 随后依次启动两次 RoPE、两遍扫描因果 GQA、W_O、残差、RMSNorm2、W_gate、W_up、SwiGLU、W_down 与残差
```

> optimized：7 核深度融合流水线 + 零洗牌三重残差 Tensor Core FlashAttention

在官方性能评测规模 `seq_len = 2048` 下，整层总计约 `15.84 GFLOP`（线性投影约 `11.55 GFLOP`，因果注意力约 `4.29 GFLOP`），全部模型权重仅 `11.28 MB`。优化版将流水线压缩为 **7 次零溢出核函数启动**，并通过 `cudaFuncGetAttributes` 在运行时自动分派 `sm_75` 三重 `mma` Tensor Core 路径与向量化双缓冲 `float4` SIMT 路径：
- **单行全寄存器 `float4` RMSNorm**：`D = 512` 恰好对应 `128` 个线程各持 `1` 个 `float4`（4 个浮点数全程驻留寄存器），一次蝶形规约算出 `rsqrtf(mean_sq + 1e-5f)` 后直接乘以缩放权重写出，避免二次读取全局显存。
- **`[W_Q; W_K; W_V]` 合并投影 + 片上对半 RoPE + 头主序直写**：权重缓冲区中 `W_Q (512×512)`、`W_K (128×512)`、`W_V (128×512)` 天然连续排列为一个 `[768, 512]` 矩阵（对应 `12` 个宽度为 `64` 的注意力头分块）。核函数在尾声阶段对前 `10` 个头块（`8` 个查询头 + `2` 个键头）直接在片上共享内存同时取出前半维 `c` 与后半维 `c + 32` 完成 RoPE 旋转，并直接按头主序 `[H, seq_len, 64]` 写出 `Q, K, V`，省去两次独立矩阵乘、两次 RoPE 启动以及整张张量的重排拷贝。
- **寄存器布局同构的零洗牌因果 GQA FlashAttention**：取分块 `Br = 64, Bc = 32, D = 64`（片上共享内存仅 `18.0 KiB`，每 SM 可并发驻留多个线程块），按因果有效长度从大到小逆序调度行块以消除尾部负载不均。在 `sm_75` 路径下，`mma.sync.aligned.m16n8k8.row.col.f32.f16.f32` 计算 `S = Q @ K^T` 产出的 4 个寄存器恰好对应 `[row0..row1, col0..col1]` 2×2 布局，与下一阶段计算 `O += P @ V` 所需的左操作数 `.row` 半精度片段在线程归属上完全同构——因此在线 Softmax 更新完毕后无需任何跨线程洗牌或片上共享内存回写，直接打包成半精度送入 `P @ V`（配合 `ldmatrix.x4.trans` 硬件转置读取行主序 `sV`）。同时全部键值张量 `K + V` 仅占 `2.10 MB`，4 个同组查询头可在 L2 缓存内高速命中复用，输出直接落入行主序 `[seq_len, 512]`。
- **成对门控 `Gate + Up` 融合与尾声残差融合**：前馈层每个线程块读取一次归一化输入，上下半线程块并行加载 `W_gate` 与 `W_up`，按行块内层的二维网格顺序最大化 L2 权重命中率，在寄存器内直接完成 `SiLU(gate) * up`；`W_O` 与 `W_down` 两道下投影均采用 `NT` 硬件 `ldmatrix` 免转置核函数（因为 `W` 按 `(out_dim, in_dim)` 存储，`W^T` 的 K 维在内存中天然连续，可直接用非转置 `ldmatrix.x4` 满带宽加载），并在核函数尾声直接融合残差加法。

```cuda
// S = Q @ K^T 的 m16n8k8 输出片段与 O += P @ V 的左操作数布局完全同构，零洗牌直接衔接
uint32_t p01_f16 = pack_half2(s[jc][0] * kInvPScale, s[jc][1] * kInvPScale);
uint32_t p23_f16 = pack_half2(s[jc][2] * kInvPScale, s[jc][3] * kInvPScale);
mma_m16n8k8_f32_f16(o_acc[id][0], o_acc[id][1], o_acc[id][2], o_acc[id][3],
                    p01_f16, p23_f16, v_frag[jc][id]);
```

在 Tesla T4 上对官方性能规模 `seq_len = 2048` 实测（每次计时前刷空 `16 MiB` L2 缓存，取 15 轮中位数）：14 阶段基线耗时 `94.18 ms`（`0.17 TFLOPS`）；7 核融合双缓冲 SIMT 回退路径降至 `10.12 ms`（`1.57 TFLOPS`，提速 `9.31x`）；启用三重 `mma` 线性投影与零洗牌 Tensor Core FlashAttention 后进一步压至 **`1.73 ms`**（较基线提速 **`54.39x`**，整层端到端等效单精度吞吐达 **`9.15 TFLOPS`**，与全单精度参考实现最大绝对偏差仅 `5.36e-6`）；提交 LeetGPU 官方 Tesla T4 实测耗时 **`4.40 ms`**，位列 **第 96.4 百分位**。

完整代码：[baseline](../../solutions/transformer/llama-transformer-block-baseline.cu) · [opt](../../solutions/transformer/llama-transformer-block-opt.cu)
