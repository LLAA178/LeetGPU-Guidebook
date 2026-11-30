### [multi-head-latent-attention-decode](https://leetgpu.com/challenges/multi-head-latent-attention-decode)

**官方 T4 实测**（2026-11-30）：优化版通过全部测试，耗时 **1.02 ms**，提交时位于第 **75.0** 百分位。

一句话说明要算什么：实现 DeepSeek-V2/V3 的多头潜在注意力（MLA）单步解码。与传统多头注意力为每个头分别缓存完整 K/V 不同，MLA 在每个序列位置只缓存一份所有头共享的低维潜在向量 `c`（长度 `kv_lora_rank`）和旋转位置编码键 `k_pe`（长度 `rope_dim`）；推理时通过**权重吸收（Weight Absorption）**把投影矩阵 `W_UK` 提前并入查询 `q_nope`，全程在低维潜在空间完成注意力计算，最后再用 `W_UV` 投影回 `head_dim`：

$$\tilde{q}_h = q\_\text{nope}_h W\_UK_h, \qquad s_{h,t} = \frac{\tilde{q}_h \cdot c_t + q\_\text{pe}_h \cdot k\_\text{pe}_t}{\sqrt{\text{head\_dim} + \text{rope\_dim}}}$$

$$a_h = \text{softmax}(s_h), \qquad o_h = \left(\sum_{t=0}^{\text{seq\_len}-1} a_{h,t}\, c_t\right) W\_UV_h$$

先看一个小例子：设 `num_heads = 2, seq_len = 2, kv_lora_rank = 2, head_dim = 2, rope_dim = 1`，缩放系数为 $1/\sqrt{3}$。
- 头 0 的 `W_UK_0` 是单位阵，`q_tilde_0 = [1, 0]`，`q_pe_0 = [1]`，与两行 `kv_cache`（`[1, 0 | 0]` 和 `[0, 1 | 1]`）点积均为 `1`，softmax 权重为 `[0.5, 0.5]`，加权潜向量为 `[0.5, 0.5]`，乘 `W_UV_0 = [[1, 2], [3, 4]]` 得到 `[2.0, 3.0]`；
- 头 1 的 `W_UK_1` 交换两维，`q_tilde_1 = [1, 0]`，`q_pe_1 = [0]`，缩放后分数为 `[0.5774, 0]`，softmax 权重为 `[0.6405, 0.3595]`，经单位阵 `W_UV_1` 输出 `[0.6405, 0.3595]`。

**省了哪一步（核心优化思路）**

基准规模 `num_heads = 128, seq_len = 4096, kv_lora_rank = 512, head_dim = 128, rope_dim = 64` 下，核心计算分为五步：

1. **基线版（逐头标量计算）**：每个线程独立负责一个 `(h, t)` 或 `(h, r)` 元素，所有注意力头各自重复读取共享的 `kv_cache`（约 `9.44 MB`），导致总访存量膨胀上百倍。
2. **优化版（跨头共享 KV 缓存 + 3-MMA Tensor Core + Split-K + 向量化访存）**：
   - **Query 吸收与 `W_UV` 输出投影（`float4` 合并访存）**：`W_UK` 和 `W_UV` 各占 `33.55 MB`，属于带宽受限的矩阵-向量乘。将每个头的 `q_nope` 或潜向量 `l_h` 缓存在共享内存（shared memory，块内线程共享的高速片上内存）中，沿连续最内维做 `float4` 128 位合并访存；`W_UV` 投影阶段由 4 个 Warp（线程束，32 线程一组）沿 `kv_lora_rank` 并行切分后归约。同时在吸收阶段直接把 `scale * log2(e)` 乘入 `q_abs`，省去后续 softmax 的乘法开销。
   - **`Q_abs @ KV_cache^T` 与 `A @ C`（SM 7.5 3-MMA Tensor Core + Split-K）**：128 个注意力头共享同一份 `kv_cache`，把 128 个头打包成矩阵乘 `(128, 576) x (576, 4096)` 和 `(128, 4096) x (4096, 512)`，计算强度高达 `64 FLOPs/byte`。在支持 Tensor Core（矩阵乘加速单元）的架构上，将每个 `float32` 拆成 `hi + lo` 两个 `fp16`，用 3 次 `mma.sync.aligned.m16n8k8` 达到 FP32 级精度；对低架构 PTX 编译目标保留完整的 SIMT（单指令多线程）分块矩阵乘回退路径。`A @ C` 阶段额外沿 `seq_len` 做 **Split-K**（`split_k = 4`）将 Block 数从 16 扩充到 64 以打满全部 SM（流式多处理器）。
   - **Softmax（`exp2f` + `float4`）**：分数矩阵仅 `2.1 MB`，可驻留在 L2 缓存内，单 Block 负责一行，使用 `float4` 向量化扫描、Warp Shuffle 归约与 `exp2f` 快速完成归一化。

**实测结果（本地实测，`num_heads = 128, seq_len = 4096, kv_lora_rank = 512, head_dim = 128, rope_dim = 64`，L2 清空配对计时，FP64 参考对拍）**

| 版本 | 最大误差 (`max_abs_err`) | 中位耗时 | 加速比 |
| --- | --- | --- | --- |
| Baseline（逐头标量实现） | `3.278e-07` | `11.217 ms` | `1.00×` |
| Optimized（3-MMA Tensor Core + Split-K + `float4`） | `6.281e-06` | `0.541 ms` | `20.73×` |

> 注：优化版在默认低架构 PTX 与 `sm_75` 两种编译目标下均通过全部边界与基准用例对拍，寄存器溢出均为 `0 bytes`。

完整代码：
- 基线版：[`solutions/transformer/multi_head_latent_attention_decode_baseline.cu`](../../solutions/transformer/multi_head_latent_attention_decode_baseline.cu)
- 优化版：[`solutions/transformer/multi_head_latent_attention_decode_opt.cu`](../../solutions/transformer/multi_head_latent_attention_decode_opt.cu)
