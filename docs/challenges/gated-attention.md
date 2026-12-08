### [gated-attention](https://leetgpu.com/challenges/gated-attention)

**官方 T4 实测**（2026-12-08）：优化版 v2 通过全部测试，耗时 **2.86 ms**，提交时位于第 **90.0** 百分位（较旧版官方 `7.20 ms` / 第 `88.9` 百分位提速 **2.52×**）。

一句话说明要算什么：在标准多头因果自注意力（Multi-Head Causal Self-Attention）的基础上，把层输入 `X`（形状 `M × d_model`）乘上可学习门控权重 `W_g`（形状 `d_model × d_model`）得到门控对数几率 `G = X W_g`，对每个注意力头的输出逐元素乘上 `sigmoid(G_j)` 并拼接回 `output`（形状 `M × d_model`）。

核心公式（第 `j` 个头，列区间 `[j·d_k, (j+1)·d_k)`，`d_k = d_model / h`）：
- `head_j = softmax(Q_j K_j^T / sqrt(d_k) + causal_mask) V_j`
- `output_j = head_j ⊙ sigmoid(G_j)`

**省了哪一步（核心优化思路）**

1. **基线版（Warp 级 Online Softmax + 融合门控）**：一个 Warp（32 线程）负责一个 `(head, row)`，先按因果约束 `k <= row` 做 Online Softmax（在线维护当前最大值 `m` 和归一化分母 `l`，无需将 `M × M` 注意力分数矩阵写回显存），随后在寄存器输出写回前直接计算当前行对应列的门控点积 `X[row, :] · W_g[:, col]` 并乘上 `sigmoid`，避免单独落盘 `G` 矩阵。
2. **优化版（SM 7.5 3-MMA FP16 拆分 Tensor Core FlashAttention + 融合 3-MMA 门控尾声）**：
   - **3-MMA FP16 拆分**：将每个 FP32 元素拆成 `x = x_hi + x_lo` 两份 FP16，用 3 次 `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32`（`hi×hi + hi×lo + lo×hi`）逼近 FP32 矩阵乘，在保持约 `2e-6` 级精度的同时充分利用 Turing Tensor Core 算力。
   - **零 `sQ` / 零 `sP` 共享内存**：针对主流头维 `d_k = 64`，每个 Block 含 4 个 Warp（128 线程），处理 `Br = 64` 行查询（每 Warp 16 行）与 `Bc = 32` 行键值。`Q_hi/Q_lo` 常驻寄存器；`S = Q K^T` 的 MMA 累加器布局与 `P @ V` 的 A 操作数布局天然一致，在线 Softmax 仅需 4 线程组内 Warp Shuffle（`xor 1/2`）即可完成，`P` 直接留在寄存器中参与 `P @ V`，无需经共享内存中转。
   - **XOR 无冲突行主序共享内存 + 硬件 `ldmatrix` + 3 blocks/SM**：将 `sK`/`sV` 与门控阶段的 `sX`/`sW` 合并在 **`16 KiB`（`16,384 B`）** 共享内存 union 中，采用 XOR 无冲突行主序并用 `uint2`（`STS.64`）向量化写入（消除原版 `V`/`W_g` 标量转置带来的共享内存 bank conflict）；`Q K^T`、`P V` 与融合门控投影 `X W_g` 全部改用硬件 `ldmatrix.sync.aligned.m8n8.{x2, x4, x4.trans}` 加载操作数。配合 `134` 寄存器（`0` 字节溢出）与 `__launch_bounds__(128, 3)`，单 SM 可同时驻留 **3 个 Block（12 Warp）**，并将 `Q` 预乘 `rsqrtf(d_k) * log2(e)` 以单指令 `exp2f` 计算指数，辅以逆序 Block 调度与内部完整分块无分支路径。
   - **融合 3-MMA 门控尾声与完整回退**：复用同一块 `16 KiB` 共享内存，以 `K = 32` 分块用同样的 3-MMA + `ldmatrix` 引擎计算当前 `64 × 64` 头的门控矩阵 `G = X W_g_head`，在寄存器内直接乘 `sigmoid(G)` 后以 `float2` 合并写回 `output`，完全省去门控中间张量的全局显存读写；对于非 `d_k = 64` 或低于 `sm_75` 的编译目标，提供完整的通用 SIMT 回退路径。

**本地冷 L2 配对实测（`M = 4096, d_model = 512, h = 8`，FP64 参考对拍）**

| 版本 | 最大误差 (`max_abs_err`) | 中位耗时（3 轮均值） | 平均耗时 | 对比上一版 / 基线 |
| --- | --- | --- | --- | --- |
| Baseline（Warp Online Softmax + 融合门控） | `1.197e-07` | `103.3773 ms` | `104.0255 ms` | `1.00×` |
| Optimized v1（标量转置 + `20 KB` smem / 2 blocks/SM） | `2.011e-06` | `3.6997 ms` | `3.4913 ms` | — |
| Optimized v2（XOR 无冲突 + `ldmatrix` + `16 KiB` smem / 3 blocks/SM） | `1.252e-06` | `1.8989 ms` | `2.2021 ms` | 较 v1 **`1.95×`** |

> 注：以上本地冷 L2 对照中，默认无 `-arch`（PTX SIMT 回退路径）下 v2 同样 0 字节溢出，最大绝对误差 `3.278e-07`。

完整代码：
- 基线版：[`solutions/transformer/gated_attention_baseline.cu`](../../solutions/transformer/gated_attention_baseline.cu)
- 优化版：[`solutions/transformer/gated_attention_opt.cu`](../../solutions/transformer/gated_attention_opt.cu)
