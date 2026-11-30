### [softcapped-sliding-window-attention](https://leetgpu.com/challenges/softcapped-sliding-window-attention)

**官方 T4 实测**（2026-11-30）：优化版通过全部测试，耗时 **6.91 ms**，提交时位于第 **42.9** 百分位。

一句话说明要算什么：这是 Gemma 2 局部注意力层使用的**带 Logit Soft-capping 的因果滑动窗口分组查询注意力（GQA）**。给定 `Q`（`num_q_heads × seq_len × head_dim`）和 `K`、`V`（`num_kv_heads × seq_len × head_dim`），每个查询头 `h` 共享键/值头 `g = h / (num_q_heads / num_kv_heads)`；每个查询位置 `i` 只关注自身及之前最多 `window_size - 1` 个键（即 `j ∈ [max(0, i - window_size + 1), i]`），并将缩放点积分数用 `softcap · tanh(score / softcap)` 压平后再做 Softmax 加权求和。

先看一个小例子：假设 `num_q_heads = 2, num_kv_heads = 1, seq_len = 3, head_dim = 2, window_size = 2, softcap = 1.0`。
- 位置 `0` 只看键 `0`；
- 位置 `1` 看键 `0, 1`；
- 位置 `2` 只看键 `1, 2`（键 `0` 已滑出大小为 2 的窗口）。

每个有效位置 `(i, j)` 先把点积除以 `sqrt(head_dim) · softcap`，经过 `tanh` 压缩再乘回 `softcap`，最后在窗口内做 Softmax 并对 `V` 加权求和。

**省了哪一步（核心优化思路）**

1. **基线版（Warp 级 Online Softmax）**：每个 Warp（32 线程）负责单个 `(head, q_row)`，直接从 `max(0, q_row - window_size + 1)` 扫到 `q_row`，预乘 `1 / (sqrt(head_dim) · softcap)` 到寄存器中的 `Q`，用 Online Softmax（在线维护当前最大值 `m` 和归一化分母 `l`）和 Warp Shuffle 规约完成计算，无需把中间分数矩阵写回显存。
2. **优化版（FlashAttention 滑动窗口分块 + SM 7.5 3-MMA FP16 拆分 Tensor Core + `tanh.approx.f32` / `exp2f`）**：官方基准形状 `num_q_heads = 16, num_kv_heads = 4, seq_len = 4096, head_dim = 64, window_size = 1024, softcap = 10.0` 的有效计算量约 `15.0 GFLOPs`、总数据量仅约 `40 MB`，属于强计算密集型任务。优化版针对 `head_dim = 64` 设计了 `Br = 64, Bc = 32`（4 Warp / 128 线程，每 Warp 负责 16 行 `Q`）的分块内核：
   - **跳过窗口外 K/V 块**：每个 Q 块仅遍历 `[max(0, q_block_row - window_size + 1), q_block_row + q_len - 1]` 范围内的 K/V 分块，内部完整块走无掩码分支路径；
   - **3-MMA FP16 拆分保持 FP32 精度**：将 FP32 的 `Q`、`K`、`P`、`V` 拆为 `x = x_hi + x_lo` 两段 FP16，用 SM 7.5 `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32` 计算 `a_hi·b_hi + a_hi·b_lo + a_lo·b_hi`，同时把 `sV` 转置排布且按无 Bank Conflict 步长填充（共享内存 `28 KB`，支持每 SM 2 块驻留、零寄存器溢出）；
   - **寄存器内直通 `P @ V` + 硬件近似指令**：`m16n8` 累加器布局与下阶段 `A` 片段一致，Softmax 权重 `P` 在寄存器内直接拆分送入 `P @ V`，无需经共享内存中转；Softcap 与指数采用单指令 `tanh.approx.f32` 与 `exp2f`（预合并 `softcap · log2(e)`）；网格按 `(num_q_heads, num_q_blocks)` 排布，让共享同一 KV 头的查询头在 L2 缓存中复用 `K`/`V`；
   - **完整回退路径**：`__CUDA_ARCH__ < 750` 时在内核内提供完整 SIMT 回退，非 64 维输入自动走通用 Warp 内核。

**实测结果（本地 T4 GPU0，`16×4×4096×64, window=1024, softcap=10.0`，L2 Flush 对拍 FP64 参考）**

| 版本 | 编译目标 | 最大误差 (`max_err`) | 平均耗时 | 加速比 |
| --- | --- | --- | --- | --- |
| Baseline（Warp Online Softmax） | `sm_75` | `1.192e-07` | `43.4668 ms` | `1.00×` |
| Optimized（SIMT 回退路径） | 默认 PTX | `1.192e-07` | `36.4180 ms` | `1.19×` |
| Optimized（3-MMA Tensor Core） | `sm_75` | `1.729e-06` | `2.7166 ms` | `16.00×` |

完整代码：
- 基线版：[`solutions/transformer/softcapped_sliding_window_attention_baseline.cu`](../../solutions/transformer/softcapped_sliding_window_attention_baseline.cu)
- 优化版：[`solutions/transformer/softcapped_sliding_window_attention_opt.cu`](../../solutions/transformer/softcapped_sliding_window_attention_opt.cu)
