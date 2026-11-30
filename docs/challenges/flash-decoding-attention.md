### [flash-decoding-attention](https://leetgpu.com/challenges/flash-decoding-attention)

**官方 T4 实测**（2026-11-30）：优化版通过全部测试，耗时 **10.65 ms**，提交时位于第 **41.7** 百分位。

一句话说明要算什么：大模型长上下文解码阶段，少量查询向量 `Q`（形状 `T × H × D`，通常 `T = 1`）要对很长的键值缓存 `K, V`（形状 `S × H × D`，`S` 可达数万）做缩放点积注意力。对每个查询 `t` 和注意力头 `h`，按 `s_{t,s} = (Q_{t,h} · K_{s,h}) / sqrt(D)` 计算注意力分数，再做数值稳定的 Softmax 加权求和得到 `output_{t,h}`，且不能把完整的 `T × S` 分数矩阵写回显存。

先看一个小例子：取 `T = 2, S = 3, H = 1, D = 2`，`Q = [[1, 0], [0, 1]]`，`K = [[1, 0], [0, 1], [1, 1]]`，`V = [[1, 2], [3, 4], [5, 6]]`。
- 第 0 个查询 `[1, 0]` 与 `K` 的点积除以 `sqrt(2)` 为 `[0.7071, 0, 0.7071]`，经 Softmax 归一化后加权 `V` 得到 `[3.0000, 4.0000]`；
- 第 1 个查询 `[0, 1]` 与 `K` 的点积除以 `sqrt(2)` 为 `[0, 0.7071, 0.7071]`，加权 `V` 得到 `[3.4067, 4.4067]`。

**省了哪一步（核心优化思路）**

1. **基线版（单 Block 负责单头 + 顺序在线 Softmax）**：每个 Block 负责一对 `(t, h)`，共启动 `T × H` 个 Block，在序列维度 `S` 上顺序扫描并维护在线 Softmax 状态 `(m, l, acc)`。当 `T = 1, H = 32` 时总共只有 32 个 Block，既无法占满 GPU 的全部流多处理器（SM），每次迭代还需做两次块内同步与标量访存，带宽利用率很低。
2. **优化版（两阶段 Split-KV Flash-Decoding + Warp 级 `float4` 合并访存 + 寄存器常驻 + `exp2f`）**：在基准规模 `T = 1, S = 65,536, H = 32, D = 128` 下，`K` 和 `V` 总读取量约 `2.15 GB`，计算量仅约 `1.07 GFLOPs`，属于典型的访存受限（Memory-Bound）算子。优化版从三个方面把显存带宽吃满：
   - **沿 `S` 维切分（Split-KV）**：把长序列切成 `num_splits`（基准规模下为 32）段，启动 `num_splits × H × T = 1024` 个 Block 并行扫描，充分占满全部 SM 并掩盖显存延迟；当 `S` 较短（`num_splits == 1`）时直接写回 `output`，跳过第二阶段。
   - **单 Warp 零共享内存内循环**：对于 `D = 128` 且 16 字节对齐的主路径，一个 Warp（32 线程，线程束）中每个线程用 `float4`（一次读 4 个 `float`）恰好覆盖完整 `D = 128`，单次 `__ldg` 读取即为完美合并的 512 字节访存。每个线程将预缩放后的 `Q`（乘以 `rsqrt(D) * log2(e)`）与局部累加器 `acc` 常驻寄存器，内循环只需 Warp Shuffle（线程束内寄存器洗牌规约）求点积，再用 `exp2f` 完成在线 Softmax，全程零共享内存读写、零 `__syncthreads()`、零寄存器溢出（0 bytes spill）。
   - **轻量第二阶段 LSE 归约**：各段结束后，Block 内 8 个 Warp 在共享内存归约出本段的归一化局部输出 `partial_out` 和局部对数指数和 `partial_lse`（总中间缓冲仅约 `516 KB`），第二阶段由每个 `(t, h)` 对应一个 Warp 用 Log-Sum-Exp 稳定归约合并出最终 `output`。对于非 128 维或未对齐输入，自动回退到通用标量 Split-KV 路径。

**实测结果（本地实测，`T = 1, S = 65,536, H = 32, D = 128`，L2 清空配对计时，FP64 参考对拍）**

| 版本 | 最大误差 (`max_abs_err`) | 平均耗时 | 有效带宽 | 加速比 |
| --- | --- | --- | --- | --- |
| Baseline（单 Block 顺序在线 Softmax） | `1.359e-05` | `59.276 ms` | `36.23 GB/s` | `1.00×` |
| Optimized（Split-KV + `float4` + `exp2f`） | `1.238e-05` | `6.866 ms` | `312.76 GB/s` | `8.63×` |

> 注：以上最大误差为全部覆盖用例（含 `D = 1, 2, 13, 64, 128, 256`、`T = 1..16` 及极端分数区间 `[-6, 6]`）中的最坏值；基准规模下优化版最大误差为 `4.209e-09`。

完整代码：
- 基线版：[`solutions/transformer/flash_decoding_attention_baseline.cu`](../../solutions/transformer/flash_decoding_attention_baseline.cu)
- 优化版：[`solutions/transformer/flash_decoding_attention_opt.cu`](../../solutions/transformer/flash_decoding_attention_opt.cu)
