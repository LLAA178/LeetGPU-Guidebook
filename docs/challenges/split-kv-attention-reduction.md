### [split-kv-attention-reduction](https://leetgpu.com/challenges/split-kv-attention-reduction)

一句话说明要算什么：在 Flash-Decoding 解码长 KV Cache 时，KV 序列会被切成 `num_splits` 段分别算注意力，得到每段的局部输出 `partial_out`（形状 `(num_splits, num_heads, head_dim)`）和局部对数指数和 `partial_lse`（形状 `(num_splits, num_heads)`）；本题用 Log-Sum-Exp 稳定归约把各段合并为最终输出 `output`（形状 `(num_heads, head_dim)`）：对每个注意力头 `h` 先取最大对数指数和 `m_h = max_s partial_lse[s, h]`，再算权重 `w[s, h] = exp(partial_lse[s, h] - m_h)`，最后按归一化权重加权平均 `partial_out[s, h, d]`。

先看一个小例子：假设 `num_splits = 2, num_heads = 2, head_dim = 2`。
- 头 0 两段 `partial_lse` 都是 `0`，权重各为 `1/2`，输出是 `[1, 2]` 和 `[3, 4]` 的平均 `[2, 3]`；
- 头 1 两段 `partial_lse` 为 `ln 3` 和 `0`，减去最大值 `ln 3` 后指数权重为 `1` 和 `1/3`，归一化后为 `3/4` 和 `1/4`，输出为 `3/4 * [4, 0] + 1/4 * [0, 8] = [3, 2]`。

**省了哪一步（核心优化思路）**

1. **基线版（单 Block 负责单 Head + 共享内存权重缓存）**：每个 Block 负责一个注意力头 `h`（共 `num_heads` 个 Block，`256` 线程），先通过 Warp Shuffle（线程束内寄存器洗牌规约）加共享内存求该头的 `m_h` 与归一化分母，将各段权重写入共享内存 `s_w[256]`，再由每个线程沿 `num_splits` 顺序累加对应 `d` 维度的标量元素并乘以分母倒数写回。
2. **优化版（Warp 0 零同步 LSE 归一化 + 4-Warp Split-S + `float4` 向量化访存 + `exp2f`）**：基准规模 `(128, 64, 128)` 的总访存量仅约 `4.26 MB`，属于典型的短小访存受限（Memory-Bound）算子，同步开销和访存发射效率是主要瓶颈。优化版针对 `head_dim % 4 == 0` 且 16 字节对齐的路径：
   - 由 **Warp 0 单独在寄存器内完成全部 `num_splits <= 256` 的 LSE 最大值、`exp2f` 权重计算与归一化**，把 LSE 阶段的 `__syncthreads()` 从 3 次降为 1 次，直接把归一化权重写入共享内存 `s_w`；
   - 块内 **4 个 Warp（128 线程）沿 `num_splits` 并行切分（Split-S）**，每个 Warp 的 32 个线程连续读取 `float4`（单次合并访存 `512 B`），最后在共享内存 `s_acc[4][32]` 中归约并向量化写回 `output`，整段主路径仅需 2 次 `__syncthreads()`，零寄存器溢出（0 bytes spill）；
   - 当 `head_dim` 不能被 4 整除或指针未 16 字节对齐时，自动回退到通用标量路径。

**实测结果（本地实测，`num_splits = 128, num_heads = 64, head_dim = 128`，L2 清空配对计时，FP64 参考对拍）**

| 版本 | 最大误差 (`max_abs_err`) | 平均耗时 | 有效带宽 | 加速比 |
| --- | --- | --- | --- | --- |
| Baseline（单 Block 标量归约） | `1.733e-07` | `0.0223 ms` (`22.33 us`) | `190.74 GB/s` | `1.00×` |
| Optimized（Warp 0 LSE + 4-Warp Split-S + `float4`） | `8.836e-08` | `0.0223 ms` (`22.28 us`) | `191.21 GB/s` | `1.00×` |

> 注：本地实测 4 MB 连续 `float4` 只读带宽上限为 `20.65 us`（`203.16 GB/s`），优化版已达到该规模访存上限的 `94.1%`。

**平台实测（LeetGPU T4）**：全部测试通过，耗时 **`0.04 ms`**（提交时第 **`90.9`** 百分位）。

完整代码：
- 基线版：[`solutions/transformer/split_kv_attention_reduction_baseline.cu`](../../solutions/transformer/split_kv_attention_reduction_baseline.cu)
- 优化版：[`solutions/transformer/split_kv_attention_reduction_opt.cu`](../../solutions/transformer/split_kv_attention_reduction_opt.cu)
