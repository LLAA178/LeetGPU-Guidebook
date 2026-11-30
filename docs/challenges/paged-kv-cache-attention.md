### [paged-kv-cache-attention](https://leetgpu.com/challenges/paged-kv-cache-attention)

**官方 T4 实测**（2026-11-30）：优化版通过全部测试，耗时 **2.06 ms**，提交时位于第 **62.5** 百分位。

一句话说明要算什么：在 LLM 解码阶段，每条序列只有 1 个新的查询向量 `Q[s, h]`，而历史键/值以固定大小 `block_size` 的页分散存放在共享显存池 `K_cache` / `V_cache` 中；通过页表 `block_table[s]` 定位每条序列的有效物理页，对 `context_lens[s]` 个历史位置计算缩放点积注意力（Scaled Dot-Product Attention），输出 `output[s, h]`。

先看一个小例子：假设 `batch_size = 1`，`num_heads = 1`，`head_dim = 4`，`block_size = 2`，`context_lens = [2]`，`block_table = [[1]]`。
- 逻辑页 `0` 映射到物理页 `1`，物理页 `0` 存放无关数据必须跳过；
- 从 `K_cache[1]` 取出 2 个键向量 `K_0 = [1, 0, 0, 0]`、`K_1 = [0, 1, 0, 0]`，与 `Q = [1, 1, 0, 0]` 做缩放点积（除以 `sqrt(4) = 2`）得到分数 `[0.5, 0.5]`；
- Softmax 归一化后权重为 `[0.5, 0.5]`，对 `V_cache[1]` 中的 `V_0 = [2, 0, 0, 0]`、`V_1 = [0, 4, 0, 0]` 加权求和，得到输出 `[1.0, 2.0, 0.0, 0.0]`。

**省了哪一步（核心优化思路）**

1. **基线版（单 Warp Online Softmax）**：每个 `(s, h)` 分配 1 个 Warp（32 个线程），将 `Q[s, h]` 预缩放后常驻寄存器，按逻辑位置顺序查 `block_table` 读取 `K`、`V`，用 Warp Shuffle 完成点积规约，并通过 Online Softmax（在线归一化）维护最大值 `m`、分母 `l` 与累加器 `acc`，避免把注意力分数写回显存。
2. **优化版（`float4` 合并访存 + 多 Warp 页内并行 + 双 Token 展开 + Flash-Decoding Split-KV + `exp2f`）**：解码注意力是典型的显存带宽受限算子（基准规模 `B=8, H=32, D=128, ctx=2048` 需读取 `512 MB` 的 `K/V` 缓存）。针对 `head_dim = 128` 且 16 字节对齐的主路径：
   - **128 位合并访存**：1 个 Warp 的 32 个线程各用 `float4`（`__ldg`）一次读满整条 128 维 `K`/`V` 向量（512 字节连续），实现完美合并访存；
   - **多 Warp 页内并行与双 Token 展开**：每个线程块启用 4 个 Warp 并行处理页内不同 token，并在内循环中一次展开 2 个 token，先发出 `K`、`V` 的 128 位加载再做 Warp Shuffle 与 `exp2f`（`Q` 预先乘以 `rsqrtf(d) * log2(e)`），充分隐藏显存延迟；
   - **Flash-Decoding（Split-KV）**：当 `batch_size * num_heads` 偏小或需要消除 SM 尾波不均时，沿逻辑页维度切分为 `num_splits` 个并行块，第一阶段各块在共享内存合并 4 个 Warp 后写出局部 `(m, l, o)` 到复用的静态工作区，第二阶段用单 Warp 规约合并；
   - **通用回退**：其余 `head_dim` 或未对齐场景自动走多 Warp 通用路径，保持零寄存器溢出。

**实测结果（T4 GPU0，`B = 8, H = 32, D = 128, block_size = 16, ctx = 2048`，L2 刷新配对计时，FP64 参考对拍）**

| 版本 | 最大误差 (`max_diff`) | 平均耗时 | 有效带宽 | 加速比 |
| --- | --- | --- | --- | --- |
| Baseline（单 Warp Online Softmax） | `1.080e-07` | `1.9464 ms` | `275.8 GB/s` | `1.00×` |
| Optimized（`float4` + 双 Token 展开 + Split-KV + `exp2f`） | `2.980e-08` | `1.7362 ms` | `309.2 GB/s` | `1.12×` |

完整代码：
- 基线版：[`solutions/transformer/paged_kv_cache_attention_baseline.cu`](../../solutions/transformer/paged_kv_cache_attention_baseline.cu)
- 优化版：[`solutions/transformer/paged_kv_cache_attention_opt.cu`](../../solutions/transformer/paged_kv_cache_attention_opt.cu)
