### [int8-kv-cache-attention](https://leetgpu.com/challenges/int8-kv-cache-attention)
*环境: CUDA*

一句话：解码阶段单 token 多头注意力，把 `int8` 存储的 `K_int8`/`V_int8` 缓存与逐 token 缩放因子 `k_scale`/`v_scale` 在片上即时反量化，融合完成缩放点积、按序列维 softmax 与加权求和，省去把完整 FP32 KV 缓存写回显存的带宽开销。

举个小例子（`num_heads=1, seq_len=3, head_dim=4`）：`Q=[1,1,1,1]`，`K_int8` 三行分别是 `[10,0,0,0]`、`[0,10,0,0]`、`[0,0,10,0]` 且 `k_scale=[0.1,0.1,0.1]`，反量化后三行 `K` 与 `Q` 的缩放点积均为 `0.5`，softmax 权重都是 `1/3`；再对反量化后的 `V` 取平均，输出 `[5.0, 6.0, 7.0, 8.0]`。

> baseline

每个注意力头分配 1 个 warp（线程束，32 个线程），先将 `Q` 预乘 `1 / sqrt(head_dim)` 缓存在寄存器中，再顺序遍历 `seq_len` 个 token，逐元素读取 `K_int8`/`V_int8` 并乘以 `k_scale`/`v_scale`，通过 warp shuffle 归约点积并用 Online Softmax（在线 softmax）流式维护 `(m, l, o)`。

```CUDA
for (int s = 0; s < seq_len; ++s) {
    float dot = 0.0f;
    for (int i = 0; i < kMaxElemsPerThread; ++i) {
        const int d = lane + i * kWarpSize;
        if (d < head_dim) {
            dot = fmaf(q_reg[i], static_cast<float>(k_row[d]), dot);
        }
    }
    const float score = warp_reduce_sum(dot) * ks;
    const float m_new = fmaxf(m, score);
    const float alpha = expf(m - m_new);
    const float p = expf(score - m_new);
    l = l * alpha + p;
    m = m_new;
    const float pv = p * vs;
    for (int i = 0; i < kMaxElemsPerThread; ++i) {
        const int d = lane + i * kWarpSize;
        if (d < head_dim) {
            o_reg[i] = fmaf(pv, static_cast<float>(v_row[d]), o_reg[i] * alpha);
        }
    }
}
```

> optimized

本题官方基准规模为 `num_heads=32, seq_len=8192, head_dim=128`，总访存量仅 `66 MiB`（`K_int8`/`V_int8` 各 `32 MiB`、`k_scale`/`v_scale` 各 `1 MiB`），属于典型的显存带宽受限型解码算子。baseline 只发射 32 个单 warp 的 block，既打不满 SM（流多处理器），又存在大量单字节零散读。优化版采用两阶段 **Split-KV + 128 位向量化即时反量化** 方案：

- **Split-KV 切分序列维**：按 `(num_heads, num_splits)` 发射二维网格（基准规模下 `num_splits=8`，共 `256` 个 block），打满 T4 全部 40 个 SM 及 A100 全部 108 个 SM；各分片独立维护局部 `(m, l, o)`，再由轻量 `combine` kernel 合并。当 `seq_len <= 256` 时自动退化为 `num_splits=1`，直接写回 `output`，跳过第二阶段。
- **子束 `int4` 合并访存 + 即时反量化**：针对 `head_dim ∈ {64, 128, 256}` 模板特化，每线程用 `__ldg` 一次加载 `int4`（16 字节 = 16 个 `int8`）。在 `head_dim=128` 下，8 个线程组成一个子束恰好合并读取整行 128 字节（1 条完整 cache line），1 个 128 线程的 block 同时并行处理 16 个 token；点积内部拆成 4 条独立 FMA 链隐藏指令延迟，子束归约使用精确的 `group_mask` 避免尾部分支死锁。
- **预缩放 `Q` + `exp2f`**：将 `Q` 预先乘以 `rsqrt(head_dim) * log2(e)` 常驻寄存器，循环内直接用单指令 `exp2f` 完成 Online Softmax；所有核心 kernel 编译均为 0 字节寄存器溢出。其余 `head_dim` 自动回退到通用 4-warp 分片路径。

```CUDA
for (int s = s_start + group_id; s < s_end; s += NUM_GROUPS) {
    const size_t row_off = kv_head_offset + static_cast<size_t>(s) * HEAD_DIM + sub_lane * 16;
    const int4 k_pack = __ldg(reinterpret_cast<const int4*>(K_int8 + row_off));
    const int4 v_pack = __ldg(reinterpret_cast<const int4*>(V_int8 + row_off));
    const float ks = __ldg(k_scale + scale_head_offset + s);
    const float vs = __ldg(v_scale + scale_head_offset + s);

    float dot = dot_q16_i8x16(q_reg, k_pack);
    for (int offset = GROUP_SIZE / 2; offset > 0; offset >>= 1) {
        dot += __shfl_xor_sync(group_mask, dot, offset);
    }

    const float score = dot * ks;
    const float m_new = fmaxf(m_val, score);
    const float alpha = exp2f(m_val - m_new);
    const float p = exp2f(score - m_new);
    l_val = l_val * alpha + p;
    m_val = m_new;
    acc_o16_i8x16(o_reg, alpha, p * vs, v_pack);
}
```

> 省了哪一步与实测效果
- **打满 SM 并行度与合并访存**：Split-KV 把活跃 block 数从 `32` 扩到 `256`，子束 `int4` 访存将 128 字节 KV 行对齐到单次 cache line 事务，彻底消除单字节带宽浪费。
- **本地实测（L2 清空配对计时）**：在官方基准规模（`num_heads=32, seq_len=8192, head_dim=128`）下，平均耗时从 baseline 的 `4.7431 ms`（`14.6 GB/s`）降到优化版的 `0.2422 ms`（`285.8 GB/s`），提速 **`19.58x`**；相对 FP64 CPU 参考实现的最大绝对误差为 `3.621e-07`（全测试集最差 `4.322e-07`）。
- **平台实测（LeetGPU T4）**：全部测试通过，耗时 **`0.40 ms`**（提交时第 **`95.7`** 百分位）。

完整代码：
- baseline：[`solutions/transformer/int8_kv_cache_attention_baseline.cu`](../../solutions/transformer/int8_kv_cache_attention_baseline.cu)
- optimized：[`solutions/transformer/int8_kv_cache_attention_opt.cu`](../../solutions/transformer/int8_kv_cache_attention_opt.cu)
