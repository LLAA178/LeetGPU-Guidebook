### [shared-prefix-cascade-attention](https://leetgpu.com/challenges/shared-prefix-cascade-attention)

**官方 T4 实测**（2026-11-30）：优化版通过全部测试，耗时 **31.91 ms**，提交时位于第 **83.3** 百分位。
*环境: CUDA*

一句话：同一个 batch 里的多条序列共享同一段缓存前缀（`K_prefix`、`V_prefix` 仅按 head 存一份），每条序列各自再接一段独立后缀（`K_suffix`、`V_suffix`）；每个后缀查询 token 同时关注全部前缀 token 以及本序列内位于自己及之前的后缀 token，用缩放点积 softmax 加权求和。

举个小例子（`batch_size=2, num_heads=1, prefix_len=2, suffix_len=2, head_dim=2`）：两条序列共用同一份 `2×2` 的前缀 `K_prefix/V_prefix`。序列 0 的第 0 个后缀查询只看 2 个前缀 token 和自己（共 3 个 key），第 1 个后缀查询看 2 个前缀 token 和本序列的 2 个后缀 token（共 4 个 key）；序列 1 同理，绝不会跨序列看到序列 0 的后缀。当 `prefix_len=0` 时退化为普通因果自注意力。

> baseline

每个 warp（线程束，GPU 上同步执行的 32 个线程）负责一个 `(b, h, q_row)` 查询行，先顺序扫描该 head 共享的 `K_prefix[h, 0..prefix_len-1]` 与 `V_prefix[h, 0..prefix_len-1]`，再顺序扫描本序列的 `K_suffix[b, h, 0..q_row]` 与 `V_suffix[b, h, 0..q_row]`，全程用 Online Softmax（在线 softmax，边扫描边维护当前最大值和指数和）流式更新输出，避免在显存里物化注意力分数矩阵。

```CUDA
// 1. 扫描共享前缀 [0, prefix_len)
for (int k_row = 0; k_row < prefix_len; ++k_row) {
    float dot = 0.0f;
    for (int i = 0; i < 4; ++i) {
        const int col = lane + i * kWarpSize;
        if (col < head_dim) dot = fmaf(q_reg[i], k_ptr[col], dot);
    }
    const float score = warp_reduce_sum(dot);
    const float m_new = fmaxf(m, score);
    const float alpha = __expf(m - m_new);
    const float p = __expf(score - m_new);
    l = l * alpha + p;
    for (int i = 0; i < 4; ++i) {
        const int col = lane + i * kWarpSize;
        if (col < head_dim) o_reg[i] = fmaf(p, v_ptr[col], o_reg[i] * alpha);
    }
    m = m_new;
}
// 2. 继续用同一组 (m, l, o_reg) 因果扫描本序列后缀 [0, q_row]
```

> tensor core

在官方基准规模（`batch_size=16, num_heads=32, prefix_len=4096, suffix_len=256, head_dim=128`）下，97% 的计算量集中在共享前缀注意力，单 head 等价于 `4096×4096×128` 的高算术强度矩阵乘。直接降成单份 FP16 送入 Tensor Core（张量核心）误差约 `1e-3`，会超出本题 `1e-4` 容差，因此采用 **3-MMA FP16 拆分**方案：把 FP32 拆成高位与残差两份 FP16（`x = x_hi + x_lo`），用三条 `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32` 指令累加 `hi·hi + hi·lo + lo·hi` 到 FP32，把误差压到 `3.7e-7` 量级。主要优化包括：

- **按 head 聚类的二维网格 + L2 共享前缀复用**：按 `dim3(batch_size * q_blocks_per_seq, num_heads)` 发射网格，让同批并发运行的 SM 集中处理同一个 `h`，使 `K_prefix[h]` 与 `V_prefix[h]`（单 head 共 `4 MB`）驻留 L2 cache，避免按序列反复冷读显存。
- **单内核融合前缀与因果后缀**：单个 block 连续完成本块查询对 `K_prefix/V_prefix` 的全量扫描与对 `K_suffix/V_suffix` 的因果扫描，直接复用寄存器里的 `(m, l, o_reg)`，省去两阶段方案中间结果写回与重读显存的开销。
- **`Br=128, Bc=32`（8 warp、256 线程）+ 分离 `sK/sV` 缓存**：每个 warp 负责 16 行 `Q`，预乘 `scale * log2(e)` 并拆分后的 `q_hi/q_lo` 全程常驻寄存器，softmax 直接用 `exp2f` 在 4 线程子束内完成，无需共享内存暂存 `P` 矩阵；片上分离存放 `sK_hi/sK_lo` 与转置后的 `sV_hi/sV_lo`（共 `35.0 KB`），128 行 `Q` 共享一次 `float4` 合并加载与 FP16 拆分，每 tile 仅需 2 次 `__syncthreads()`，在 `sm_75` 上编译实现 0 字节寄存器溢出。
- **架构与维度完整回退**：对 `head_dim != 128` 或低于 `sm_75` 的编译目标提供完整的 SIMT Online Softmax 回退路径，确保任意合法形状与低架构 PTX 编译均正确通过。

```CUDA
// 3-MMA 累加 hi*hi + hi*lo + lo*hi -> FP32
mma_m16n8k8_f32(s_reg[n][0], s_reg[n][1], s_reg[n][2], s_reg[n][3], qh0, qh1, kh);
mma_m16n8k8_f32(s_reg[n][0], s_reg[n][1], s_reg[n][2], s_reg[n][3], qh0, qh1, kl);
mma_m16n8k8_f32(s_reg[n][0], s_reg[n][1], s_reg[n][2], s_reg[n][3], ql0, ql1, kh);
```

> 省了哪一步与实测效果

- **消除共享前缀重复冷读与两阶段中间落盘**：按 head 聚合网格提升 L2 命中率，单内核融合前缀与因果后缀省去中间 `(O, m, l)` 显存读写。
- **3-MMA Tensor Core + `Br=128` 高复用分块**：相比 `Br=64` 复用 union 共享内存（每 tile 4 次同步、`52.61 ms`），扩大到 `Br=128` 并将 `sK/sV` 分离后，每 tile 同步减半、K/V 搬运与拆分减半，耗时进一步降到 `38.59 ms`。
- **本地实测（T4 GPU0，L2 flush 配对计时）**：在官方基准规模（`batch_size=16, num_heads=32, prefix_len=4096, suffix_len=256, head_dim=128`）下，平均耗时从 baseline 的 `431.0149 ms` 降到优化版的 `38.5904 ms`（提速 **`11.17x`**），相对 FP64 CPU 参考实现的最大绝对误差为 `3.683e-07`（默认 PTX 回退路径为 `7.339e-08`），0 字节寄存器溢出。

完整代码：
- baseline：[`solutions/transformer/shared_prefix_cascade_attention_baseline.cu`](../../solutions/transformer/shared_prefix_cascade_attention_baseline.cu)
- optimized：[`solutions/transformer/shared_prefix_cascade_attention_opt.cu`](../../solutions/transformer/shared_prefix_cascade_attention_opt.cu)
