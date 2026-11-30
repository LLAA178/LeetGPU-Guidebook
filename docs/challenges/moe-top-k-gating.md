### [moe-top-k-gating](https://leetgpu.com/challenges/moe-top-k-gating)

**官方 T4 实测**（2026-11-30）：优化版通过全部测试，耗时 **0.05 ms**，提交时位于第 **72.2** 百分位。
*环境: CUDA*

给定形状为 `[M, E]` 的混合专家门控打分矩阵 `logits`（`M` 个词元、`E` 个专家），对每一行独立选出打分最高的 `k` 个专家下标（按分数降序排列，分数相同时小下标优先），并仅在这 `k` 个选中分数上计算 `softmax` 归一化权重，分别写入 `[M, k]` 的 `topk_weights` 与 `topk_indices`。

用官方示例第 0 行 `[1.0, 2.0, 3.0, 4.0]`（`k = 2`）走一遍：先挑出最大的两个分数 `(4.0, 下标 3)` 和 `(3.0, 下标 2)`，记录 `topk_indices = [3, 2]`；接着减去最大值 `4.0` 做防溢出指数运算 `e^(4.0 - 4.0) = 1.0`、`e^(3.0 - 4.0) = e^(-1) ≈ 0.36788`，归一化后得到 `topk_weights = [1 / 1.36788, 0.36788 / 1.36788] ≈ [0.7311, 0.2689]`。

> baseline

基线版让每个线程独立负责一行词元，外层循环 `k` 轮串行扫描整行 `E` 个打分（跳过前几轮已选下标），再对选出的 `k` 个分数求一次行内 `softmax`：

```cuda
for (int sel = 0; sel < k; ++sel) {
    float best_val = -INFINITY;
    int best_idx = E;
    for (int e = 0; e < E; ++e) {
        bool picked = false;
        for (int prev = 0; prev < sel; ++prev) {
            if (row_indices[prev] == e) { picked = true; break; }
        }
        if (!picked && (best_idx == E || is_better(row_logits[e], e, best_val, best_idx))) {
            best_val = row_logits[e];
            best_idx = e;
        }
    }
    row_weights[sel] = best_val;
    row_indices[sel] = best_idx;
}
```

> optimized：四分之一线程束连续 32B 全程无整数消歧锦标赛 + 自底向上洗牌与硬件超越函数加速

在官方性能评测规模 `M = 1,024, E = 64, k = 2` 下，输入总大小仅有 `256 KiB`，输出仅 `16 KiB`（全部驻留二级缓存）。此类几微秒级小算子同时受限于线程块调度开销、单线程在途访存并发度（MLP）、跨通道归并中的整数平局分支以及软件超越函数延迟。

优化版将每行词元压缩进**四分之一线程束（8 个线程，单线程束并发处理 4 行）**，配合 `128` 线程块（每块处理 16 行，共 `64` 个线程块）均衡铺满全部流式多处理器（SM），全程零共享内存、零块内栅栏：
- **每线程连续 32B 双 `float4` 读取与全程零整数平局判断**：让组内通道 `sub`（`0..7`）连续加载相邻两条 `float4`（即专家区间 `[8*sub .. 8*sub + 7]`），不仅将整行 256 字节合成为干净的连续缓存扇区读取，更让通道间的下标区间满足严格单调不交性质——当自底向上按 `offset = 1 -> 2 -> 4`（配合宽度参数 `8`）执行 `__shfl_down_sync` 归并时，每一轮活跃接收通道持有的全部专家下标恒严格小于发送通道的所有专家下标！因此从线程局部 8 选 2 到全部 3 步跨通道洗牌归并，全程只需纯单精度浮点 `>=` 比较即可严格保证同分小下标优先，彻底砍掉所有整数下标平局比较指令。
- **硬件超越函数单元（SFU）双元素归一化**：3 步洗牌结束后，组首线程利用硬件特殊函数指令 `__expf(v2 - v1)` 与 `__fdividef(1.0f, 1.0f + e1)` 在数个周期内算出双元素 `softmax`（误差 `< 2.5e-7`，远低于 `1e-5` 容差），同一线程束内的 4 个组首线程分别以 `float2` 与 `int2` 写回二级缓存：

```cuda
// 连续区间 [8*sub..8*sub+7] 自底向上 offset = 1, 2, 4 洗牌归并：全程零整数平局比较！
#pragma unroll
for (int offset = 1; offset <= 4; offset <<= 1) {
    const float ov1 = __shfl_down_sync(0xffffffffu, v1, offset, 8);
    const int   oi1 = __shfl_down_sync(0xffffffffu, i1, offset, 8);
    const float ov2 = __shfl_down_sync(0xffffffffu, v2, offset, 8);
    const int   oi2 = __shfl_down_sync(0xffffffffu, i2, offset, 8);
    merge_top2_ordered(v1, i1, v2, i2, ov1, oi1, ov2, oi2, nv1, ni1, nv2, ni2);
    v1 = nv1; i1 = ni1; v2 = nv2; i2 = ni2;
}
if (valid && sub == 0) {
    const float e1 = __expf(v2 - v1);
    const float w0 = __fdividef(1.0f, 1.0f + e1);
    reinterpret_cast<float2*>(topk_weights)[row] = make_float2(w0, e1 * w0);
    reinterpret_cast<int2*>(topk_indices)[row]   = make_int2(i1, i2);
}
```

- **全尺寸分级覆盖**：对于其余 `E <= 256, k <= 32` 形状自动切入单线程束全寄存器多轮归约核函数，更大专家数则落入共享内存位图归约路径，完整覆盖 `1 <= k <= E` 全范围。

在官方性能评测规模 `M = 1,024, E = 64, k = 2` 下（每次计时前刷空 L2 缓存，取 20 轮中位数）：Tesla T4 串行基线耗时 `0.0308 ms`，四分之一线程束连续区间有序锦标赛优化版降至 **`0.0054 ms`**（提速 **`5.7x`**）。

完整代码：[逐行多轮扫描基线](../../solutions/reduction/moe-topk-gating-baseline.cu) · [四分之一线程束有序锦标赛优化](../../solutions/reduction/moe-topk-gating-opt.cu)
