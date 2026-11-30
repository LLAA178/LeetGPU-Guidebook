### [min-p-sampling](https://leetgpu.com/challenges/min-p-sampling)

**官方 T4 实测**（2026-11-30）：优化版通过全部测试，耗时 **0.52 ms**，提交时位于第 **80.0** 百分位。
*环境: CUDA*

对形状为 `[B, V]` 的未归一化词表分数矩阵 `logits` 和比例阈值 `min_p`，按行保留概率至少达到“该行最大词元概率 × `min_p`”的词元，将其余低概率词元清零后重新归一化写入 `probs`。

先注意一个化简：设某行最大分数为 `max_logit`，整行 Softmax 分母对所有词元完全相同，两边同乘分母后，筛选条件 `p_j >= min_p * p_max` 直接等价于 `exp(logits[j] - max_logit) >= min_p`，省去了先算一遍完整 Softmax 分母的步骤。用官方例子首行 `logits = [1.0, 2.0, 3.0, 4.0]`、`min_p = 0.1` 走一遍：
1. **求行最大值与相对指数**：行最大值为 `4.0`，减去最大值再取指数得到 `exp_shifted = [exp(-3), exp(-2), exp(-1), exp(0)] ≈ [0.0498, 0.1353, 0.3679, 1.0000]`。
2. **按 `min_p` 截断并求幸存总和**：与 `min_p = 0.1` 比较，首项 `0.0498 < 0.1` 被置为 `0`，后三项保留，幸存项总和 `denom ≈ 0.1353 + 0.3679 + 1.0000 = 1.5032`。
3. **重归一化写出**：每个幸存项除以 `denom`，得到最终输出 `[0.0, 0.0900, 0.2447, 0.6652]`。

> baseline

每行计算彼此独立，基线版让 1 个线程块（block，256 个线程）负责 1 行，分三趟扫描 `logits`：第一趟用线程束洗牌指令 `__shfl_down_sync` 与片上共享内存（shared memory）归约出 `row_max`；第二趟重读本行累加满足 `expf(z - row_max) >= min_p` 的幸存项之和；第三趟再次重读本行写出归一化后的 `probs`：

```cuda
// 第一趟块内归约拿到 row_max，第二趟累加幸存指数和拿到 inv_denom = 1.0f / denom
for (int j = tid; j < V; j += kThreads) {
    const float e = expf(row_logits[j] - row_max);
    row_probs[j] = (e >= min_p) ? (e * inv_denom) : 0.0f;
}
```

> optimized：单核一读一写（1R + 1W）首尾采样动态下界快筛 + 末块退役稀疏回填

看官方计时规模 `B = 64, V = 128,000, min_p = 0.05`：`logits` 与 `probs` 各占 `31.25 MiB`（约 `32.77 MB`）。基线版存在两处瓶颈：一是只启动 `64` 个线程块，难以铺满并发波次；二是三趟扫描共读取 3 次输入再写出 1 次输出，总显存流量达 `131.07 MB`（即便改成传统的“第一趟求行最大值 + 第二趟过滤”双核流水线，也仍需读取两次 `logits` 共 `98.30 MB`）。

观察单调性不变量：任意分片局部采样最大值 `running_max` 恒满足 `running_max <= true_row_max`，因此保守下界 `running_max + log(min_p)` 恒小于等于真实截断阈值 `true_row_max + log(min_p)`——任何低于保守下界的词元**必然**不可能幸存（零假阴性）。顺着这条性质可将宽词表对齐主路径进一步压至**单次核函数启动、仅读一次 `logits` 并写一次 `probs`（总显存流量降至理论下限 `65.54 MB`）**：
- **首尾双端块采样与 4 路展开单趟流式清零**：每行按词表维度均匀切分为多个线程块并行处理。每个线程块先读取分片首尾共 4 个 `256` 宽 `float4` 块（采样 `4,096` 个词元，兼顾随机分布与单调升降序极端输入），块内归约得到紧致的初始 `running_max`；随后以 4 路展开 `__ldg` 一次连续读取中间区间的 `logits` 并通过带缓存流式提示（cache-streaming hint）的 16 字节向量存储 `st.global.cs.v4.f32` 将零向量写入 `probs`，遇到更大元素时同步抬高动态下界 `floor_val`，仅把极少数跨过 `floor_val` 的候选 `(col, logit)` 记入二级缓存内的静态稀疏表（每行容量 `4,096` 项）。
- **末块退役精确复筛与原位回填（零二次启动）**：每个分片块完成扫描后先执行 `__threadfence()` 再原子递增本行退役计数；当本行最后一个分片块退役时，立即汇总全行精确最大值 `true_row_max`，从二级缓存中读回千余个粗筛候选词元做精确 `expf(z - true_row_max) >= min_p` 复筛、求双精度分母并将最终约 50 余个幸存概率原位写回 `probs[row, col]`（若遇到全零均匀行等极端情形使候选数超出 `4,096`，同一退役块自动回退至整行精确重算，并对非对齐或 `min_p = 0` 输入保留双核精确路径）：

```cuda
// 单核 1R+1W 主循环：4 路 float4 预取 + 流式提示清零 + 动态下界粗筛，末块退役当场精确归一化回填
const float m0123 = fmaxf(fmaxf(vec4_max(u0), vec4_max(u1)), fmaxf(vec4_max(u2), vec4_max(u3)));
if (m0123 > local_max) {
    local_max = m0123;
    floor_val = fmaxf(floor_val, local_max + logit_floor_offset);
}
if (m0123 >= floor_val) {
    filter_v4(c0, u0); filter_v4(c1, u1); filter_v4(c2, u2); filter_v4(c3, u3);
}
```

对于中小词表，入口同样保持 `1R + 1W`：`V <= 4,096`（16 字节对齐）直接走单核寄存器常驻 `float4` 路径，`V <= 8,192` 走单核片上共享内存路径。全套实现统一采用单参数 `__launch_bounds__` 保障即时编译兼容性，零动态显存分配。

在官方性能测试规模 `B = 64, V = 128,000, min_p = 0.05` 下（每次计时前刷空二级缓存，取 15 轮中位数）：三趟基线耗时 `0.4529 ms`，上一版双趟读取耗时 `0.3707 ms`，单核 `1R + 1W` 动态下界快筛优化版进一步降至 **`0.2843 ms`**（较双趟版提速 **`1.30x`**，较基线提速 **`1.59x`**）。

完整代码：[`min-p-sampling-baseline.cu`](../../solutions/reduction/min-p-sampling-baseline.cu) · [`min-p-sampling-opt.cu`](../../solutions/reduction/min-p-sampling-opt.cu)
