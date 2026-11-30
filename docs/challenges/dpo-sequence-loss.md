### [dpo-sequence-loss](https://leetgpu.com/challenges/dpo-sequence-loss)

**官方 T4 实测**（2026-11-30）：优化版通过全部测试，耗时 **0.04 ms**，提交时位于第 **85.0** 百分位。
*环境: CUDA*

给定长度为 `B` 的四组序列对数概率（当前策略对偏好回复与拒绝回复的 `chosen_logps`、`rejected_logps`，以及参考策略对应的 `chosen_ref_logps`、`rejected_ref_logps`）和温度系数 `beta`，对每个样本计算偏好边际 `z_i = beta * ((chosen_logps[i] - rejected_logps[i]) - (chosen_ref_logps[i] - rejected_ref_logps[i]))`，再将全批平均损失 `mean(softplus(-z_i))` 写入 `output[0]`。

拿官方样例 `B = 4, beta = 0.1`、`chosen_logps = [0, 1, -1, 2]`、其余三组输入全为 `0` 演示：
- 四个样本的偏好边际依次为 `z = [0.0, 0.1, -0.1, 0.2]`；
- 逐项计算 `-log(sigmoid(z)) = softplus(-z) = log(1 + exp(-z))`，分别得到 `[0.69315, 0.64440, 0.74440, 0.59814]`；
- 四项求平均 `(0.69315 + 0.64440 + 0.74440 + 0.59814) / 4 = 0.67002`，写入 `output[0]`。

> baseline：两段式全局归约

基础版按常规归约拆成两次核函数启动：第一个核函数让每个线程块算出局部双精度和并写入临时数组 `partial_sums`，第二个单块核函数再把所有局部和汇总除以 `B`：

```cuda
const float chosen_margin = chosen_logps[i] - rejected_logps[i];
const float ref_margin = chosen_ref_logps[i] - rejected_ref_logps[i];
const float x = -beta * (chosen_margin - ref_margin);
const float loss = fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
local_sum += static_cast<double>(loss);
```

官方评测规模 `B = 65,536` 时，四个输入数组加起来只有 `1.0 MiB`。在十微秒量级的极短核函数里，二次启动延迟、跨上百个线程块的原子争用，以及默认架构下标准 `log1pf` 与 `expf` 展开的数十条软件多项式指令都会主导总耗时。

> optimized：单核 4 路 `float4` 批量预取 + 硬件特殊函数分段对数 + 低争用末块收尾

针对十微秒级小规模归约，从算术指令数、访存并发度与跨块归约三方面同时压榨开销：

- **防抵消括号顺序与硬件 SFU 分段 `softplus`**：先算 `(c - r)` 与 `(c_ref - r_ref)` 再相减，精确抵消序列级大底数与正负样本长度差；随后对 $u = e^{-\min(|x|, 80)}$ 直接调用硬件特殊函数 `__expf`，在 $u \ge 10^{-3}$ 区间用硬件 `__logf(1 + u)`、在极小区间 $u < 10^{-3}$ 用二阶泰勒展开 $u - \frac{1}{2}u^2$ 消除消减舍入误差——将原本约 50 条软件多项式指令压缩为 5 条硬件流水线指令，全定义域最大误差不足 `1e-4` 容差的 `0.2%`。
- **4 路 `float4` 集中预取与低块数单波次归约**：每个 256 线程块单分片一次把 4 路输入的 16 条 128 位 `float4` 只读加载全部提前发出以重叠显存延迟；在 `B = 65,536` 下全程仅启动 `16` 个线程块，将跨块原子收尾竞争降低 8 倍。
- **单次启动末块收尾**：块内用双 32 位整型洗牌规约双精度和，通过全局栅栏与 `atomicAdd` 由最后一个完成的线程块汇总 16 个局部和并覆写 `output[0]`，全程零动态显存分配。

```cuda
// 防抵消边际配硬件 __expf + 分段对数，5 条指令覆盖 [-1000, 1000] 全范围
const float x = -beta * ((c - r) - (c_ref - r_ref));
const float u = __expf(-fminf(fabsf(x), 80.0f));
const float l1p = (u < 1e-3f) ? fmaf(-0.5f * u, u, u) : __logf(1.0f + u);
const float loss = fmaxf(x, 0.0f) + l1p;
```

在官方性能测试规模 `B = 65,536` 下，本地 Tesla T4 刷空二级缓存实测中位耗时从基线 `0.025 ms` 降至 **`0.012 ms`**（`0.0245 ms -> 0.0119 ms`，提速 **`2.06x`**）。

完整代码：[`dpo-sequence-loss-baseline.cu`](../../solutions/reduction/dpo-sequence-loss-baseline.cu) · [`dpo-sequence-loss-opt.cu`](../../solutions/reduction/dpo-sequence-loss-opt.cu)
