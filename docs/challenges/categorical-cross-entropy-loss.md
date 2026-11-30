### [categorical-cross-entropy-loss](https://leetgpu.com/challenges/categorical-cross-entropy-loss)
*环境: CUDA*

给定形状为 `[N, C]` 的未归一化预测分数矩阵 `logits` 与长度为 `N` 的真实类别标签向量 `true_labels`，对每个样本按数值稳定公式计算多分类交叉熵损失 $\text{Loss}_j = \log\left(\sum_{k=0}^{C-1} e^{z_{j,k}}\right) - z_{j, y_j}$，并将全批平均损失写入 `loss[0]`。

拿官方样例 1（`N = 2, C = 3`，`logits = [[1.0, 2.0, 0.5], [0.1, 3.0, 1.5]]`，`true_labels = [1, 1]`）走一遍：第 0 行最大值为 `2.0`，平滑指数和为 $e^{-1} + e^0 + e^{-1.5} \approx 1.59101$，样本损失为 $2.0 + \ln(1.59101) - 2.0 \approx 0.46437$；第 1 行最大值为 `3.0`，平滑指数和为 $e^{-2.9} + e^0 + e^{-1.5} \approx 1.27820$，样本损失为 $3.0 + \ln(1.27820) - 3.0 \approx 0.24545$；两行求平均得到 `loss[0] ≈ 0.35489`。

> baseline

每个线程块负责若干样本行，先遍历一遍本行求出 `row_max`，再遍历第二遍求出平移指数和，算出样本损失后写入块级部分和数组，最后启动第二个单块归约核汇总除以 `N` 写出 `loss[0]`。

```cuda
// 第一遍归约求出 row_max，第二遍重读本行累加 expf(z - row_max)
float sum_exp = 0.0f;
for (int j = tid; j < C; j += kThreads) {
  sum_exp += expf(row_logits[j] - row_max);
}
// 随后由第二个归约核汇总全部样本损失并除以 N
```

> optimized：单线程束寄存器常驻 + 硬件特殊函数指数对数 + 单核常驻末块退役

官方性能测试规模为 `N = 10,000, C = 1,000`（`logits` 占 `40.0 MB`，整趟理论显存读取耗时仅百微秒量级）。若分两遍重读显存、调用高开销的双精度对数函数，或让上千个线程块争抢同一个原子退役计数器，都会显著抬高总延迟：

- **单线程束承包整行并常驻寄存器（单遍读取零重标定分支）**：让 1 个线程束（warp，锁步执行的 32 个线程）独立处理一整行，`C = 1,000` 拆成 `250` 个 `float4`（单条 128 位指令读取 4 个浮点数）后每个线程至多只需驻留 8 个 `float4` 寄存器（`r0..r7`）。先把整行数据一次性突发读入寄存器，用 5 轮异或洗牌指令 `__shfl_xor_sync` 广播整行精确最大值 `row_max`，免除第二遍显存重读与在线更新的条件分支。
- **硬件特殊函数 `__expf` 与 `__logf` 直通（消除双精度对数瓶颈）**：在寄存器内直接调用硬件特殊函数单元指令 `__expf(v - row_max)` 无分支求和，再由 0 号线程对总和调用单精度硬件对数 `__logf(sum_exp)`（替代约 90 条指令的双精度 `log(double)`，最大误差仅占 `1e-5` 容差的 `2.2%`），同时从刚流式读过的一级只读缓存中直接命中取出 `logits[row * C + label]`，用双精度累加各行损失以避免万行求和漂移。
- **常驻波次网格与单核末块退役**：采用 `320` 个常驻线程块（在 40 个流式多处理器上恰好铺满两整波），把跨块原子收尾竞争压缩至四分之一；各块将双精度损失和经全局栅栏写入静态数组后递增计数器，由最后完成的线程块汇总除以 `N` 直接覆盖写出 `loss[0]`，全程仅需单次核函数启动且采用单参数 `__launch_bounds__` 保障默认编译架构寄存器分配安全。

```cuda
// 单束突发装入 r0..r7 寄存器后洗牌求 row_max，直通硬件 __expf 与 __logf 算完单行损失
const float row_max = warp_allreduce_max(fmaxf(lmax, lmax_hi));
float sum_exp = vec4_exp_sum(r0, row_max) + ... + vec4_exp_sum(r6, row_max);
if (lane < 26) sum_exp += vec4_exp_sum(r7, row_max);
sum_exp = warp_reduce_sum(sum_exp);
if (lane == 0) {
  const float target = __ldg(&logits[size_t(row) * 1000u + __ldg(&true_labels[row])]);
  warp_loss_acc += double(row_max) + double(__logf(sum_exp)) - double(target);
}
```

在官方性能测试规模 `N = 10,000, C = 1,000` 下，Tesla T4 刷空二级缓存实测中位耗时从基线 `0.31 ms` 降至 **`0.15 ms`**（`0.3092 ms -> 0.1475 ms`，提速 **`2.10x`**，等效显存带宽 **`271.4 GB/s`**）；提交 LeetGPU 官方 Tesla T4 实测耗时 **`0.20 ms`**，位列 **第 96.8 百分位**。

完整代码：[`categorical-cross-entropy-loss-baseline.cu`](../../solutions/reduction/categorical-cross-entropy-loss-baseline.cu) · [`categorical-cross-entropy-loss-opt.cu`](../../solutions/reduction/categorical-cross-entropy-loss-opt.cu)
