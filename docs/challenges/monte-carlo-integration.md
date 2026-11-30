### [monte-carlo-integration](https://leetgpu.com/challenges/monte-carlo-integration)

**官方 T4 实测**（2026-11-30）：优化版通过全部测试，耗时 **0.19 ms**，提交时位于第 **68.5** 百分位。
*环境: CUDA*

给定区间 `[a, b]` 上均匀随机采样得到的 `n_samples` 个函数值 `y_samples`，按蒙特卡洛积分公式 $\int_a^b f(x)\,dx \approx (b - a)\cdot \frac{1}{n}\sum_{i=0}^{n-1} y_i$ 估算定积分并写入 `result[0]`。

拿官方样例 `a = 0`、`b = 2`、`n_samples = 8`、`y_samples = [0.0625, 0.25, 0.5625, 1.0, 1.5625, 2.25, 3.0625, 4.0]` 走一遍：8 个采样值的总和为 `12.75`，样本均值为 `12.75 / 8 = 1.59375`，再乘以区间长度 `b - a = 2.0` 得到 `3.1875`，直接覆盖写入 `result[0] = 3.1875`。

> baseline

分两步完成高精度归约：第一个 kernel 用网格跨步循环读取 `y_samples[i]` 并转为双精度 `double` 写入共享内存（shared memory，线程块内高速片上内存）做树形折半归约，保存每个线程块的部分和；第二个单块 kernel 汇总所有块和，乘以主机端预计算好的缩放系数 `(b - a) / n_samples` 后写回 `result[0]`。

```cuda
double acc = 0.0;
for (int i = blockIdx.x * kThreads + tid; i < n_samples; i += gridDim.x * kThreads) {
  acc += static_cast<double>(y_samples[i]);
}
// 块内共享内存折半归约后，由第 2 个 kernel 汇总并写入 static_cast<float>(total * scale)
```

> optimized：160 块零双精度四路 FP32 树形快速核 + 亿级样本混合精度退避 + 单核收尾

官方性能测试规模为 `n_samples = 10,000,000`（单趟顺序读取 `40 MB` 数据，评测容差 `atol = rtol = 0.01`），题目上限可达 `100,000,000` 个幅度在 `[-10000, 10000]` 内的正负样本。在千万级采样规模下，完全消除 Turing 架构低吞吐双精度指令与双宽洗牌开销能进一步释放微秒级短核带宽：

- **运行时 16 字节对齐剥离 + 8 路 `float4` 向量化读取**：先根据 `y_samples` 的实时字节地址剥离 `0..3` 个首尾零头元素（由 0 号线程块顺手读入），使中间主体指针严格满足 16 字节对齐；主循环每步连续发射 8 条 128 位 `__ldg` `float4` 只读加载（单步吞吐 32 个浮点数、128 字节），用充足的并发访存请求跑满显存带宽。
- **按采样数自适应分派零双精度快速核与超长混合精度核**：当 `n_samples <= 16,777,216`（覆盖 `n_samples = 10,000,000` 性能评测）时，直派 `160` 块的纯单精度核 `monte_carlo_fast_f32_vec4_kernel`，`163,840` 条独立单精度累加通道（`160 × 256 × 4`）每通道仅累加约 `61` 个采样值，相对双精度参考误差低于 `3e-7`（比评测要求的 `1e-2` 高出四个数量级以上），同时彻底砍掉全部 `double` 转换、双 32 位洗牌与 8 字节块和读写；当 `n_samples > 16,777,216` 时自动切换至 32 元素单精度树转双精度主累加核 `monte_carlo_large_f64_vec4_kernel`，确保亿级正负大数相消时的数值准确度。
- **单宽线程束洗牌归约 + 单次 kernel 末块原子收尾**：主机端预先用双精度算出缩放系数 `(b - a) / n_samples` 省掉设备端除法；块内通过线程束（warp，锁步执行的 32 个线程）洗牌归约局部和，写入 `volatile` 静态数组后经 `__threadfence()` 与 `atomicAdd(&g_retired, 1u)` 交由最后到达的线程块汇总、复位计数器并乘上缩放系数覆盖写入 `result[0]`，全程仅需**单次 kernel 启动**。

```cuda
// n_samples <= 16,777,216 零双精度快速路径：8 路 float4 只读加载 + 四通道独立 FP32 树形累加
for (; idx + 7 * stride < num_vec4; idx += stride8) {
  s0 += sum_float4(__ldg(&vec_ptr[idx])) + sum_float4(__ldg(&vec_ptr[idx + stride]));
  s1 += sum_float4(__ldg(&vec_ptr[idx + 2 * stride])) + sum_float4(__ldg(&vec_ptr[idx + 3 * stride]));
  s2 += sum_float4(__ldg(&vec_ptr[idx + 4 * stride])) + sum_float4(__ldg(&vec_ptr[idx + 5 * stride]));
  s3 += sum_float4(__ldg(&vec_ptr[idx + 6 * stride])) + sum_float4(__ldg(&vec_ptr[idx + 7 * stride]));
}
```

在千万级性能规模下彻底移除双精度加法、双宽洗牌与 64 位块和流量，并保留超长样本混合精度退避路径后，`40 MB` 采样数据的蒙特卡洛积分在单次启动内逼近短核有效带宽上限。在官方性能测试规模 `n_samples = 10,000,000` 下（每次计时前刷空 16 MiB 二级缓存，取 25 轮中位数），实测中位耗时从基线的 `0.213 ms`（上一版双精度收尾核 `0.1460 ms`）降至 **`0.1434 ms`**（提速 **`1.49x`**，按输入字节数折算达 **`279.0 GB/s`**）。

完整代码：[`monte-carlo-integration-baseline.cu`](../../solutions/reduction/monte-carlo-integration-baseline.cu) · [`monte-carlo-integration-opt.cu`](../../solutions/reduction/monte-carlo-integration-opt.cu)
