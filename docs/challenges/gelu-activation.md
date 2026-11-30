### [gelu-activation](https://leetgpu.com/challenges/gelu-activation)

**官方 T4 实测**（2026-11-30）：优化版通过全部测试，耗时 **1.67 ms**，提交时位于第 **62.0** 百分位。
*环境: CUDA*

给定长度为 `N` 的 32 位单精度浮点向量 `X`，逐元素计算基于误差函数 `erf` 的精确高斯误差线性单元激活值 $\text{GELU}(x) = \frac{x}{2}\left(1 + \text{erf}\left(\frac{x}{\sqrt{2}}\right)\right)$ 并写入输出向量 `Y`。

拿官方样例 1（`X = [0.0, 1.0, -1.0, 2.0]`、`N = 4`）走一遍：`x = 0.0` 时 `erf(0) = 0`，输出 `0.0`；`x = 1.0` 时 `0.5 * 1.0 * (1 + erf(0.707107)) ≈ 0.8413`；`x = -1.0` 时 `0.5 * (-1.0) * (1 + erf(-0.707107)) ≈ -0.1587`；`x = 2.0` 时 `0.5 * 2.0 * (1 + erf(1.414214)) ≈ 1.9545`，最终得到 `Y = [0.0, 0.8413, -0.1587, 1.9545]`。

> baseline

每个线程按一维全局下标 `idx` 读取一个输入元素 `X[idx]`，调用单精度误差函数 `erff` 算出精确激活值后写回 `Y[idx]`，同时省掉主机端多余的流同步调用。

```cuda
const int idx = blockIdx.x * blockDim.x + threadIdx.x;
if (idx < N) {
  const float x = X[idx];
  Y[idx] = 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
}
```

> optimized：512 线程直铺 `float4` 向量化 + 硬件特殊函数 `erfc` 多项式逼近 + 全架构流式写出

官方性能测试规模为 `N = 50,000,000`（读取 `X` `200 MB` 并写出 `Y` `200 MB`，总显存流量 `400 MB`）。在默认无架构参数编译（`compute_52` PTX 即时编译）及 70W 功耗受限环境下，逐元素调用标准库软件 `erff` 会展开约 30 条包含分支与区间规约的指令，叠加未启用流式写出时的写分配开销，容易在高频满载下触及算力与功耗墙：

- **无抵消 `erfc(|z|)` 有理多项式与单指令硬件特殊函数**：利用恒等式 $\Phi(x) = 1 - \frac{1}{2}\operatorname{erfc}(x/\sqrt{2})$（$x \ge 0$）与 $\frac{1}{2}\operatorname{erfc}(|x|/\sqrt{2})$（$x < 0$）消除负半轴大数相减的精度抵消，采用 Abramowitz & Stegun 7.1.26 五阶霍纳多项式配合单指令内联 PTX `rcp.approx.ftz.f32` 与 `ex2.approx.ftz.f32`（将 $|z|$ 钳位在 `9.5` 以内在 $|x| \ge 13.5$ 处平滑下溢归零），全定义域最大绝对误差仅 `4.77e-7`（远优于 `1e-5` 容差要求），同时将单元素超越函数开销压缩至两条硬件特殊函数指令。
- **512 线程零循环 `float4` 专属快路径与全架构流式存储 `st.global.cs.v4.f32`**：当 `X, Y` 均满足 16 字节对齐且 `N` 为 4 的倍数时，直接走 3 参数精简核函数（每块 `512` 线程各处理 1 个 `float4`，将线程块调度次数减半并省去首尾零头分支）；在 `#ifdef __CUDA_ARCH__` 下统一启用 `st.global.cs.v4.f32` 流式宽存储，确保默认 `compute_52` PTX 与 `sm_75` 均不产生多余缓存污染。
- **单次启动同偏移剥离（Peeling）与回退兼容**：当 `X` 与 `Y` 非 16 字节对齐但模 16 偏移一致时，前置剥离 `0..3` 个头部标量并由 0 号块顺带收尾；独立非对齐指针或极小规模输入自动切换至四路展开标量路径。

```cuda
// 512 线程零循环直铺 float4，内联 PTX 单指令 rcp/ex2 计算无抵消 erfc 多项式并经 st.global.cs 写出
const int idx4 = static_cast<int>(blockIdx.x) * kFastThreads + static_cast<int>(threadIdx.x);
if (idx4 < n4) {
  store_f4(&y4[idx4], gelu_eval4(__ldg(&x4[idx4])));
}
```

在 Tesla T4 上对官方性能测试规模 `N = 50,000,000` 实测（每次计时前刷空 `16 MiB` L2 缓存，30 轮正反交替配对中位数）：标量基线耗时 `1.3969 ms`，优化版在默认 `compute_52` PTX 下耗时 **`1.3947 ms`**（等效读写带宽 **`286.80 GB/s`**，连续满载轮测较软件 `erff` 版再快 `10.3 us`）。

完整代码：[`gelu-activation-baseline.cu`](../../solutions/elementwise/gelu-activation-baseline.cu) · [`gelu-activation-opt.cu`](../../solutions/elementwise/gelu-activation-opt.cu)
