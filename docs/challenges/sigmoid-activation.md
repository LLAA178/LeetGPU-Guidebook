### [sigmoid-activation](https://leetgpu.com/challenges/sigmoid-activation)

**官方 T4 实测**（2026-11-30）：优化版通过全部测试，耗时 **1.69 ms**，提交时位于第 **62.9** 百分位。
*环境: CUDA*

给定长度为 `N` 的 32 位单精度浮点向量 `X`，逐元素计算 Sigmoid 激活值 $\text{sigmoid}(x) = \frac{1}{1 + e^{-x}}$ 并写入输出向量 `Y`。

拿官方样例 1（`X = [0.0, 1.0, -1.0, 2.0]`、`N = 4`）走一遍：`x = 0.0` 时 `1 / (1 + e^0) = 0.5`；`x = 1.0` 时 `1 / (1 + e^-1) ≈ 0.7311`；`x = -1.0` 时 `1 / (1 + e^1) ≈ 0.2689`；`x = 2.0` 时 `1 / (1 + e^-2) ≈ 0.8808`，最终得到 `Y = [0.5, 0.7311, 0.2689, 0.8808]`。

> baseline

每个线程按一维全局下标 `idx` 读取 `X[idx]`，调用单精度指数函数 `expf` 计算 `1.0f / (1.0f + expf(-X[idx]))` 后写回 `Y[idx]`，并去掉主机端多余的同步开销。

```cuda
const int idx = blockIdx.x * blockDim.x + threadIdx.x;
if (idx < N) {
  Y[idx] = 1.0f / (1.0f + expf(-X[idx]));
}
```

> optimized：512 线程零循环 `float4` 向量化 + 单指令 FTZ 硬件指数/倒数 + 全架构流式写出

官方性能测试规模为 `N = 50,000,000`（读取 `X` `200 MB` 并写出 `Y` `200 MB`，总显存流量 `400 MB`），属于典型的显存带宽受限算子；在默认无 `-ftz=true` 编译选项下，普通 `__fdividef` 仍会附带非规格化数与上溢范围分支检查，而限定架构宏的流式存储也会在默认 `compute_52` PTX 目标下退化：

- **512 线程精简快路径 128 位 `float4` 合并访存**：当 `X, Y` 满足 16 字节对齐且 `N` 为 4 的倍数时，直接进入 3 参数精简核函数（每块 `512` 个线程各处理 1 个 `float4` 即 `8.0 KiB`），使用 128 位只读加载 `__ldg` 让每个线程束单拍合并发起 512 字节连续显存请求，将线程块派发数量减半并移除整倍数场景下多余的首尾判断。
- **有界钳位与单指令内联 PTX 特殊函数直通（`ex2.approx.ftz.f32` + `rcp.approx.ftz.f32`）**：先用无分支最大最小指令将输入钳位到 `[-80, 80]`（在 `|x| > 80` 处截断误差低于 $1.8 \times 10^{-35}$，规避极端大数溢出），再通过两条单指令内联 PTX 直接映射为硬件 `MUFU.EX2` 与 `MUFU.RCP`（实测最大绝对误差仅 $1.79 \times 10^{-7}$，远优于 `1e-5` 容差要求）。
- **全架构流式存储 `st.global.cs.v4.f32` 与同偏移剥离对齐**：在 `#ifdef __CUDA_ARCH__` 下统一启用 `st.global.cs.v4.f32` 流式宽存储，使默认 `compute_52` PTX 与 `sm_75` 同步获益；非整倍数或具有相同模 16 偏移的指针由带剥离的 `float4` 核函数单次启动完成，独立非对齐指针自动回退至四路标量路径。

```cuda
// 无分支钳位后直接调用单指令 FTZ 硬件指数与倒数，消除软件范围缩放分支
const float xc = fminf(fmaxf(x, -80.0f), 80.0f);
const float y = ptx_rcp_ftz(1.0f + ptx_exp_ftz(-xc));
```

消除除法范围检查指令并让 `400 MB` 输入输出全程保持 128 位满扇区流式传输后，算子耗时直接贴近硬件物理带宽上限。在官方性能测试规模 `N = 50,000,000` 下（每次计时前刷空 `16 MiB` L2 缓存，取 30 轮正反交替配对中位数）：标量基线耗时 `1.4048 ms`，`float4` 流式向量化优化版降至 **`1.4013 ms`**（默认 `compute_52` PTX 下 `1.4024 ms`，等效读写带宽 **`285.44 GB/s`**）。

完整代码：[`sigmoid-activation-baseline.cu`](../../solutions/elementwise/sigmoid-activation-baseline.cu) · [`sigmoid-activation-opt.cu`](../../solutions/elementwise/sigmoid-activation-opt.cu)
