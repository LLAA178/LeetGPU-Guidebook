### [rms-norm-backward](https://leetgpu.com/challenges/rms-norm-backward)

**官方 T4 实测**（2026-11-30）：优化版通过全部测试，耗时 **3.40 ms**，提交时位于第 **72.2** 百分位。
*环境: CUDA*

给定前向输入矩阵 `x`（形状 `[N, C]`）、缩放权重 `weight`（`[C]`）以及上游梯度 `dy`（`[N, C]`），重新计算每行的均方根倒数 `rstd_i = rsqrt(mean(x_i^2) + eps)`，同时求出输入梯度 `dx`（`[N, C]`）与沿行方向累加的权重梯度 `dweight`（`[C]`）。

用官方样例（`N = 2, C = 4, eps = 1e-5`，`weight = [1, 2, 0.5, 1]`）走一遍：
- **算输入梯度 `dx`**：第 0 行 `x_0 = [1, -1, 1, -1]`、`dy_0 = [1, 1, 1, 1]`，平方均值为 `1`，`rstd_0 ≈ 1.0`，归一化值 `xhat_0 = [1, -1, 1, -1]`；逐元素乘权重得 `g_0 = [1, 2, 0.5, 1]`，投影均值 `proj_0 = (1 - 2 + 0.5 - 1) / 4 = -0.375`，代入 `rstd_0 * (g_0 - xhat_0 * proj_0)` 得到 `dx_0 = [1.375, 1.625, 0.875, 0.625]`。同理第 1 行 `x_1 = [2, 0, 0, 0]`、`dy_1 = [1, 0, 0, 1]` 的 `rstd_1 = 1`、`xhat_1 = [2, 0, 0, 0]`、`proj_1 = 0.5`，算出 `dx_1 = [0, 0, 0, 1]`。
- **算权重梯度 `dweight`**：把每一行的 `dy_i * xhat_i` 按列相加，第 0 行贡献 `[1, -1, 1, -1]`，第 1 行贡献 `[2, 0, 0, 0]`，相加得到 `dweight = [3, -1, 1, -1]`（评测环境的 `dx` 和 `dweight` 预填了非零脏值，必须完整覆盖写入）。

> baseline

按行列两个方向拆成两个核函数：第一个核函数每块负责一行，分三趟读取 `x` 和 `dy` 算出 `rstd_i`、`proj_i` 并写出 `dx`；第二个核函数每线程负责一列，纵向扫过全部 `N` 行累加 `dy * x * rstd` 覆盖写入 `dweight`：

```cuda
// 第 1 个核函数写出每行 dx 并保存 g_rstd[row]；第 2 个核函数按列纵向累加 dweight
__global__ void rmsnorm_bwd_dweight_kernel(const float* __restrict__ x,
                                           const float* __restrict__ dy,
                                           float* __restrict__ dweight,
                                           int N, int C) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= C) return;
    double acc = 0.0;
    for (int i = 0; i < N; ++i) {
        acc += static_cast<double>(dy[i * C + col] * (x[i * C + col] * g_rstd[i]));
    }
    dweight[col] = static_cast<float>(acc);
}
```

> optimized：常驻块跨同步软件流水预取 + 片上权重减压与 64 块二维二级缓存并行归约

在官方评测规模 `N = 16,384, C = 4,096` 下，`x`、`dy`、`dx` 各占 `268.44 MB`。双核基线在算 `dx` 与 `dweight` 时反复扫描全局内存，总流量超过 `2.1 GB`；即便合并成常驻单遍扫描，如果每行做三次块同步、逐行等数据到齐后再发下一行读取，或者采用双参数启动边界触发即时编译寄存器溢出，仍会白白损失数十个百分点的有效显存带宽。

优化版将全局显存读写锁定在理论下限 **`805.3 MB`（一读 `x`、一读 `dy`、一写 `dx`）** 并打通跨同步访存流水线：
- **片上缓存 `weight` 释放存活寄存器与单参数零溢出边界**：`C = 4,096` 对应 `512 线程 × 2 个 float4`。启动 `80` 个常驻 `512` 线程块（单参数 `__launch_bounds__(512)` 彻底避开默认编译架构下的寄存器溢出悬崖，局部显存溢出为 `0`），入口处把 `16 KiB` 的 `weight` 装入片上共享内存 `s_w4[1024]`，省去每线程 `8` 个长生命周期寄存器，使跨行私有寄存器 `dw0, dw1` 零原子累加得以高效驻留。
- **跨同步软件流水预取与双槽乒乓两同步归约**：利用 `mean(g * xhat) = mean(dy * weight * x) * rstd` 将行统计合并为一次双标量归约，并通过独立 `s_warp` 加双槽乒乓广播 `s_bcast[iter & 1]` 砍掉原本行尾的第 3 次 `__syncthreads()`；同时在进入当前行块同步前提前发射下一行 `row + gridDim.x` 的 `float4` 宽读取指令，让下一行 `32 KiB` 的显存读取与当前行的洗牌归约和带缓存流式提示的 16 字节向量存储 `st.global.cs.v4.f32` 并行重叠：

```cuda
// 在进入当前行双标量归约前提前预取下一行 (x, dy)，消除块同步期间的显存总线空闲
if (next_row < N) {
    const size_t next_base = static_cast<size_t>(next_row) << 10;
    nx0  = load_in_vec4(&x4[next_base + tid]);
    ndy0 = load_in_vec4(&dy4[next_base + tid]);
    nx1  = load_in_vec4(&x4[next_base + tid + 512u]);
    ndy1 = load_in_vec4(&dy4[next_base + tid + 512u]);
}
```

- **全芯片 `64` 块二维二级缓存（L2 cache）并行收尾**：常驻块退出时把 `80` 份局部权重梯度写入仅占 `1.25 MiB` 的二级缓存驻留缓冲，随后启动 `64` 个二维线程块（`16` 列 `float4` × `8` 行并行归约线程）铺满全部流式多处理器并行归约覆盖写入 `dweight`。

在官方性能评测规模 `N = 16,384, C = 4,096` 下（每次计时前刷空二级缓存，取 15 轮中位数）：双核多遍基线耗时 `6.89 ms`，软件流水常驻单遍优化版降至 **`2.78 ms`**（提速 **`2.48x`**，等效显存带宽 **`290.0 GB/s`**）。

完整代码：[双核分治基线](../../solutions/normalization/rms-norm-backward-baseline.cu) · [软件流水常驻单遍融合优化](../../solutions/normalization/rms-norm-backward-opt.cu)
