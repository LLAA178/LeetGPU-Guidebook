### [layer-norm-backward](https://leetgpu.com/challenges/layer-norm-backward)

**官方 T4 实测**（2026-11-30）：优化版通过全部测试，耗时 **3.38 ms**，提交时位于第 **86.4** 百分位。
*环境: CUDA*

给定形状为 `[N, C]` 的输入 `x`、上游梯度 `dy`、通道缩放参数 `gamma` 以及前向保存好的行均值 `mean` 与行标准差倒数 `rstd`，同时算出对输入的梯度 `dx`（形状 `[N, C]`）、对缩放参数的梯度 `dgamma`（形状 `[C]`）以及对偏置的梯度 `dbeta`（形状 `[C]`）。

用官方 `N = 2, C = 4`、`gamma = [1, 1, 1, 1]` 的例子把行方向与列方向的梯度一次算通：
1. **还原标准化激活 `xhat`**：第 0 行 `x = [1, 2, 3, 4]`、`mean = 2.5`、`rstd ≈ 0.8944`，算出 `xhat ≈ [-1.3416, -0.4472, 0.4472, 1.3416]`；第 1 行 `x = [-1, 0, 0, 1]`、`mean = 0`、`rstd ≈ 1.4142`，算出 `xhat ≈ [-1.4142, 0, 0, 1.4142]`。
2. **沿行求和得 `dgamma` 与 `dbeta`**：`dy` 两行为 `[1, 1, 1, 1]` 与 `[1, 0, 0, 1]`。按列直接相加得到 `dbeta = [2, 1, 1, 2]`；按列将 `dy * xhat` 相加，第 0 列两行都是 `1 × 负数`，累加得到 `dgamma ≈ [-2.7559, -0.4472, 0.4472, 2.7559]`。
3. **行内去均值与去投影得 `dx`**：令 `g = dy * gamma`，每行算出均值 `mean_g = mean(g)` 与投影系数 `proj = mean(g * xhat)`，按 `dx = rstd * (g - mean_g - xhat * proj)` 写回：第 0 行 `g` 全为 `1`（纯平移会被归一化完全抵消），故 `dx = [0, 0, 0, 0]`；第 1 行 `mean_g = 0.5, proj = 0`，输出 `dx ≈ [0.7071, -0.7071, -0.7071, 0.7071]`。

> baseline

直观拆法按归约方向分成两个核函数：第一个核函数按行并行，每行读两遍 `x` 和 `dy`（第一遍归约 `mean_g` 与 `proj`，第二遍写出 `dx`）；第二个核函数按 `32 × 8` 二维分块沿列方向重读一遍 `x` 和 `dy`，累加写出 `dgamma` 和 `dbeta`（直接覆盖输出缓冲区预填的 `123.0` 脏值）：

```cuda
// 核函数 1：每行读两遍 x 与 dy，归约 mean_g 和 proj 后写出 dx
layernorm_bwd_baseline_dx_kernel<<<N, kThreads>>>(x, gamma, mean, rstd, dy, dx, C, inv_c);
// 核函数 2：按 32 列 x 8 行二维分块重读一遍 x 与 dy，沿 N 维归约写出 dgamma 与 dbeta
layernorm_bwd_baseline_dg_db_kernel<<<(C + 31) / 32, kThreads>>>(x, mean, rstd, dy, dgamma, dbeta, N, C);
```

> optimized：单参数零溢出常驻块 + 片上 `gamma` 减压与 64 块二维二级缓存并行归约

在官方计时规模 `N = 16,384, C = 4,096` 下，`x`、`dy`、`dx` 三个大矩阵各占 `268.44 MB`。基线版三读一写合计高达 `1.88 GB` 显存流量；即便合并为单遍扫描，如果在默认编译架构下使用双参数启动边界（把每线程寄存器硬压到 `32` 个，触发 `132` 字节局部显存溢出读写）或每行执行三次块同步，仍会严重拉低有效带宽。

优化版将全流程压至理论下限 **`805.3 MB`（一读 `x`、一读 `dy`、一写 `dx`）** 并打满显存带宽：
- **片上缓存 `gamma` 释放存活寄存器与单参数零溢出边界**：启动 `80` 个常驻 `512` 线程块（单参数 `__launch_bounds__(512)` 彻底消除默认编译架构下的寄存器溢出悬崖，局部显存溢出为 `0`），在入口处把 `16 KiB` 的 `gamma` 一次性装入片上共享内存 `s_gamma4[1024]`，省下每线程 `8` 个跨行常驻寄存器，让线程块在各自私有寄存器 `dg0..1, db0..1` 内零原子冲突地累加约 `205` 行列梯度。
- **双槽乒乓两同步归约与缓存流式宽写出**：行内把 `sum(g)` 与 `sum(g * xhat)` 合并进一次双标量洗牌归约，通过独立 `s_warp` 加双槽乒乓广播 `s_bcast[iter & 1]` 省去行间第 3 道 `__syncthreads()` 栅栏，算完后用带缓存流式提示的 16 字节向量存储 `st.global.cs.v4.f32` 直接写出 `dx`：

```cuda
// 片上共享内存读取 gamma，双槽乒乓广播省去第 3 道块同步，再用缓存流式提示宽存储写出 dx
const float4 gam0 = s_gamma4[tid];
const float4 gam1 = s_gamma4[tid + 512u];
// ... 累加寄存器私有列梯度 dg0..1, db0..1 并完成双标量洗牌归约 ...
block_allreduce_dual_mean_pingpong<512>(
    sum_g, sum_gx, kInv4096, s_warp, &s_bcast[iter & 1], &mean_g, &proj);
store_streaming_vec4(&dx4[row_base + tid], out0);
store_streaming_vec4(&dx4[row_base + tid + 512u], out1);
```

- **全芯片 `64` 块二维二级缓存（L2 cache）并行收尾**：常驻块结束时把 `80` 份局部列和写入 `2.5 MiB` 二级缓存驻留数组，紧接启动 `64` 个二维线程块（`16` 列 `float4` × `8` 行并行归约线程）铺满全部流式多处理器并行汇总写出 `dgamma` 与 `dbeta`，彻底消除少量尾块串行扫二级缓存的微秒级拖尾。

在官方性能评测规模 `N = 16,384, C = 4,096` 下（每次计时前刷空二级缓存，取 15 轮中位数）：双核多遍基线耗时 `7.52 ms`，单参数零溢出常驻单遍融合优化版降至 **`2.78 ms`**（提速 **`2.70x`**，等效显存带宽 **`289.3 GB/s`**）。

完整代码：[双核分治基线](../../solutions/normalization/layer-norm-backward-baseline.cu) · [常驻单遍融合优化](../../solutions/normalization/layer-norm-backward-opt.cu)
