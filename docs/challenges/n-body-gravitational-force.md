### [n-body-gravitational-force](https://leetgpu.com/challenges/n-body-gravitational-force)

**官方 T4 实测**（2026-11-30）：优化版通过全部测试，耗时 **0.70 ms**，提交时位于第 **50.0** 百分位。
*环境: CUDA*

给定三维空间中 `N` 个质点的坐标矩阵 `positions`（尺寸 `N x 3`，行主序）与质量数组 `masses`（长度 `N`），按软化引力公式 $\mathbf{F}_i = \sum_{j \neq i} m_j \frac{\mathbf{r}_j - \mathbf{r}_i}{(|\mathbf{r}_j - \mathbf{r}_i|^2 + \varepsilon^2)^{3/2}}$（软化因子 $\varepsilon = 10^{-3}$）计算每个质点受到的合引力并写入 `forces`（尺寸 `N x 3`）。

拿官方样例（`N = 2`，`positions = [[0, 0, 0], [0, 3, 4]]`，`masses = [2, 1]`）走一遍：从质点 0 指向质点 1 的位移向量为 `(0, 3, 4)`，距离平方为 `0 + 9 + 16 = 25`，加上软化项 $\varepsilon^2 = 10^{-6}$ 后分母 $(25 + 10^{-6})^{3/2} \approx 125$，比例系数 `1 / 125 = 0.008`；质点 0 受质点 1（`m_1 = 1`）吸引得到 `1 * 0.008 * (0, 3, 4) = [0.000, 0.024, 0.032]`，质点 1 受质点 0（`m_0 = 2`）反向吸引得到 `2 * 0.008 * (0, -3, -4) = [0.000, -0.048, -0.064]`。当 `j == i` 时位移向量严格为 `(0, 0, 0)`，乘积自然为 `0`，因此内层循环无需额外判断 `j != i`。

> baseline

每个线程负责一个目标质点 `i`，顺序遍历全局显存中的全部 `N` 个源质点 `j`，用 `sqrtf(dist_sq) * dist_sq` 计算距离三次方分母并累加三维合力，最后写回 `forces[3 * i .. 3 * i + 2]`。

```cuda
for (int j = 0; j < N; ++j) {
  float rx = positions[3 * j + 0] - xi;
  float ry = positions[3 * j + 1] - yi;
  float rz = positions[3 * j + 2] - zi;
  float dist_sq = rx * rx + ry * ry + rz * rz + 1.0e-6f;
  float scale = masses[j] / (sqrtf(dist_sq) * dist_sq);
  fx += scale * rx;  fy += scale * ry;  fz += scale * rz;
}
```

> optimized：连续合并转置 + `float4` 共享内存广播 + 四质点寄存器分块与 16 子组切分

官方性能测试规模为 `N = 8,192`，共包含 $8192^2 = 67,108,864$ 次成对引力交互（约 `1.34 GFLOP` 计算量与 `6,711` 万次平方根倒数运算），属于典型的高算术强度计算受限核函数。朴素实现既存在 `positions[3 * j]` 的跨步非合并读取，又在未开启快速数学编译参数时退化为多指令精确开方序列，且每线程仅维护单个目标质点时共享内存读取流量偏高。优化版从访存合并、寄存器级算术复用、硬件特殊函数内联指令与子组并发四个维度协同加速：

- **步长 1 合并加载与无冲突 `float4` 片上打包**：`positions` 为 `[N, 3]` 交错布局，块内 128 个线程先以步长 1 连续合并读取 `3 * 128 = 384` 个 `float` 到共享内存（shared memory，线程块内高速片上内存）缓冲 `s_pos_raw`，随后按 `3 * tid` 重排并与质量 `masses` 一起打包进 `float4 s_body[128]`（由于 3 与 32 互质，32 个通道访问 `3 * tid` 恰好落在 32 个不同存储体上，零存储体冲突 bank conflict，即避免多通道同周期争用同一共享内存存储体）。内层循环用单条 128 位 `LDS.128` 指令一次取齐 `(x_j, y_j, z_j, m_j)`。
- **单线程四目标质点寄存器分块与 16 子组源质点切分**：将块内 128 个线程切分为 16 个 8 通道子组，每个线程在寄存器中常驻 `4` 个目标质点的三维坐标与累加器（每块负责 `8 × 4 = 32` 个目标质点，`N = 8,192` 时启动 256 个线程块均匀铺满全部 40 个流式多处理器，每块仅占 `3.5 KiB` 共享内存）。单次从共享内存广播读入的源质点 `float4` 同时喂给寄存器内的 4 个目标质点，直接将片上共享内存读取带宽需求削减至四分之一；源质点按 `step * 16 + sub_j` 访问，使同一线程束（warp，锁步执行的 32 个线程）内的 4 个 8 通道子组分别无冲突广播相邻的 4 个 `float4`。
- **单周期硬件特殊函数 `rsqrt.approx.ftz.f32` 与融合乘加**：在不依赖 `-use_fast_math` 编译选项的前提下，通过内联 PTX 指令 `rsqrt.approx.ftz.f32` 直接调用硬件特殊函数单元单周期指令（相对误差约 $2.4 \times 10^{-7}$，远优于 $10^{-2}$ 评测容差），配合 `fmaf` 融合乘加计算距离平方与三维引力累加；全部源质点遍历完毕后，先在线程束内用 `__shfl_xor_sync` 归约到 8 通道子组，再经共享内存折叠 4 个线程束的部分和，最后以步长 1 连续合并写回 `forces`。

```cuda
// 内层展开：16 子组无冲突广播源质点 float4，单次片上加载同时复用更新 4 个目标质点
#pragma unroll 8
for (int step = 0; step < kStepsPerTile; ++step) {
  const float4 bj = s_body[step * kSubGroups + sub_j];
  #pragma unroll
  for (int b = 0; b < kBodiesPerThread; ++b) {
    float rx = bj.x - xi[b], ry = bj.y - yi[b], rz = bj.z - zi[b];
    float dist_sq = fmaf(rx, rx, fmaf(ry, ry, fmaf(rz, rz, 1.0e-6f)));
    float inv_r = fast_rsqrt_ftz(dist_sq);
    float scale = (bj.w * inv_r) * (inv_r * inv_r);
    fx[b] = fmaf(scale, rx, fx[b]);
    fy[b] = fmaf(scale, ry, fy[b]);
    fz[b] = fmaf(scale, rz, fz[b]);
  }
}
```

将全局跨步读取转化为片上 128 位无冲突广播、用四质点寄存器分块将片上流量压缩四分之三、并以单周期 `rsqrt.approx.ftz.f32` 跑满特殊函数与乘加双流水线后，`6,711` 万次引力交互可在单次核函数启动内高效完成。在官方性能测试规模 `N = 8,192` 下（每次计时前刷空二级缓存，取 20 轮中位数），Tesla T4 实测耗时从基线的 `1.484 ms` 降至 **`0.256 ms`**（提速 **`5.80x`**，每秒完成 `2,621` 亿次质点交互）。

完整代码：[`n-body-gravitational-force-baseline.cu`](../../solutions/reduction/n-body-gravitational-force-baseline.cu) · [`n-body-gravitational-force-opt.cu`](../../solutions/reduction/n-body-gravitational-force-opt.cu)
