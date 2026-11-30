### [integral-image](https://leetgpu.com/challenges/integral-image)
*环境: CUDA*

给定形状为 `[H, W]` 的二维单精度浮点图像 `input`，计算其积分图（Integral Image，也称二维求和面积表）：每个位置 `(r, c)` 输出左上角子矩形 `input[0..r, 0..c]` 内所有像素的累加和 `output[r, c]`。

用官方 `3 × 3` 样例 `[[1, 2, 3], [4, 5, 6], [7, 8, 9]]` 走一遍：

- 第 0 行从左往右前缀累加得到 `[1, 3, 6]`；
- 第 1 行像素 `[4, 5, 6]` 先求本行前缀 `[4, 9, 15]`，再与上方第 0 行对应相加得到 `[5, 12, 21]`；
- 第 2 行像素 `[7, 8, 9]` 本行前缀 `[7, 15, 24]` 与上方 `[5, 12, 21]` 相加得到 `[12, 27, 45]`。

> baseline

按二维前缀和的行列可分离性质拆成两次 kernel 启动：第一个 kernel 每行一个线程把行向包含前缀和写进 `output`，第二个 kernel 每列一个线程在 `output` 上原地往下累加：

```cuda
__global__ void row_inclusive_scan_baseline_kernel(
    const float* __restrict__ input, float* __restrict__ output, int H, int W) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= H) return;
    double acc = 0.0;
    for (int c = 0; c < W; ++c) {
        acc += static_cast<double>(input[size_t(r) * W + c]);
        output[size_t(r) * W + c] = static_cast<float>(acc);
    }
}
```

在官方评测规模 `H = 8,192, W = 8,192`（共 6,710 万像素，输入输出各占 `268.4 MB`）下，两趟分离扫描需要读一次 `input`、写一次中间行和到 `output`，再把整张 `output` 重新读出并覆盖写回，总显存流量高达 `1,073.7 MB`（图像体积的 4 倍）；同时全图累加项多达数千万个，纯单精度逐项累加会产生明显舍入漂移。

> optimized：单趟 `1R + 1W` 反对角线二维波前融合扫描 + 双精度跨块边界与误差补偿合成

优化版将“横向行前缀 + 纵向列前缀”彻底融合进**单趟显存读写（`1R + 1W`）**的持久二维波前（2D Wavefront）核函数，把全图显存总流量直接砍半至理论下界 `536.9 MB`（只读一遍 `input`，只流式写出一遍 `output`）：

- **三矩形正交分解（砍掉中间矩阵往返显存读写）**：把图像切分为 `64 × 128`（`64` 行 × `32` 个 `float4`）的二维分块 `(ty, tx)`。块内任意像素 `(r, c) = (ty·64 + u, tx·128 + v)` 的左上积分矩形 `[0..r, 0..c]` 精确拆成三个互不重叠的子区域之和：上方已完成的整块底边积分 `Top[v] = S[ty·64 - 1, c]`（`128` 个 `double`）、左侧当前条带的二维前缀和 `Left2D[u]`（覆盖 `[ty·64..r, 0..tx·128 - 1]`，仅 `64` 个 `double`），以及当前块内部的局部二维前缀和 `A[u, v]`。相邻分块之间仅通过二级缓存（`ld.global.cg` / `st.global.cg`）传递 `192` 个双精度边界值，彻底省掉 `536.9 MB` 的中间全局显存读写。
- **无死锁反对角线动态派发与全指令集流式存储**：启动 `80` 个常驻线程块（恰好整波驻留全卡流式多处理器），通过 `atomicAdd(&g_tile_ctr, 1)` 按反对角线拓扑序 `d = ty + tx` 动态领取分块——任意分块的上邻 `(ty - 1, tx)` 与左邻 `(ty, tx - 1)` 均位于前一条反对角线 `d - 1`，序号严格更小且必定先于当前块被调度完成，在数学上保证 100% 零死锁。所有全局流式写出指令 `st.global.cs.v4.f32` 与二级缓存直达指令均启用全设备架构内联 PTX，在默认即时编译与原生编译下均完全消除写分配（Write-Allocate）伪读流量。
- **防相消束内扫描与双浮点 `(hi, lo)` 补偿合成**：块内 `8` 个线程束（warp，锁步执行的 32 个线程）各自在寄存器中驻留 `8` 行 `float4`，横向用 `__shfl_up_sync(0xffffffffu, w_inc, 1)` 直接获取前驱独占和（杜绝 `w_inc - p3` 在大数正负抵消时的有效位丢失），纵向在寄存器内做 `8` 行累加；跨分块的 `Top` 与 `Left2D` 全程以 `double` 精确传递并拆分为高低双 `float` 对，最终在寄存器中通过无损误差补偿加法合成终值并一次性流式写出。

```cuda
// 单趟 1R + 1W 融合：块内寄存器完成 64×128 局部二维前缀 v[k]，与双精度拆分的上边界 (p_hi, p_lo)
// 和左条带边界 (l_hi, l_lo) 做误差补偿合成，经 st.global.cs.v4.f32 直接流式写回 output
const float s = p_hi.x + l_hi;
const float t = s - p_hi.x;
const float e = (l_hi - t) + (p_hi.x - (s - t));
out_v.x = s + (v[k].x + (p_lo.x + l_lo + e));
```

对于宽度未满 128、尺寸超过 8,192、非 4 倍数或地址未对齐的输入，代码自动切换至束级行扫描与 `32 × 33` 共享内存无冲突列分块通用路径。在官方性能测试规模 `H = 8,192, W = 8,192`（逻辑最小读写量 `536.9 MB`）下（每次计时前刷空 16 MiB 二级缓存，取 25 轮中位数）：标量双趟基线耗时 `11.41 ms`，两趟分离优化版耗时 `3.87 ms`，单趟 `1R + 1W` 反对角线二维波前融合版进一步降至 **`2.08 ms`**（较标量基线提速 **`5.49x`**，较两趟分离版再提速 **`1.86x`**，逻辑有效带宽达 **`258.5 GB/s`**，相对双精度参考最大误差仅 `7.63e-6`）；提交 LeetGPU 官方 Tesla T4 实测耗时 **`2.57 ms`**（较两趟版官方实测 `4.87 ms` 缩短 **`47.2%`**），位列 **第 94.4 百分位**。

完整代码：[`integral-image-baseline.cu`](../../solutions/reduction/integral-image-baseline.cu) · [`integral-image-opt.cu`](../../solutions/reduction/integral-image-opt.cu)
