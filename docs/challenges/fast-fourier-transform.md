### [fast-fourier-transform](https://leetgpu.com/challenges/fast-fourier-transform)

**官方 T4 实测**（2026-11-30）：优化版通过全部测试，耗时 **0.13 ms**，提交时位于第 **88.5** 百分位。
*环境: CUDA*

对长度为 `N` 的一维复数序列（按 `[real_0, imag_0, real_1, imag_1, ...]` 实虚部交错存储，数组总长 `2N`）计算正向离散傅里叶变换（DFT）`X_k = sum_{n=0}^{N-1} x_n * exp(-i * 2π * k * n / N)`，将结果按相同交错格式写入 `spectrum`。

以官方示例为例：
1. **示例 1（`N = 4` 单位冲激序列）**：输入为 `[1+0i, 0+0i, 0+0i, 0+0i]`。由于仅 `n = 0` 项非零且 `exp(-i * 2π * k * 0 / 4) = 1`，所有频率分量 `X_0 .. X_3` 均等于 `1+0i`，输出 `[1, 0, 1, 0, 1, 0, 1, 0]`。
2. **示例 2（`N = 2` 常数序列）**：输入为 `[1+0i, 1+0i]`。直流分量 `X_0 = 1 + 1 = 2+0i`，高频分量 `X_1 = 1 + 1 * exp(-iπ) = 1 - 1 = 0+0i`，输出 `[2, 0, 0, 0]`。

> baseline：逐层全局 Stockham 基 2 蝶形 + 非 2 幂直接 DFT

基线版对 2 的幂次长度运行自排序的 Stockham 基 2 蝶形算法（省去显式位逆序重排），每推进一层子变换跨度就启动一次核函数，在两块全局显存缓冲之间乒乓读写；遇到非 2 的幂次长度（如功能测试中的 `N = 250`）则回退到每线程计算一个频点的 `O(N^2)` 直接求和：

```cuda
const int j = tid & (m - 1);
const int p = tid / m;
const float2 a = src[p * m + j];
const float2 b = src[p * m + half_n + j];
const float angle = static_cast<float>(-kTwoPi * static_cast<double>(j) / static_cast<double>(m << 1));
float s, c;
sincosf(angle, &s, &c);
const float2 bw = make_float2(b.x * c - b.y * s, b.x * s + b.y * c);
dst[p * (m << 1) + j] = make_float2(a.x + bw.x, a.y + bw.y);
dst[p * (m << 1) + m + j] = make_float2(a.x - bw.x, a.y - bw.y);
```

在性能评测规模 `N = 262,144 = 2^18`（复数数据量 `2.1 MB`）下，逐层基 2 方案需要连续启动 18 层蝶形核函数并外加首尾转换，每层都要对全局缓冲做一遍完整读写；此外，当非 2 幂输入规模增大时，`O(N^2)` 直接求和的计算量会急剧膨胀。

> optimized：片上共享旋转因子表 + 递推 Bailey 四步基 8 FFT + 纯单精度折叠 Bluestein 变换

优化版利用 `262,144 = 512 × 512` 的二维分解，把 18 层全局蝶形压缩为两次核函数启动，并消除高开销的重复三角函数与双精度转换指令：

- **`20.25 KiB` 高驻留片上基 8 变换与旋转因子表预计算**：每个 `256` 线程块每次负责 `4` 列（第 1 趟）或 `4` 行（第 2 趟）共 `4 × 512` 点变换，片上共享内存控制在 `20.25 KiB`，使单个流式多处理器可同时驻留 `3` 个线程块（`75%` 占用率）且完全零寄存器溢出。块入口由 `256` 个线程各调用 1 次精确 `sincosf` 填满全部 `512` 点单位根表 `s_w512`（后半段由半周期反号直接导出），使后续 3 层基 8 蝶形全程直接查共享内存，零三角函数指令开销。
- **32 字节扇区对齐读写与 Bailey 旋转因子复数递推**：第 1 趟每块按 `4` 列（恰好对齐 `32 B` 显存扇区）合并读入，完成列变换后利用 `k_1 = 64 u + r` 等距步进性质，每线程仅算 1 次初始旋转因子与 1 次步进因子，内层 `8` 步通过寄存器复数乘法递推生成全部 `W_{262144}^{k_1 n_0}`，全程零双精度运算与零 64 位整数除法；第 2 趟合并读入 `4` 行完成行变换后在片上转置并按自然顺序合并写回 `spectrum`。
- **任意非 2 幂长度的纯单精度相位折叠 Bluestein 变换**：利用 `-2kn = -k^2 - n^2 + (k - n)^2` 将任意长度 `N` 转化为补零长度 `M = next_pow2(2N - 1)` 的快速圆周卷积；相位计算先在整数域将 `(n * n) % (2N)` 折叠至 `[-N, N]` 区间（在 24 位单精度尾数内零舍入损失），再以纯单精度映射到 `[-π, π]` 区间调用 `sincosf`，兼顾高精度与高吞吐。

```cuda
// 块入口仅调用 1 次 sincosf 生成完整 512 点单位根表，基 8 蝶形内层零三角函数调用
const float ang = -kPiF * (static_cast<float>(tid) * (1.0f / 256.0f));
sincosf(ang, &s, &c);
s_w512[tid] = make_float2(c, s);
s_w512[tid + 256] = make_float2(-c, -s);
```

在官方性能测试规模 `N = 262,144` 下（每次计时前刷空 L2 缓存，取 15 轮中位数），逐层基 2 基线版耗时 `0.44 ms`（`0.4351 ms`），两趟片上基 8 优化版降至 **`0.045 ms`**（`0.0447 ms`，提速 **`9.7x`**，等效吞吐 **`527.4 GFLOPS`**）。

完整代码：[逐层 Stockham 基 2 基线](../../solutions/reduction/fast-fourier-transform-baseline.cu) · [两趟 Bailey 基 8 + Bluestein 优化版](../../solutions/reduction/fast-fourier-transform-opt.cu)
