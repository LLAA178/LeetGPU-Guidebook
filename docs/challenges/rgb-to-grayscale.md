### [rgb-to-grayscale](https://leetgpu.com/challenges/rgb-to-grayscale)

**官方 T4 实测**（2026-11-30）：优化版通过全部测试，耗时 **0.30 ms**，提交时位于第 **62.3** 百分位。
*环境: CUDA*

给定一维交错排布 `(R, G, B, R, G, B, ...)` 的 `height x width` 彩色浮点图像 `input`（总长度 `height * width * 3`），按标准亮度转换公式 `gray = 0.299 * R + 0.587 * G + 0.114 * B` 计算每个像素的灰度值并写入 `output`（总长度 `height * width`）。

拿官方 `2 x 2` 样例 `input = [255, 0, 0, 0, 255, 0, 0, 0, 255, 128, 128, 128]` 走一遍：纯红像素 `[255, 0, 0]` 变为 `0.299 * 255 = 76.245`，纯绿像素 `[0, 255, 0]` 变为 `0.587 * 255 = 149.685`，纯蓝像素 `[0, 0, 255]` 变为 `0.114 * 255 = 29.07`，中性灰 `[128, 128, 128]` 变为 `(0.299 + 0.587 + 0.114) * 128 = 128.0`，依次写入 `output = [76.245, 149.685, 29.07, 128.0]`。

> baseline

每个线程对应一个像素 `idx`，直接按跨步 3 读取 `input[3 * idx + 0..2]` 的红、绿、蓝三个分量，加权求和后写入 `output[idx]`。

```cuda
const int idx = blockIdx.x * blockDim.x + threadIdx.x;
if (idx < total_pixels) {
  const int rgb_idx = 3 * idx;
  output[idx] = (0.299f * input[rgb_idx] + 0.587f * input[rgb_idx + 1]) + 0.114f * input[rgb_idx + 2];
}
```

> optimized：中国剩余定理四路展开零共享内存寄存器洗牌 `3 x float4 -> 1 x float4` 核函数

官方性能测试尺寸为 `2,048 x 2,048`（共 `419.4` 万像素，读取 `50.33 MB` 彩色数据并写出 `16.78 MB` 灰度图，总流量 `67.11 MB`）。朴素实现按 `3 * idx` 跨步读取标量三元组，无法合并为 128 位 `float4` 向量事务；若改用共享内存做中转解交织，又会引入共享内存读写指令、同步指令以及流式多处理器驻留块数受限开销。优化版利用 $\gcd(3, 32) = 1$ 的同余双射性质，在纯寄存器内完成全合并四路展开解交织：

- **四路展开的步长 1 `float4` 满合并预取与 32 位精简快路径**：每个线程束（32 个线程）单次覆盖 4 组共 `384` 个 `float4`（对应 `512` 个完整像素、`6 KiB` 连续空间）。每组 3 条 `__ldg` 指令均对齐在连续 `512 B` 边界上，单线程先把全部 12 条 128 位加载推入在途队列以充分掩盖显存延迟；对 `total_pixels % 128 == 0` 的对齐尺寸直接调度零尾部分支的 32 位下标专属核函数。
- **无除法模 3 分拣与 $\mathbb{Z}_{96} \cong \mathbb{Z}_3 \times \mathbb{Z}_{32}$ 纯寄存器洗牌**：利用乘法移位恒等式 `q3 = (lane * 43) >> 7`（对 `0 <= lane < 32` 精确等于 `lane / 3`）无除法算出 `r3 = lane - q3 * 3`，在寄存器内重排得到模 `3` 余 `0, 1, 2` 的三个分量 `u0, u1, u2`，随后通过 `__shfl_sync` 向源通道 `(3 * lane + c) & 31` 取数，零共享内存、零冲突、零同步栅栏地拼出自身连续 4 个像素的 `(R, G, B)` 分量。
- **满扇区 128 位合并写回与非对齐回退**：因读写字节比为 `3 : 1` 且输出仅 `16.78 MB`，线程束以 512 字节整扇区 `float4` 直接合并写回 `output` 可避免流式旁路写转换抢占三倍体量的读取总线；尾部零头与非 16 字节对齐指针分别由尾块补齐路径与共享内存合并路径兜底。

```cuda
// 利用无除法 r3 = lane - ((lane * 43) >> 7) * 3 分拣 u0/u1/u2 后直接线程束洗牌解交织
const float4 u0 = (r3 == 0) ? v0 : ((r3 == 1) ? v1 : v2);
const float4 u1 = (r3 == 1) ? v0 : ((r3 == 2) ? v1 : v2);
const float4 u2 = (r3 == 2) ? v0 : ((r3 == 0) ? v1 : v2);
const float4 a = shfl_f4(u0, (3 * lane + 0) & 31);  // (R0, G0, B0, R1)
const float4 b = shfl_f4(u1, (3 * lane + 1) & 31);  // (G1, B1, R2, G2)
const float4 c = shfl_f4(u2, (3 * lane + 2) & 31);  // (B2, R3, G3, B3)
```

在官方性能测试规模 `width = 2,048, height = 2,048` 下（每次计时前刷空 `16 MiB` L2 缓存，取 30 轮正反交替配对中位数）：标量基线耗时 `0.2344 ms`，四路展开零共享内存寄存器洗牌优化版降至 **`0.2310 ms`**（默认 `compute_52` PTX 下 `0.2313 ms`，等效显存读写带宽 **`290.5 GB/s`**）。

完整代码：[`rgb-to-grayscale-baseline.cu`](../../solutions/elementwise/rgb-to-grayscale-baseline.cu) · [`rgb-to-grayscale-opt.cu`](../../solutions/elementwise/rgb-to-grayscale-opt.cu)
