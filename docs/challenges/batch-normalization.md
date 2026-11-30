# [Batch Normalization](https://leetgpu.com/challenges/batch-normalization)

BatchNorm 的关键不是公式，而是统计量和归一化之间的拆分方式。

> baseline

最朴素的写法是每个 channel 单独起一个 block：

- 先扫一遍求 `mean`
- 再扫一遍求 `variance`
- 最后第三遍写回归一化结果

```cuda
__global__ void batch_norm_baseline_kernel(const float* input,
                                           const float* gamma,
                                           const float* beta,
                                           float* output,
                                           int N,
                                           int C,
                                           float eps) {
  __shared__ float mean;
  __shared__ float variance;

  int channel = blockIdx.x;
  int tid = threadIdx.x;

  float thread_sum = 0.0f;
  for (int row = tid; row < N; row += blockDim.x) {
    thread_sum += input[row * C + channel];
  }

  float sum = block_reduce_sum(thread_sum);
  if (tid == 0) mean = sum / float(N);
  __syncthreads();

  float thread_sq_sum = 0.0f;
  for (int row = tid; row < N; row += blockDim.x) {
    float diff = input[row * C + channel] - mean;
    thread_sq_sum += diff * diff;
  }

  float sq_sum = block_reduce_sum(thread_sq_sum);
  if (tid == 0) variance = sq_sum / float(N);
  __syncthreads();

  float inv_std = rsqrtf(variance + eps);
  for (int row = tid; row < N; row += blockDim.x) {
    int index = row * C + channel;
    output[index] = gamma[channel] * ((input[index] - mean) * inv_std) + beta[channel];
  }
}
```
0.19 ms 43.8th (A100)

这版简单直接，但一个 channel 要来回扫三次，`N` 大时带宽利用不算好。

> tiled

思路变成：

- 先按 `(row tile, channel tile)` 分块累加 `sum / sumsq`
- 再单独 kernel 生成 `mean / inv_std`
- 最后按二维 tile 把输出写回

```cuda
__global__ void accumulate_stats_tiled_kernel(const float* input,
                                              float* sum,
                                              float* sumsq,
                                              int N,
                                              int C) {
  __shared__ float shared_sum[kStatsThreadRows][kTileChannels];
  __shared__ float shared_sumsq[kStatsThreadRows][kTileChannels];

  int channel = blockIdx.x * blockDim.x + threadIdx.x;
  int row_begin = blockIdx.y * kStatsRowsPerBlock;
  int row_end = min(row_begin + kStatsRowsPerBlock, N);

  float local_sum = 0.0f;
  float local_sumsq = 0.0f;
  if (channel < C) {
    for (int row = row_begin + threadIdx.y; row < row_end; row += blockDim.y) {
      float v = input[row * C + channel];
      local_sum += v;
      local_sumsq += v * v;
    }
  }

  shared_sum[threadIdx.y][threadIdx.x] = local_sum;
  shared_sumsq[threadIdx.y][threadIdx.x] = local_sumsq;
  __syncthreads();

  if (threadIdx.y == 0 && channel < C) {
    float total_sum = 0.0f, total_sumsq = 0.0f;
    for (int i = 0; i < kStatsThreadRows; ++i) {
      total_sum += shared_sum[i][threadIdx.x];
      total_sumsq += shared_sumsq[i][threadIdx.x];
    }
    atomicAdd(sum + channel, total_sum);
    atomicAdd(sumsq + channel, total_sumsq);
  }
}
```
0.06 ms 93.8th (A100)

这版的重点是把统计和写回都改成二维分块，让 `channel` 方向始终连续，适合 `N` 和 `C` 都比较大的情况。

这题最值得学的是：统计量是按 channel 聚合的，所以分块时要优先保证 channel 方向的连续性。

完整代码：[`solutions/normalization/batch-normalization.cu`](../../solutions/normalization/batch-normalization.cu)

## 优化版

*环境: CUDA*

对形状为 `[N, C]` 的二维输入张量沿批次维度（第 `0` 维）计算批归一化（Batch Normalization）：统计每个特征通道 `j` 在 `N` 个样本上的均值 `μ_j` 与总体方差 `σ_j^2`，按 `y_{i,j} = gamma_j * (x_{i,j} - μ_j) / sqrt(σ_j^2 + eps) + beta_j` 完成缩放与平移并写入 `output`。

以官方示例 1（`N = 3, C = 2, eps = 1e-5, gamma = [1, 1], beta = [0, 0]`）为例，输入为 `[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]`：
1. **统计通道均值与方差**：第 `0` 列 `[1, 3, 5]` 的均值为 `(1 + 3 + 5) / 3 = 3.0`，总体方差为 `((1 - 3)^2 + (3 - 3)^2 + (5 - 3)^2) / 3 = 8 / 3 ≈ 2.6667`；第 `1` 列 `[2, 4, 6]` 的均值为 `4.0`，总体方差同样为 `8 / 3`。
2. **归一化与仿射变换**：标准差倒数为 `1 / sqrt(8/3 + 1e-5) ≈ 0.6124`，第 `0` 列各元素减去均值 `3.0` 后乘以 `0.6124` 得到 `[-1.2247, 0.0, 1.2247]`，第 `1` 列同理，最终输出 `[[-1.2247, -1.2247], [0.0, 0.0], [1.2247, 1.2247]]`。

> baseline：单块单通道两遍跨步归约

基线版为每个通道分配一个独立线程块（共 `C` 个块），块内 256 个线程沿行方向以步长 `C` 跳着读同一列：第一遍求通道均值，第二遍求离差平方和，第三遍写回归一化结果：

```cuda
const float mean = s_mean;
float sq_sum = 0.0f;
for (int row = tid; row < n; row += kThreads) {
    const float d = input[static_cast<size_t>(row) * c + ch] - mean;
    sq_sum = fmaf(d, d, sq_sum);
}
```

在性能评测规模 `N = 5,000, C = 512`（输入与输出各 `10.24 MB`）下，同一线程束（warp，32 个锁步执行的线程组）里的 32 个线程在纵向跨行读取同一列时相邻地址相差 `512 × 4 = 2,048` 字节，每次 128 字节缓存行传输里只有 4 字节有用，显存有效带宽损失显著；同时整个 `10.24 MB` 输入要被读三遍。

> optimized：共享首行锚点 `float4` 合并统计 + 尾块原子收尾 + 逆序二级缓存复用流式写出

优化版把访问模式改成横向连续合并读写，只在统计趟读一遍 `input`、在写出趟做一遍流式变换，总共仅需两次核函数启动（`N * C <= 8192` 的小张量直接合并为单次启动）：

- **共享首行锚点二维 `float4` 合并统计（零双精度除法、零寄存器溢出）**：将通道按 `32` 个 `float4`（即连续 `128` 个通道、`512` 字节）划分为列瓦片，再沿批次维 `N` 切分出 `20` 组（共 `4 × 20 = 80` 个常驻块，均匀铺满 Tesla T4 的 40 个流多处理器）。所有分片与线程束统一减去全局第 `0` 行对应通道元素 `in4[col4]` 作为公共锚点，在单精度寄存器内做 4 路展开的中心化离差与平方和累加，随后写入 `8 KB` 单精度共享内存缓冲；由于全部分片共用同一锚点，块内跨线程束汇总与跨分片汇总全部退化为纯粹的双精度加法，彻底省掉传统 Chan 分块合并中的数十次慢速双精度除法，并消除默认编译模式下的寄存器溢出。
- **按列瓦片尾块双线程束并行收尾**：每个列瓦片的最后一个完成块通过 `atomicAdd` 自检触发收尾，由两个半块并行累加全部批次分片，在双精度下算出最终均值的高低单精度分量 `(mean_hi, mean_lo)` 与融合缩放系数 `gamma * rsqrt(var + eps)` 存入紧凑静态缓冲，省去独立的中间汇总核函数与显存清零。
- **逆序行遍历二级缓存复用与参数常驻寄存器流式写出**：在 `C = 512` 主路径的第二趟写出核函数中，线程束里的 32 个线程先把各自负责的 4 组 `(mean_hi, mean_lo, scale, beta)` 向量一次性装入寄存器常驻；随后按行号从 `N - 1` 倒序向 `0` 遍历（直接命中第一趟刚留在 `4 MiB` 二级缓存中的约 `3.8 MiB` 尾部输入数据），算完 `fmaf((x - mean_hi) - mean_lo, scale, beta)` 后通过带流式缓存提示（cache-streaming hint）的向量存储指令 `st.global.cs.v4.f32` 按 16 字节宽度写回 `output`，避免写出流量冲刷二级缓存中的待读输入。

```cuda
// 倒序遍历行号直接复用统计趟留在二级缓存中的尾部输入，并以流式指令写回
for (int r = n - 1 - global_warp; r >= 0; r -= total_warps) {
    const size_t row_base = (static_cast<size_t>(r) << 7) + lane;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float4 xv = __ldg(&in4[row_base + k * 32]);
        float4 yv;
        yv.x = fmaf((xv.x - mh_reg[k].x) - ml_reg[k].x, s_reg[k].x, b_reg[k].x);
        yv.y = fmaf((xv.y - mh_reg[k].y) - ml_reg[k].y, s_reg[k].y, b_reg[k].y);
        yv.z = fmaf((xv.z - mh_reg[k].z) - ml_reg[k].z, s_reg[k].z, b_reg[k].z);
        yv.w = fmaf((xv.w - mh_reg[k].w) - ml_reg[k].w, s_reg[k].w, b_reg[k].w);
        store_cs_f4(&out4[row_base + k * 32], yv);
    }
}
```

在官方性能测试规模 `N = 5,000, C = 512` 下（每次计时前刷空二级缓存，取 20 轮中位数），Tesla T4 单块单通道基线版耗时 `0.425 ms`，共享锚点逆序二级缓存复用优化版降至 **`0.115 ms`**（提速 **`3.69x`**，较上一版再提速 **`1.53x`**）；提交 LeetGPU 官方 Tesla T4 实测耗时 **`0.18 ms`**，位列 **第 94.8 百分位**。

完整代码：[单块单通道两遍基线](../../solutions/normalization/batch-normalization-baseline.cu) · [共享锚点逆序二级缓存复用优化版](../../solutions/normalization/batch-normalization-opt.cu)
