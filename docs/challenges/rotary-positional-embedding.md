# [Rotary Positional Embedding](https://leetgpu.com/challenges/rotary-positional-embedding)

RoPE 的核心不是矩阵乘，而是成对变换。

如果直接按元素看，很容易绕进去。先把一行看成两半：

- 每一行拆成前半和后半
- 每个位置只和自己的配对位置交互
- 低半区写 `q_low * cos - q_high * sin`
- 高半区写 `q_high * cos + q_low * sin`

> baseline

最直观的版本是一个 block 处理一个 token。

- 先把这一整行 `Q` 搬进 shared memory
- 每个线程处理这一行的一个维度
- 低半区去读高半区配对值，高半区去读低半区配对值

这样想法最顺，因为“配对元素一定在同一行里”，所以先把整行缓存下来，后面的交叉访问就只是 shared memory 里的读写。

```cuda
__global__ void ropeToken(float* Q, float* cos, float* sin, float* output, int M, int D) {
  int bid = blockIdx.x;
  int tid = threadIdx.x;
  extern __shared__ float token[];
  int offset = bid * D;

  token[tid] = Q[offset + tid];
  __syncthreads();

  output[offset + tid] = token[tid] * cos[offset + tid];
  if (tid >= D / 2) {
    output[offset + tid] += token[tid - D / 2] * sin[offset + tid];
  } else {
    output[offset + tid] -= token[tid + D / 2] * sin[offset + tid];
  }
}

extern "C" void solve(float* Q, float* cos, float* sin, float* output, int M, int D) {
  ropeToken<<<M, D, D * sizeof(float)>>>(Q, cos, sin, output, M, D);
  cudaDeviceSynchronize();
}
```
1.53 ms 9.5th (A100)

这版的关键不是公式，而是先确认“旋转只发生在同一个 token 内部”，所以分块应该先按行切，再在行内找配对维度。

> optimized

再往上走，最自然的并行单位就不是“一个元素”，而是“一个 pair”。这样每个线程直接同时处理一对位置，不需要先把整行搬进 shared memory。`D == 128` 时还可以继续做 `float4` 向量化，一次处理 4 对。

```cuda
__global__ void rope_pairs_kernel(const float* Q,
                                  const float* cos,
                                  const float* sin,
                                  float* output,
                                  int M,
                                  int D) {
  size_t half = D >> 1;
  size_t pair_idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total_pairs = size_t(M) * half;
  if (pair_idx >= total_pairs) return;

  size_t row = pair_idx / half;
  size_t col = pair_idx - row * half;
  size_t base = row * size_t(D) + col;
  size_t high = base + half;

  float q_low = Q[base];
  float q_high = Q[high];
  output[base] = fmaf(q_low, cos[base], -q_high * sin[base]);
  output[high] = fmaf(q_high, cos[high], q_low * sin[high]);
}
```
1.22 ms 97.6th (A100)

`D = 128` 这类固定热路径，可以专门做 `float4` 版本，把前半和后半各按向量读出来再一起写回。

完整代码：[`solutions/transformer/rotary-positional-embedding.cu`](../../solutions/transformer/rotary-positional-embedding.cu)

## 优化版

*环境: CUDA*

对批量查询向量矩阵 `Q`（形状 `[M, D]`，偶数列宽 `D`）施加旋转位置编码（RoPE）：按列对折出前半段 `x1 = Q[:, :D/2]` 与后半段 `x2 = Q[:, D/2:]`，将 `rotate_half(Q) = [-x2, x1]` 与预计算的对折同值余弦表 `cos`、正弦表 `sin`（形状均为 `[M, D]`，每行满足 `cos[m, j + D/2] = cos[m, j]`、`sin[m, j + D/2] = sin[m, j]`）逐元素组合，输出 `output = Q * cos + rotate_half(Q) * sin`。

用官方样例（`M = 2, D = 4`，半宽 `D / 2 = 2`）走一遍：
1. **第 0 行恒等保持**：`Q[0] = [1, 2, 3, 4]`，`cos[0] = [1, 1, 1, 1]`，`sin[0] = [0, 0, 0, 0]`，正弦项全零，输出保持 `[1.0, 2.0, 3.0, 4.0]`。
2. **第 1 行正交旋转**：`Q[1] = [1, 1, 1, 1]`，`rotate_half(Q[1]) = [-1, -1, 1, 1]`，`cos[1]` 全 `0`、`sin[1]` 全 `1`，输出为 `[-1.0, -1.0, 1.0, 1.0]`。

> baseline

基础版按展平元素总数 `M × D` 启动一维线程网格，每个线程负责计算单个输出位置 `(row, col)`：根据 `col < D / 2` 选择配对列 `-Q[row, col + D/2]` 或 `Q[row, col - D/2]`，与对应 `cos`、`sin` 做乘加写回 `output`：

```cuda
// 单线程处理一个输出位置，按前半/后半段读取配对元素
const float q_val = Q[idx];
const float rot_val = (col < half) ? -Q[row_base + col + half] : Q[row_base + col - half];
output[idx] = fmaf(q_val, cos[idx], rot_val * sin[idx]);
```

> optimized：对折对称复数对复用 + `float4` 流式向量化读写

在官方性能规模 `M = 1,048,576, D = 128`（单个矩阵达 `536.87 MB`，逻辑读写总量达 `2.15 GB`）下，算子受限于全局显存带宽：
- **配对同读与对折表减半访存**：同一线程同时承接前半段 `j..j+3` 与后半段 `j + D/2 .. j + D/2 + 3` 共 8 个元素。这样 `Q` 的前后两半在寄存器内一次交叉复用，无需像基础版那样被重复读取；同时利用规范给定的对折等值布局（`j` 与 `j + D/2` 处的 `cos`、`sin` 完全相同），每对向量只需读取前半段的 `cos` 与 `sin` 各一次，将全局总流量从 `2.15 GB` 压降至 `1.61 GB`。
- **缓存流式 `128-bit` 向量读写**：针对 `D = 128` 固化移位寻址（消除整除取模），用 `ld.global.cs.v4.f32` 流式读取输入并用 `st.global.cs.v4.f32` 流式写出 `output`，避免大张量冲刷二级缓存并省去写分配回读；当 `D` 无法被 `8` 整除（如 `D = 2, 6`）或地址未对齐时自动回退至通用配对核函数。

```cuda
// 一次读取 Q 前后两半及单份对折 cos/sin（共 4 个 float4），流式写出前后两段结果
const float4 q_lo = load_cs_v4(Q + base);
const float4 q_hi = load_cs_v4(Q + base + 64u);
const float4 c_v  = load_cs_v4(cos_tab + base);
const float4 s_v  = load_cs_v4(sin_tab + base);
store_cs_v4(output + base,       make_float4(fmaf(q_lo.x, c_v.x, -q_hi.x * s_v.x), ...));
store_cs_v4(output + base + 64u, make_float4(fmaf(q_hi.x, c_v.x,  q_lo.x * s_v.x), ...));
```

在 Tesla T4 上每次计时前刷空 `16 MiB` 二级缓存，对官方性能规模 `M = 1,048,576, D = 128` 取 15 轮中位数：基础版耗时 `7.25 ms`（物理带宽 `222.3 GB/s`），优化版降至 **`5.54 ms`**（物理实测带宽达 **`290.5 GB/s`**，折算四张全尺寸张量的等效吞吐达 **`387.3 GB/s`**，最大绝对误差 `4.77e-7`）；提交 LeetGPU 官方 Tesla T4 实测耗时 **`7.63 ms`**，位列 **第 93.5 百分位**。

完整代码：[逐元素基线实现](../../solutions/transformer/rotary-positional-embedding-baseline.cu) · [对折配对与流式向量化优化实现](../../solutions/transformer/rotary-positional-embedding-opt.cu)
