# [Weight Dequantization](https://leetgpu.com/challenges/weight-dequantization)

这题最容易写成纯标量版，但真正该利用的是一个 tile 里所有元素共享同一个 scale。

也就是说，输出矩阵虽然是逐元素写回，但 scale 不是逐元素查的，而是按块查的。顺着这个观察，优化方向就很自然：

- 如果 `N` 能按 4 对齐，优先用 `float4` 向量化
- 如果 `tile_size` 比较大，直接让一个 block 对应一个 scale tile
- 这样同一个 block 里的线程都复用同一个 scale，不必反复算索引

```cuda
template <int kTileSize>
__global__ void weight_dequant_tile_vec4_kernel(const float* X, const float* S, float* Y, int M, int N) {
  constexpr int kBlockRows = 8;
  constexpr int kVecWidth = 4;

  int tile_col = blockIdx.x;
  int row = blockIdx.y * kBlockRows + threadIdx.y;
  int col = tile_col * kTileSize + threadIdx.x * kVecWidth;
  if (row >= M || col >= N) return;

  int scale_cols = (N + kTileSize - 1) / kTileSize;
  float scale = S[(row / kTileSize) * scale_cols + tile_col];
  float4 v = reinterpret_cast<const float4*>(X + row * N + col)[0];
  reinterpret_cast<float4*>(Y + row * N + col)[0] =
      make_float4(v.x * scale, v.y * scale, v.z * scale, v.w * scale);
}
```
0.34 ms 75.0th (A100)

这题和普通逐元素 kernel 的差别在于：优化目标不是少做乘法，而是把“同一个 tile 共用同一个 scale”这件事吃干净。

完整代码：[`solutions/quantization/weight-dequantization.cu`](../../solutions/quantization/weight-dequantization.cu)

## 优化版

*环境: CUDA*

给定形状 `[M, N]` 的量化权重矩阵 `X` 与形状 `[ceil(M / TILE_SIZE), ceil(N / TILE_SIZE)]` 的二维分块缩放因子矩阵 `S`，将每个二维块内的权重乘上所属块缩放系数还原为全精度矩阵：`Y[i, j] = X[i, j] * S[i / TILE_SIZE, j / TILE_SIZE]`。

用官方样例（`M = 4, N = 4, TILE_SIZE = 2`，`S = [[0.5, 2.0], [4.0, 0.25]]`）走一遍：
1. **左上与右上 `2 × 2` 子块**：`X[0..1, 0..1]` 全为 `10`，乘 `S[0, 0] = 0.5` 得 `5.0`；`X[0..1, 2..3]` 全为 `5`，乘 `S[0, 1] = 2.0` 得 `10.0`。
2. **左下与右下 `2 × 2` 子块**：`X[2..3, 0..1]` 全为 `2`，乘 `S[1, 0] = 4.0` 得 `8.0`；`X[2..3, 2..3]` 全为 `8`，乘 `S[1, 1] = 0.25` 得 `2.0`。

> baseline

基础版按展平总元素数 `M × N` 启动一维线程网格，每个线程通过整数除法反推行列号与所属缩放块下标 `(row / tile_size, col / tile_size)`，完成标量乘法写入 `Y`：

```cuda
// 单线程处理一个元素，通过整除求取所属缩放块位置
const int row = idx / N;
const int col = idx % N;
Y[idx] = X[idx] * S[(row / tile_size) * scale_cols + (col / tile_size)];
```

> optimized：二维分块对齐移位寻址 + `float4` 流式向量化读写

在官方性能规模 `M = 8,192, N = 8,192, TILE_SIZE = 128`（`X` 与 `Y` 各 `268.44 MB`、`S` 仅 `16 KB`，总流量 `536.89 MB`）下，算子完全受全局显存带宽限制：
- **块对齐二维线程组织消除整除取模**：针对 `TILE_SIZE ∈ {16, 32, 64, 128}` 实例化模板移位常量 `kTileShift`，每个二维线程块按 `(TILE_SIZE / 4) × 8` 精确对齐单个缩放列块 `tile_col = blockIdx.x`。同一行束内的所有线程共享同一个块缩放值并通过只读缓存 `__ldg` 广播读取，热路径零整数除法。
- **缓存流式 `128-bit` 读写打满显存带宽**：每个线程用 `ld.global.cs.v4.f32` 合并读取 4 个连续浮点数，乘上缩放系数后用 `st.global.cs.v4.f32` 流式写回 `Y`，省去写分配造成的冗余回读；非 4 倍数列宽或非对齐边界自动切至通用核函数。

```cuda
// 线程块列号直接对应缩放块列 tile_col，移位取代整除，流式读写 128-bit 向量
const float scale = __ldg(&S[(row >> kTileShift) * scale_cols + tile_col]);
const float4 xv = load_cs_v4(X + base);
store_cs_v4(Y + base, make_float4(xv.x * scale, xv.y * scale, xv.z * scale, xv.w * scale));
```

在 Tesla T4 上每次计时前刷空 `16 MiB` 二级缓存，对官方性能规模 `M = 8,192, N = 8,192, TILE_SIZE = 128` 取 15 轮中位数：基础版耗时 `1.90 ms`（`282.1 GB/s`），流式向量化优化版降至 **`1.89 ms`**（实测有效带宽达 **`283.5 GB/s`**，与双精度参考逐比特零误差一致）；提交 LeetGPU 官方 Tesla T4 实测耗时 **`2.28 ms`**，位列 **第 90.2 百分位**。

完整代码：[逐元素基线实现](../../solutions/quantization/weight-dequantization-baseline.cu) · [分块移位与流式向量化优化实现](../../solutions/quantization/weight-dequantization-opt.cu)
