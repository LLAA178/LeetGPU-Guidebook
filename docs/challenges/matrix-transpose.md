# [Matrix Transpose](https://leetgpu.com/challenges/matrix-transpose)

## 原题解

> 基础实现
```cuda
#include <cuda_runtime.h>
#define BLOCK_SIZE 32
__global__ void matrix_transpose_kernel(const float* input, float* output, int rows, int cols) {
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if(r < rows && c < cols)
        output[c * rows + r] = input[r * cols + c];
}

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, float* output, int rows, int cols) {
    dim3 threadsPerBlock(BLOCK_SIZE, BLOCK_SIZE);
    dim3 blocksPerGrid((cols + BLOCK_SIZE - 1) / BLOCK_SIZE,
                       (rows + BLOCK_SIZE - 1) / BLOCK_SIZE);

    matrix_transpose_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, rows, cols);
    cudaDeviceSynchronize();
}
```
0.27386 ms 18.9th percentile (B200)

中规中矩，将输入的行列互换赋值到输出。

> 共享内存基础版
```cuda
#define BLOCK_SIZE 16
__global__ void matrix_transpose_kernel(const float* input, float* output, int rows, int cols) {
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ float tile[BLOCK_SIZE][BLOCK_SIZE];
    if(r < rows && c < cols){
        tile[threadIdx.x][threadIdx.y] = input[r * cols + c];
        output[c * rows + r] = tile[threadIdx.x][threadIdx.y];
    }
}
```
0.18147 ms 35.9th percentile (B200)

仅仅访存时经过共享内存，就有大幅提升。原因是input数组的访存在warp内(threadIdx.x增长方向，即c）是连续的，走共享内存时可以合并。

> 共享内存进阶版
```cuda
#define BLOCK_SIZE 16
__global__ void matrix_transpose_kernel(const float* input, float* output, int rows, int cols) {
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int transR = blockIdx.x * blockDim.x + threadIdx.y;
    int transC = blockIdx.y * blockDim.y + threadIdx.x;
    __shared__ float tile[BLOCK_SIZE][BLOCK_SIZE];
    if(r < rows && c < cols){
        tile[threadIdx.y][threadIdx.x] = input[r * cols + c];
    }
    __syncthreads();
    if(transR < cols && transC < rows){
        output[transR * rows + transC] = tile[threadIdx.x][threadIdx.y];
    }
}
```
0.178 ms 37.7th percentile (B200)

通过将共享内存的坐标转置，使得output访存也变得连续。但是线程之间存在交叉访问，需要做同步。

为什么共享内存可以跨行访问，但是输入输出数组不能呢？
因为共享内存访存效率非常高，和L1缓存相当，约几十个cycles，但input/output属于global显存，每次访问需要上百个cycles，不合并的话效率非常低下。

> 终极版
```cuda
// solution.cu
#include <cuda_runtime.h>
#define TILE_DIM    32
#define BLOCK_ROWS   2

__global__ void transpose_cp_async_kernel(
    const float* __restrict__ input,
          float* __restrict__ output,
    int width, int height)  // width=cols, height=rows
{
    // 消除 bank conflict，多一列
    __shared__ float tile[TILE_DIM][TILE_DIM + 1];

    int xIndex = blockIdx.x * TILE_DIM + threadIdx.x;
    int yIndex = blockIdx.y * TILE_DIM + threadIdx.y;
    const float* srcPtr = input + yIndex * width + xIndex;


    // 普通拷贝
    for (int i = 0; i < TILE_DIM; i += BLOCK_ROWS) {
        int y = yIndex + i;
        if (y < height && xIndex < width)
            tile[threadIdx.y + i][threadIdx.x] =
                input[y * width + xIndex];
    }

    __syncthreads();

    // 写回全局内存，注意转置坐标
    xIndex = blockIdx.y * TILE_DIM + threadIdx.x;
    yIndex = blockIdx.x * TILE_DIM + threadIdx.y;
    for (int i = 0; i < TILE_DIM; i += BLOCK_ROWS) {
        int y = yIndex + i;
        if (y < width && xIndex < height) {
            output[y * height + xIndex] =
                tile[threadIdx.x][threadIdx.y + i];
        }
    }
}

extern "C" void solve(
    const float* input, float* output,
    int rows, int cols)
{
    dim3 threads(TILE_DIM, BLOCK_ROWS);
    dim3 grid((cols + TILE_DIM - 1) / TILE_DIM,
              (rows + TILE_DIM - 1) / TILE_DIM);

    transpose_cp_async_kernel
        <<<grid, threads>>>(input, output, cols, rows);
    //cudaDeviceSynchronize();
}
```
0.06781 ms 98.1th percentile (B200)

<img width="200" height="200" alt="image" src="https://github.com/user-attachments/assets/fb5d3574-3dd2-4d7c-8382-7ddcb9078ef3" />

主要有这几个优化点：
- 共享内存列号+1,让每行物理跨过bank，消除bank conflict
- tile为32正好是warp大小，row为2实现指令并行
- restrict限定符，设定内存不重叠方便编译优化
- 去除了显式的device同步

进一步了解：https://developer.nvidia.com/blog/efficient-matrix-transpose-cuda-cc/

## 优化版

*环境: CUDA*

给定行主序存储的 `rows × cols` 单精度浮点矩阵 `input`，将其转置为 `cols × rows` 的行主序结果矩阵 `output`，满足任意位置 `output[c * rows + r] = input[r * cols + c]`。

用官方示例 1 走一遍坐标映射过程：输入为 `2 × 3` 矩阵 `[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]`，第 `0` 行的三个元素 `(0, 0)=1.0, (0, 1)=2.0, (0, 2)=3.0` 依次落到输出矩阵的第 `0` 列 `(0, 0), (1, 0), (2, 0)`；第 `1` 行的 `4.0, 5.0, 6.0` 落到输出矩阵的第 `1` 列 `(0, 1), (1, 1), (2, 1)`，最终输出 `3 × 2` 矩阵 `[[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]`。

> baseline

基线版采用 `16 × 16` 二维线程块直接完成全局显存读写：同一线程束沿 `c` 维连续读取 `input[r * cols + c]`，但写出 `output[c * rows + r]` 时相邻线程地址跨度高达 `rows × 4` 字节：

```cuda
__global__ __launch_bounds__(256) void matrix_transpose_baseline_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int rows,
    int cols) {
    const int c = static_cast<int>(blockIdx.x) * 16 + static_cast<int>(threadIdx.x);
    const int r = static_cast<int>(blockIdx.y) * 16 + static_cast<int>(threadIdx.y);
    if (r < rows && c < cols) {
        output[static_cast<size_t>(c) * static_cast<size_t>(rows) + r] =
            input[static_cast<size_t>(r) * static_cast<size_t>(cols) + c];
    }
}
```

> optimized：`64 × 64` 向量化寄存器微转置 + 异或无冲突片上交换与二维分块交错调度

在官方性能评测规模 `rows = 7,000, cols = 6,000` 下，单次转置需要搬运读写共 `2 × 42,000,000 × 4 ≈ 336 MB` 显存数据，属于纯粹的显存带宽受限算子。基线版写回 `output` 时相邻线程间隔 `28,000` 字节，每个 32 字节缓存扇区只写 4 字节有效数据，显存写事务放大了 8 倍，同时栅格顺序启动的线程块同时横跨上百兆虚拟地址空间，引发严重的页表缓存（TLB）颠簸与显存分区拥塞。

优化版针对满足 16 字节对齐且维度为 4 倍数的矩阵（完整覆盖 `7,000 × 6,000` 与上限 `8,192 × 8,192`）构建全向量化零冲突流水线，并为任意奇数维度或非对齐指针提供 `32 × 33` 填充共享内存兜底路径：
- **`4 × 4` 寄存器微转置与异或无冲突 `STS.128 / LDS.128`**：每个 `256` 线程块负责 `64 × 64` 数据块（仅占 `16.0 KiB` 静态共享内存）。线程 `(tx, ty)` 先连发 4 条 16 字节合并读取指令 `__ldg`（`float4`）读入 `4 × 4` 子块，直接在寄存器内完成 `4 × 4` 转置，再按异或列索引 `phys_col = tx ^ ty` 写入 `__shared__ float4 s_v4[64][16]`；无需任何冗余填充字节，就让片上宽写（`STS.128`）与同步后的片上宽读（`LDS.128`）在每组 8 线程波前上均匀覆盖全部 32 个共享内存存储体（bank），实现双阶段零存储体冲突：

```cuda
// 寄存器内完成 4x4 转置，并按异或列索引 tx ^ ty 无冲突写入与读出 16 KiB 共享内存
const int s_row = tx * 4;
const int phys_col = tx ^ ty;
s_v4[s_row + 0][phys_col] = make_float4(v0.x, v1.x, v2.x, v3.x);
s_v4[s_row + 1][phys_col] = make_float4(v0.y, v1.y, v2.y, v3.y);
s_v4[s_row + 2][phys_col] = make_float4(v0.z, v1.z, v2.z, v3.z);
s_v4[s_row + 3][phys_col] = make_float4(v0.w, v1.w, v2.w, v3.w);
```

- **边界分块零退化与流式提示宽写出**：由于 `7,000` 与 `6,000` 均为 4 的倍数，即便落在矩阵右边缘与下边缘的残余 `64 × 64` 分块内，每个线程负责的 `4 × 4` 子块也天然整体落于有效边界内或外，全图 100% 走带缓存流式提示（cache-streaming hint）的 16 字节向量存储指令 `st.global.cs.v4.f32`。
- **二维线程块分组交错调度（CTA Swizzling）**：将连续启动的线程块按 `8` 个行分块为一组交错映射 `(bx, by)`，使并发驻留的线程块集中在局部矩形窗口内读写，大幅收敛并发活跃页表跨度并打散 `8,192` 等二次幂步长下的显存控制器热点。

在官方评测规模 `rows = 7,000, cols = 6,000` 下（每次计时前刷空 L2 缓存，取 15 轮中位数）：二维直写基线耗时 `1.52 ms`，异或无冲突向量化转置优化版降至 **`1.39 ms`**（提速 **`1.10x`**，等效读写带宽 **`242.2 GB/s`**）；在 LeetGPU 官方 Tesla T4 评测中取得 **`1.85 ms`（第 `96.0` 百分位）**。

完整代码：[二维直写基线](../../solutions/elementwise/matrix-transpose-baseline.cu) · [`64×64` 异或无冲突向量化转置优化](../../solutions/elementwise/matrix-transpose-opt.cu)
