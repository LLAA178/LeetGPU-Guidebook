# [1D Convolution](https://leetgpu.com/challenges/1d-convolution)

## 原题解

> 基础版
```cuda
#include <cuda_runtime.h>
__global__ void convolution_1d_kernel(const float* input, const float* kernel, float* output,
                                      int input_size, int kernel_size) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if(idx >= input_size - kernel_size + 1) return;
    float temp = 0.0f;
    #pragma unroll
    for(int i = 0; i < kernel_size; i++){
        float tempI = input[idx + i];
        float tempK = kernel[i];
        temp += tempI * tempK;
    }
    output[idx] = temp;
}

// input, kernel, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, const float* kernel, float* output, int input_size, int kernel_size) {
    int output_size = input_size - kernel_size + 1;
    int threadsPerBlock = 256;
    int blocksPerGrid = (output_size + threadsPerBlock - 1) / threadsPerBlock;

    convolution_1d_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, kernel, output, input_size, kernel_size);
    //cudaDeviceSynchronize();
}
```
0.82399 ms 62.5th percentile (B200)

1维卷积。理解很难，动手写却很简单。

> 向量化
```cuda
#include <cuda_runtime.h>
__global__ void convolution_1d_kernel(const float* input, const float* kernel, float* output,
                                      int input_size, int kernel_size) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if(idx >= input_size - kernel_size + 1) return;
    float temp = 0.0f;
    #pragma unroll
    for(int i = 0; i < kernel_size / 4; i++){
        int p = i * 4;
        float4 tempI = make_float4(input[idx + p], input[idx + p + 1], input[idx + p + 2], input[idx + p + 3]);
        float4 tempK = make_float4(kernel[p], kernel[p + 1], kernel[p + 2], kernel[p + 3]);
        temp += tempI.x * tempK.x + tempI.y * tempK.y + tempI.z * tempK.z + tempI.w * tempK.w ;
    }
    for(int i = kernel_size & ~3; i < kernel_size; i++ ){
        float tempI = input[idx + i];
        float tempK = kernel[i];
        temp += tempI * tempK;
    }
    output[idx] = temp;
}

// input, kernel, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, const float* kernel, float* output, int input_size, int kernel_size) {
    int output_size = input_size - kernel_size + 1;
    int threadsPerBlock = 1024;
    int blocksPerGrid = (output_size + threadsPerBlock - 1) / threadsPerBlock;

    convolution_1d_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, kernel, output, input_size, kernel_size);
    //cudaDeviceSynchronize();
}
```
0.73152 ms 80.0th percentile (B200)

这个向量化的独特处是，在单个线程的循环内做向量化而不是用更少线程数。

> 共享内存
```cuda
#include <cuda_runtime.h>

__global__ void conv1d_shared_kernel(
    const float* __restrict__ input,
    const float* __restrict__ kernel,
    float* __restrict__ output,
    int input_size, int kernel_size)
{
    const int out_size = input_size - kernel_size + 1;
    const int out_start = blockIdx.x * blockDim.x;                  // 本 block 负责的输出起点（全局）
    const int out_end   = min(out_start + blockDim.x, out_size);    // 本 block 负责的输出终点（开区间）

    // 共享内存布局：[ 输入切片 (blockDim.x + K - 1) | kernel (K) ]
    extern __shared__ float smem[];
    float* s_in = smem;
    float* s_k  = smem + (blockDim.x + kernel_size - 1);

    // 这个 tile 对应的输入起点
    const int tile_in_start = out_start; // valid 卷积时输入对齐输出
    const int tile_in_len   = min(blockDim.x + kernel_size - 1, input_size - tile_in_start);

    // 1) cooperative load: 输入切片 -> shared
    #pragma unroll
    for (int t = threadIdx.x; t < tile_in_len; t += blockDim.x) {
        s_in[t] = input[tile_in_start + t];
    }
    #pragma unroll
    // 2) cooperative load: kernel -> shared
    for (int t = threadIdx.x; t < kernel_size; t += blockDim.x) {
        s_k[t] = kernel[t];
    }
    __syncthreads();

    // 3) 计算本线程的输出（若在有效范围内）
    const int out_idx = out_start + threadIdx.x;
    if (out_idx < out_end) {
        // 在共享内存上做点积：s_in[threadIdx.x + j] * s_k[j]
        float acc = 0.f;

        // 手动 4-步展开（避免 float4 对齐问题，且适用于任意对齐的起点）
        int j = 0;
        #pragma unroll
        for (; j + 3 < kernel_size; j += 4) {
            float a0 = s_in[threadIdx.x + j + 0];
            float a1 = s_in[threadIdx.x + j + 1];
            float a2 = s_in[threadIdx.x + j + 2];
            float a3 = s_in[threadIdx.x + j + 3];
            float b0 = s_k[j + 0];
            float b1 = s_k[j + 1];
            float b2 = s_k[j + 2];
            float b3 = s_k[j + 3];
            acc += a0*b0 + a1*b1 + a2*b2 + a3*b3;
        }
        for (; j < kernel_size; ++j) {
            acc += s_in[threadIdx.x + j] * s_k[j];
        }

        output[out_idx] = acc;
    }
}

// input, kernel, output are device pointers
extern "C" void solve(const float* input, const float* kernel, float* output,
                      int input_size, int kernel_size)
{
    const int out_size = input_size - kernel_size + 1;
    if (out_size <= 0) return;

    const int threadsPerBlock = 1024;
    const int blocksPerGrid   = (out_size + threadsPerBlock - 1) / threadsPerBlock;

    // 共享内存大小 = 输入切片 + kernel
    const size_t shmem_bytes =
        (threadsPerBlock + kernel_size - 1 + kernel_size) * sizeof(float);

    conv1d_shared_kernel<<<std::min(148*22,blocksPerGrid), threadsPerBlock, shmem_bytes>>>(
        input, kernel, output, input_size, kernel_size);

}
```
0.68818 ms 88.4th percentile (B200)

把当前block输入和kernel都加载进共享内存，减少全局内存访问。

> 多级访存
```cuda
#include <cuda_runtime.h>
#include <stdint.h>

#define BLOCK_THREADS 256
#define THREAD_OUT    8
#define MAX_K         4096

__constant__ float ck[MAX_K];

template<int BYTES>
__device__ __forceinline__ void cp_async_smem_gmem(void* smem_dst, const void* gmem_src) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst)); // 32-bit shared addr
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], %2;\n" ::
        "r"(saddr), "l"(gmem_src), "n"(BYTES)
    );
}

__global__ void conv1d_bk_cpasync_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int input_size, int kernel_size)
{
    const int out_size = input_size - kernel_size + 1;
    if (out_size <= 0) return;

    const int out_per_blk = BLOCK_THREADS * THREAD_OUT;
    const int out_blk_beg = blockIdx.x * out_per_blk;
    if (out_blk_beg >= out_size) return;

    // tile 输入覆盖 [out_blk_beg, out_blk_beg + out_per_blk + K - 1)
    const int tile_in_start = out_blk_beg;
    const int stage_elems   = out_per_blk + kernel_size - 1;
    const int tile_in_len   = max(0, min(stage_elems, input_size - tile_in_start));

    extern __shared__ float smem[];
    float* s_in = smem;

    // ===== 全覆盖装载：float4 协同 + 尾部标量 =====
    const int vec_elems  = (tile_in_len & ~3);     // 4 对齐部分
    const int vec_chunks = (vec_elems >> 2);       // float4 个数

    // 关键修复：所有线程覆盖所有 chunk（不再按 warp 残缺分段）
    for (int i = threadIdx.x; i < vec_chunks; i += BLOCK_THREADS) {
        const char* gptr = reinterpret_cast<const char*>(input + tile_in_start) + i * 16;
        char*       sptr = reinterpret_cast<char*>(s_in)                               + i * 16;
        cp_async_smem_gmem<16>(sptr, gptr);
    }
    asm volatile("cp.async.commit_group;\n"::);
    asm volatile("cp.async.wait_group 0;\n"::);

    // 剩余 <4 元素用标量补齐
    for (int t = vec_elems + threadIdx.x; t < tile_in_len; t += BLOCK_THREADS) {
        s_in[t] = input[tile_in_start + t];
    }
    __syncthreads();

    // ===== 计算：每线程 8 输出 =====
    const int tlocal  = threadIdx.x * THREAD_OUT;
    const int out_g0  = out_blk_beg + tlocal;
    const int n_valid = max(0, min(THREAD_OUT, out_size - out_g0));
    if (n_valid <= 0) return;

    float acc[THREAD_OUT] = {0};

    int j = 0;
    for (; j + 3 < kernel_size; j += 4) {
        float k0 = ck[j+0], k1 = ck[j+1], k2 = ck[j+2], k3 = ck[j+3];
        #pragma unroll
        for (int o = 0; o < THREAD_OUT; ++o) {
            float a0 = s_in[tlocal + o + j + 0];
            float a1 = s_in[tlocal + o + j + 1];
            float a2 = s_in[tlocal + o + j + 2];
            float a3 = s_in[tlocal + o + j + 3];
            acc[o] += a0*k0 + a1*k1 + a2*k2 + a3*k3;  // 让编译器自由做 FMA/ILP
        }
    }
    for (; j < kernel_size; ++j) {
        float kj = ck[j];
        #pragma unroll
        for (int o = 0; o < THREAD_OUT; ++o) {
            acc[o] += s_in[tlocal + o + j] * kj;
        }
    }

    #pragma unroll
    for (int o = 0; o < THREAD_OUT; ++o) {
        if (o < n_valid) output[out_g0 + o] = acc[o];
    }
}

extern "C" void solve(const float* __restrict__ input,
                      const float* __restrict__ kernel,
                      float* __restrict__ output,
                      int input_size, int kernel_size)
{
    const int out_size = input_size - kernel_size + 1;
    if (out_size <= 0) return;

    // kernel 放常量内存（D2D）
    cudaMemcpyToSymbol(ck, kernel, kernel_size * sizeof(float), 0, cudaMemcpyDeviceToDevice);

    const int out_per_blk = BLOCK_THREADS * THREAD_OUT;
    dim3 block(BLOCK_THREADS);
    dim3 grid((out_size + out_per_blk - 1) / out_per_blk);

    // 只用一份 tile 的 shared（无流水，简单稳）
    size_t shmem_bytes = (size_t)(out_per_blk + kernel_size - 1) * sizeof(float);

    conv1d_bk_cpasync_kernel<<<grid, block, shmem_bytes>>>(input, output, input_size, kernel_size);
}
```
0.27392 ms 94.4th percentile (B200)

- 常量显存，命中常量缓存并走广播时，延迟大致在 ~10–20 个周期（SM 级别）量级，且一次取数供一整个 warp，等效到“每线程”近似可忽略。
- cp.async.cg.shared.global 中的 .cg 表示 cache global，只走 L2，不经过 L1。适合大块数据搬运（避免 L1 污染）。
- 每个输入元素平均会被重复用 ~K 次。把它放到 shared 后，这些重复访问都变成了 SMEM 命中（单周期、超高带宽），极大降低了 DRAM/L2 读流量。

## 优化版

*环境: CUDA*

给定长度为 `input_size` 的一维输入信号 `input` 与长度为 `kernel_size` 的卷积核 `kernel`，计算无填充的有效一维互相关（valid 1D cross-correlation）：仅在卷积核与输入完全重合的窗口上逐项相乘求和，生成长度为 `output_size = input_size - kernel_size + 1` 的输出数组 `output`。

用官方示例 1 走一遍窗口滑动过程：输入 `input = [1, 2, 3, 4, 5]`（`input_size = 5`），卷积核 `kernel = [1, 0, -1]`（`kernel_size = 3`），有效输出长度为 `5 - 3 + 1 = 3`：
- `output[0] = 1 × 1 + 2 × 0 + 3 × (-1) = -2`
- `output[1] = 2 × 1 + 3 × 0 + 4 × (-1) = -2`
- `output[2] = 3 × 1 + 4 × 0 + 5 × (-1) = -2`

最终输出为 `[-2, -2, -2]`。

> baseline

基线版让每个线程独立负责一个输出位置 `i`，直接从全局显存顺序读取 `input[i + j]` 与 `kernel[j]` 完成 `kernel_size` 次融合乘加（`fmaf`）：

```cuda
__global__ __launch_bounds__(256) void conv1d_valid_baseline_kernel(
    const float* __restrict__ input,
    const float* __restrict__ kernel,
    float* __restrict__ output,
    int output_size,
    int kernel_size) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i >= output_size) return;

    float sum = 0.0f;
    const float* in_ptr = input + i;
    for (int j = 0; j < kernel_size; ++j) {
        sum = fmaf(in_ptr[j], kernel[j], sum);
    }
    output[i] = sum;
}
```

> optimized：片上双缓冲 `LDS.128` 零冲突滑动窗口 + 16 路寄存器累加

在官方性能评测规模 `input_size = 1,500,000, kernel_size = 2,047`（有效输出 `1,497,954`）下，总浮点运算量高达 `2 × 1,497,954 × 2,047 ≈ 6.13 GFLOP`，而输入与输出总数据量仅有 `12 MB`，算术强度超过 `510 FLOP/Byte`。基线版每算一个输出都要穿透高速缓存发起 `4,094` 次标量访存指令，片上缓存端口与指令发射吞吐远早于浮点单元饱和。

优化版用单次核函数启动将算力推向硬件单精度峰值：
- **零主机拷贝开销的片上卷积核与光环加载**：省去主机端 `cudaMemcpyToSymbol` 驱动同步开销，每个 `256` 线程块在入口处利用只读缓存宽指令 `__ldg`（`float4`）协作把卷积核装入片上共享内存 `s_k4[512]`（`8.0 KiB`），并向上补零对齐到 4 的倍数（`2047 -> 2048`），同时把当前块所需的 `4,096 + 2,048 = 6,144` 个输入与光环边界（halo）元素装入 `s_in4[1536]`（`24.0 KiB`，单块静态共享内存合计 `32.0 KiB`），消除内层循环的全部尾部判断分支。
- **跨线程束步长对齐的无冲突 `LDS.128` 滑动窗口**：每个线程负责 `4` 组间隔 `1,024` 的 `float4` 输出（共 `16` 个输出累加器）。在内层每推进 4 个卷积核抽头时，全线程束广播读取 1 个 `s_k4[kv_idx]`，再由相邻线程按步长 1 连续读取 `s_in4[g * 256 + tid + kv_idx + 1]`，天然错开全部 32 个共享内存存储体（bank），用 1 次无冲突 `LDS.128` 片上宽读取喂饱 `16` 条单精度融合乘加指令（`64` 条 `fmaf` 仅需 `5` 条片上读取）：

```cuda
// 每步广播 4 个卷积核权重，对每组 4 路输出仅补读 1 个无存储体冲突的 float4 输入
const float4 kv = s_k4[kv_idx];
#pragma unroll
for (int g = 0; g < kGroups; ++g) {
    const float4 v1 = s_in4[g * kBlockThreads + tid + kv_idx + 1];
    acc[g][0] = fmaf(v0[g].x, kv.x, fmaf(v0[g].y, kv.y, fmaf(v0[g].z, kv.z, fmaf(v0[g].w, kv.w, acc[g][0]))));
    acc[g][1] = fmaf(v0[g].y, kv.x, fmaf(v0[g].z, kv.y, fmaf(v0[g].w, kv.z, fmaf(v1.x,    kv.w, acc[g][1]))));
    acc[g][2] = fmaf(v0[g].z, kv.x, fmaf(v0[g].w, kv.y, fmaf(v1.x,    kv.z, fmaf(v1.y,    kv.w, acc[g][2]))));
    acc[g][3] = fmaf(v0[g].w, kv.x, fmaf(v1.x,    kv.y, fmaf(v1.y,    kv.z, fmaf(v1.z,    kv.w, acc[g][3]))));
    v0[g] = v1;
}
```

- **直连流式提示向量写回与自适应分档**：由于每个线程的 `acc[g][0..3]` 本身就对应连续 4 个输出元素且线程间步长恰为 `16` 字节，无需二次共享内存中转或块同步，直接通过带缓存流式提示（cache-streaming hint）的 16 字节向量存储指令 `st.global.cs.v4.f32` 合并写回全局显存；小尺寸输入自动切至单组 `1,024` 输出块以铺满全部计算单元，超大卷积核（`> 2,048`）则通过分段共享内存循环兜底。

在官方评测规模 `input_size = 1,500,000, kernel_size = 2,047` 下（每次计时前刷空 L2 缓存，取 15 轮中位数）：标量直读基线耗时 `7.40 ms`，`LDS.128` 寄存器滑窗优化版降至 **`1.11 ms`**（提速 **`6.68x`**，有效单精度计算吞吐达 **`5.54 TFLOPS`**）；在 LeetGPU 官方 Tesla T4 评测中取得 **`0.97 ms`（第 `99.3` 百分位）**。

完整代码：[标量直读基线](../../solutions/convolution/1d-convolution-baseline.cu) · [`LDS.128` 零冲突滑窗优化](../../solutions/convolution/1d-convolution-opt.cu)
