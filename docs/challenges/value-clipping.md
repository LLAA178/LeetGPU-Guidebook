# [Value Clipping](https://leetgpu.com/challenges/value-clipping)

*环境: CUDA*

将每个浮点数限制在 `[lo, hi]` 内。两个版本都只启动一个 kernel，相邻线程连续读写。

> baseline

```CUDA
#include <cuda_runtime.h>

__global__ void clip_kernel(const float* input, float* output, float lo, float hi, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float value = input[i];
    output[i] = value > hi ? hi : (value < lo ? lo : value);
}

extern "C" void solve(const float* input, float* output, float lo, float hi, int n) {
    clip_kernel<<<(n + 255) / 256, 256>>>(input, output, lo, hi, n);
}
```
0.03 ms 74.1th percentile (A100)

每个线程处理一个元素，每个 block 使用 256 个线程。

> optimized

```CUDA
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
constexpr int kThreads = 128;

__global__ void clip_pairs(const float2* input, float2* output, float lo, float hi, int pairs) {
    int i = blockIdx.x * kThreads + threadIdx.x;
    if (i >= pairs) return;
    float2 a = input[i];
    output[i] = make_float2(fminf(hi, fmaxf(lo, a.x)), fminf(hi, fmaxf(lo, a.y)));
}

__global__ void clip_scalar(const float* input, float* output, float lo, float hi, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) output[i] = fminf(hi, fmaxf(lo, input[i]));
}
}  // namespace

extern "C" void solve(const float* input, float* output, float lo, float hi, int N) {
    if (N <= 0) return;
    uintptr_t addresses = reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(output);
    if (N % 2 == 0 && addresses % alignof(float2) == 0) {
        int pairs = N / 2;
        clip_pairs<<<(pairs + kThreads - 1) / kThreads, kThreads>>>(
            reinterpret_cast<const float2*>(input), reinterpret_cast<float2*>(output), lo, hi, pairs);
    } else {
        clip_scalar<<<(N + kThreads - 1) / kThreads, kThreads>>>(input, output, lo, hi, N);
    }
}
```

0.02 ms 92.4th percentile (A100)

当长度为偶数且输入、输出地址均按 8 字节对齐时，每个线程用一次 `float2` 加载和一次存储处理两个元素。一个 warp 连续覆盖 64 个浮点数；相同数据量只需一半的线程执行索引计算和边界判断。每个 block 使用 128 个线程，仍覆盖 256 个元素。读写字节总量相同，实际收益取决于机型和启动开销。奇数长度或地址未对齐时走标量路径。
