#include <cuda_runtime.h>
#include <cstddef>

namespace {

constexpr int kBaselineThreads = 256;

__global__ void scatter_add_baseline_kernel(
    const float* __restrict__ src,
    const int* __restrict__ index,
    float* __restrict__ output,
    int N,
    int D) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(N) * static_cast<size_t>(D);
    if (gid >= total) {
        return;
    }

    const int row = static_cast<int>(gid / static_cast<size_t>(D));
    const int col = static_cast<int>(gid % static_cast<size_t>(D));
    const int dst_row = index[row];
    atomicAdd(&output[static_cast<size_t>(dst_row) * static_cast<size_t>(D) + col], src[gid]);
}

}  // namespace

// src, index, output are device pointers
extern "C" void solve(const float* src, const int* index, float* output, int N, int D, int M) {
    if (M <= 0 || D <= 0) {
        return;
    }

    cudaMemsetAsync(output, 0, static_cast<size_t>(M) * static_cast<size_t>(D) * sizeof(float));
    if (N <= 0) {
        return;
    }

    const size_t total = static_cast<size_t>(N) * static_cast<size_t>(D);
    const int blocks = static_cast<int>((total + kBaselineThreads - 1) / kBaselineThreads);
    scatter_add_baseline_kernel<<<blocks, kBaselineThreads>>>(src, index, output, N, D);
}
