#include <cuda_runtime.h>

namespace {

constexpr int kThreads = 256;

__global__ __launch_bounds__(kThreads) void interleave_baseline_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ output,
    int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        output[2 * idx] = A[idx];
        output[2 * idx + 1] = B[idx];
    }
}

}  // namespace

// A, B, output are device pointers
extern "C" void solve(const float* A, const float* B, float* output, int N) {
    if (N <= 0) {
        return;
    }
    const int blocks = (N + kThreads - 1) / kThreads;
    interleave_baseline_kernel<<<blocks, kThreads>>>(A, B, output, N);
}
