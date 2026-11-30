#include <cuda_runtime.h>
#include <cmath>

namespace {

constexpr int kThreads = 256;

__global__ __launch_bounds__(kThreads) void silu_baseline_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int n) {
    const int idx = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
    if (idx >= n) {
        return;
    }

    const float x = input[idx];
    output[idx] = x / (1.0f + expf(-x));
}

}  // namespace

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N) {
    if (N <= 0) {
        return;
    }

    const unsigned blocks = static_cast<unsigned>((N + kThreads - 1) / kThreads);
    silu_baseline_kernel<<<blocks, kThreads>>>(input, output, N);
}
