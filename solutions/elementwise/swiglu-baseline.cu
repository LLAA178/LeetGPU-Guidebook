#include <cuda_runtime.h>
#include <cmath>

namespace {

constexpr int kThreads = 256;

__global__ __launch_bounds__(kThreads) void swiglu_baseline_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int half_n) {
    const int idx = blockIdx.x * kThreads + threadIdx.x;
    if (idx >= half_n) {
        return;
    }

    const float x1 = input[idx];
    const float x2 = input[idx + half_n];
    const float silu = x1 / (1.0f + expf(-x1));
    output[idx] = silu * x2;
}

}  // namespace

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N) {
    const int half_n = N >> 1;
    if (half_n <= 0) {
        return;
    }

    const unsigned blocks = static_cast<unsigned>((half_n + kThreads - 1) / kThreads);
    swiglu_baseline_kernel<<<blocks, kThreads>>>(input, output, half_n);
}
