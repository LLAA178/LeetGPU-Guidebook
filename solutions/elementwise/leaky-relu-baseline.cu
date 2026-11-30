#include <cuda_runtime.h>

namespace {

constexpr int kThreads = 256;
constexpr float kAlpha = 0.01f;

__global__ __launch_bounds__(kThreads) void leaky_relu_baseline_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int n) {
    const int idx = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
    if (idx >= n) {
        return;
    }

    const float x = input[idx];
    output[idx] = (x > 0.0f) ? x : (kAlpha * x);
}

}  // namespace

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, float* output, int N) {
    if (N <= 0) {
        return;
    }

    const unsigned blocks = static_cast<unsigned>((N + kThreads - 1) / kThreads);
    leaky_relu_baseline_kernel<<<blocks, kThreads>>>(input, output, N);
}
