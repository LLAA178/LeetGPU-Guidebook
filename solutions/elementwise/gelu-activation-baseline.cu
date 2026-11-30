#include <cuda_runtime.h>
#include <math.h>

namespace {

constexpr int kThreads = 256;
constexpr float kInvSqrt2 = 0.7071067811865475244f;

__global__ __launch_bounds__(kThreads) void gelu_baseline_kernel(
    const float* __restrict__ X,
    float* __restrict__ Y,
    int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        const float x = X[idx];
        Y[idx] = 0.5f * x * (1.0f + erff(x * kInvSqrt2));
    }
}

}  // namespace

// X, Y are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* X, float* Y, int N) {
    if (N <= 0) return;
    const int blocks = (N + kThreads - 1) / kThreads;
    gelu_baseline_kernel<<<blocks, kThreads>>>(X, Y, N);
}
