#include <cuda_runtime.h>
#include <math.h>

namespace {

constexpr int kThreads = 256;

__global__ __launch_bounds__(kThreads) void sigmoid_baseline_kernel(
    const float* __restrict__ X,
    float* __restrict__ Y,
    int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        Y[idx] = 1.0f / (1.0f + expf(-X[idx]));
    }
}

}  // namespace

// X, Y are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* X, float* Y, int N) {
    if (N <= 0) return;
    const int blocks = (N + kThreads - 1) / kThreads;
    sigmoid_baseline_kernel<<<blocks, kThreads>>>(X, Y, N);
}
