#include <cuda_runtime.h>
#include <cstddef>

namespace {

__global__ void rope_baseline_kernel(const float* __restrict__ Q,
                                     const float* __restrict__ cos,
                                     const float* __restrict__ sin,
                                     float* __restrict__ output,
                                     int M,
                                     int D) {
    const int half = D >> 1;
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(D);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    const int col = static_cast<int>(idx % static_cast<size_t>(D));
    const size_t row_base = idx - static_cast<size_t>(col);
    const float q_val = Q[idx];
    const float rot_val = (col < half) ? -Q[row_base + col + half] : Q[row_base + col - half];
    output[idx] = fmaf(q_val, cos[idx], rot_val * sin[idx]);
}

}  // namespace

// Q, cos, sin, output are device pointers
extern "C" void solve(float* Q, float* cos, float* sin, float* output, int M, int D) {
    if (M <= 0 || D <= 0) {
        return;
    }
    constexpr unsigned int kThreads = 256;
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(D);
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    rope_baseline_kernel<<<blocks, kThreads>>>(Q, cos, sin, output, M, D);
}
