#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

constexpr int kTile = 16;

__global__ void int4_woq_matmul_baseline_kernel(const __half* __restrict__ x,
                                                const uint8_t* __restrict__ w_q,
                                                const __half* __restrict__ scales,
                                                __half* __restrict__ y,
                                                int M,
                                                int N,
                                                int K,
                                                int group_size) {
    const int row = blockIdx.y * kTile + threadIdx.y;
    const int col = blockIdx.x * kTile + threadIdx.x;
    if (row >= M || col >= N) {
        return;
    }

    const int half_k = K >> 1;
    const int num_groups = K / group_size;
    const __half* x_row = x + static_cast<size_t>(row) * K;
    const uint8_t* w_row = w_q + static_cast<size_t>(col) * half_k;
    const __half* s_row = scales + static_cast<size_t>(col) * num_groups;

    float acc = 0.0f;
    for (int k = 0; k < K; k += 2) {
        const uint8_t packed = w_row[k >> 1];
        const int w0 = static_cast<int>(packed >> 4) - 8;
        const int w1 = static_cast<int>(packed & 0x0F) - 8;
        const float scale = __half2float(s_row[k / group_size]);

        const float d0 = static_cast<float>(w0) * scale;
        const float d1 = static_cast<float>(w1) * scale;
        acc = fmaf(__half2float(x_row[k]), d0, acc);
        acc = fmaf(__half2float(x_row[k + 1]), d1, acc);
    }

    y[static_cast<size_t>(row) * N + col] = __float2half(acc);
}

}  // namespace

// x, w_q, scales, y are device pointers
extern "C" void solve(const __half* x,
                      const uint8_t* w_q,
                      const __half* scales,
                      __half* y,
                      int M,
                      int N,
                      int K,
                      int group_size) {
    dim3 block(kTile, kTile);
    dim3 grid((N + kTile - 1) / kTile, (M + kTile - 1) / kTile);
    int4_woq_matmul_baseline_kernel<<<grid, block>>>(x, w_q, scales, y, M, N, K, group_size);
}
