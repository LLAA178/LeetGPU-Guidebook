#include <cuda_runtime.h>
#include <cstddef>

namespace {

constexpr int kTile = 16;

__global__ void moe_wgrad_baseline_kernel(const float* __restrict__ X,
                                          const float* __restrict__ dY,
                                          const int* __restrict__ group_offsets,
                                          float* __restrict__ dW,
                                          int G,
                                          int K,
                                          int N) {
    __shared__ float sX[kTile][kTile];
    __shared__ float sY[kTile][kTile];

    const int g = static_cast<int>(blockIdx.z);
    if (g >= G) return;

    const int k = static_cast<int>(blockIdx.y) * kTile + static_cast<int>(threadIdx.y);
    const int n = static_cast<int>(blockIdx.x) * kTile + static_cast<int>(threadIdx.x);

    const int m_start = group_offsets[g];
    const int m_end = group_offsets[g + 1];

    float acc = 0.0f;
    for (int m0 = m_start; m0 < m_end; m0 += kTile) {
        const int xm = m0 + static_cast<int>(threadIdx.x);
        const int ym = m0 + static_cast<int>(threadIdx.y);

        sX[threadIdx.y][threadIdx.x] =
            (xm < m_end && k < K) ? X[static_cast<size_t>(xm) * K + k] : 0.0f;
        sY[threadIdx.y][threadIdx.x] =
            (ym < m_end && n < N) ? dY[static_cast<size_t>(ym) * N + n] : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int mm = 0; mm < kTile; ++mm) {
            acc = fmaf(sX[threadIdx.y][mm], sY[mm][threadIdx.x], acc);
        }
        __syncthreads();
    }

    if (k < K && n < N) {
        dW[(static_cast<size_t>(g) * K + k) * N + n] = acc;
    }
}

}  // namespace

// X, dY, group_offsets, dW are device pointers
extern "C" void solve(const float* X, const float* dY, const int* group_offsets, float* dW, int G,
                      int M_total, int K, int N) {
    (void)M_total;
    if (G <= 0 || K <= 0 || N <= 0) {
        return;
    }

    const dim3 block(kTile, kTile);
    const dim3 grid(static_cast<unsigned int>((N + kTile - 1) / kTile),
                    static_cast<unsigned int>((K + kTile - 1) / kTile),
                    static_cast<unsigned int>(G));
    moe_wgrad_baseline_kernel<<<grid, block>>>(X, dY, group_offsets, dW, G, K, N);
}
