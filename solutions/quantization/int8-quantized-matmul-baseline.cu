#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace {

constexpr int kTile = 16;

__device__ __forceinline__ int8_t requantize_s32_to_s8(int32_t acc,
                                                       float scale_A,
                                                       float scale_B,
                                                       float scale_C,
                                                       int zero_point_C) {
    float c_f = (static_cast<float>(acc) * scale_A * scale_B) / scale_C;
    int q = __float2int_rn(c_f) + zero_point_C;
    q = (q < -128) ? -128 : ((q > 127) ? 127 : q);
    return static_cast<int8_t>(q);
}

__global__ void int8_matmul_baseline_kernel(const int8_t* __restrict__ A,
                                            const int8_t* __restrict__ B,
                                            int8_t* __restrict__ C,
                                            int M,
                                            int N,
                                            int K,
                                            float scale_A,
                                            float scale_B,
                                            float scale_C,
                                            int zero_point_A,
                                            int zero_point_B,
                                            int zero_point_C) {
    __shared__ int32_t sA[kTile][kTile];
    __shared__ int32_t sB[kTile][kTile];

    const int row = static_cast<int>(blockIdx.y) * kTile + static_cast<int>(threadIdx.y);
    const int col = static_cast<int>(blockIdx.x) * kTile + static_cast<int>(threadIdx.x);

    int32_t acc = 0;
    for (int k0 = 0; k0 < K; k0 += kTile) {
        const int ak = k0 + static_cast<int>(threadIdx.x);
        const int bk = k0 + static_cast<int>(threadIdx.y);

        sA[threadIdx.y][threadIdx.x] =
            (row < M && ak < K)
                ? (static_cast<int32_t>(A[static_cast<size_t>(row) * K + ak]) - zero_point_A)
                : 0;
        sB[threadIdx.y][threadIdx.x] =
            (bk < K && col < N)
                ? (static_cast<int32_t>(B[static_cast<size_t>(bk) * N + col]) - zero_point_B)
                : 0;
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < kTile; ++kk) {
            acc += sA[threadIdx.y][kk] * sB[kk][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        C[static_cast<size_t>(row) * N + col] =
            requantize_s32_to_s8(acc, scale_A, scale_B, scale_C, zero_point_C);
    }
}

}  // namespace

// A, B, C are device pointers
extern "C" void solve(const int8_t* A, const int8_t* B, int8_t* C, int M, int N, int K,
                      float scale_A, float scale_B, float scale_C, int zero_point_A,
                      int zero_point_B, int zero_point_C) {
    if (M <= 0 || N <= 0 || K <= 0) {
        return;
    }

    const dim3 block(kTile, kTile);
    const dim3 grid(static_cast<unsigned int>((N + kTile - 1) / kTile),
                    static_cast<unsigned int>((M + kTile - 1) / kTile));
    int8_matmul_baseline_kernel<<<grid, block>>>(
        A, B, C, M, N, K, scale_A, scale_B, scale_C, zero_point_A, zero_point_B, zero_point_C);
}
