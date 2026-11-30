#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace {

constexpr int kTile = 16;
constexpr int kBlockSize = 128;

__device__ __forceinline__ float decode_e4m3_f32(uint8_t b) {
    const uint16_t sign = static_cast<uint16_t>(b & 0x80u) << 8;
    const uint32_t em = b & 0x7fu;
    uint16_t hbits;
    if (em == 0x7fu) {
        hbits = 0x7e00u;
    } else if (em >= 8u) {
        hbits = sign | static_cast<uint16_t>((em << 7) + 0x2000u);
    } else {
        const uint16_t sub = static_cast<uint16_t>(
            ((0x232221201e1c1800ULL >> (em * 8u)) & 0xffULL) << 8);
        hbits = sign | sub;
    }
    __half h;
    *reinterpret_cast<uint16_t*>(&h) = hbits;
    return __half2float(h);
}

__global__ void fp8_block_gemm_baseline_kernel(const uint8_t* __restrict__ x_q,
                                               const float* __restrict__ x_scales,
                                               const uint8_t* __restrict__ w_q,
                                               const float* __restrict__ w_scales,
                                               __half* __restrict__ y,
                                               int M,
                                               int N,
                                               int K) {
    __shared__ float sA[kTile][kTile];
    __shared__ float sB[kTile][kTile];

    const int row = static_cast<int>(blockIdx.y) * kTile + static_cast<int>(threadIdx.y);
    const int col = static_cast<int>(blockIdx.x) * kTile + static_cast<int>(threadIdx.x);
    const int scale_cols = K / kBlockSize;

    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += kTile) {
        const int ak = k0 + static_cast<int>(threadIdx.x);
        const int bk = k0 + static_cast<int>(threadIdx.y);

        float av = 0.0f;
        if (row < M && ak < K) {
            av = decode_e4m3_f32(x_q[static_cast<size_t>(row) * K + ak]) *
                 x_scales[static_cast<size_t>(row) * scale_cols + (ak / kBlockSize)];
        }
        float bv = 0.0f;
        if (col < N && bk < K) {
            bv = decode_e4m3_f32(w_q[static_cast<size_t>(col) * K + bk]) *
                 w_scales[static_cast<size_t>(col) * scale_cols + (bk / kBlockSize)];
        }
        sA[threadIdx.y][threadIdx.x] = av;
        sB[threadIdx.y][threadIdx.x] = bv;
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < kTile; ++kk) {
            acc = fmaf(sA[threadIdx.y][kk], sB[kk][threadIdx.x], acc);
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        y[static_cast<size_t>(row) * N + col] = __float2half_rn(acc);
    }
}

}  // namespace

// x_q, x_scales, w_q, w_scales, y are device pointers
extern "C" void solve(const uint8_t* x_q, const float* x_scales, const uint8_t* w_q,
                      const float* w_scales, __half* y, int M, int N, int K) {
    if (M <= 0 || N <= 0 || K <= 0) {
        return;
    }

    const dim3 block(kTile, kTile);
    const dim3 grid(static_cast<unsigned int>((N + kTile - 1) / kTile),
                    static_cast<unsigned int>((M + kTile - 1) / kTile));
    fp8_block_gemm_baseline_kernel<<<grid, block>>>(x_q, x_scales, w_q, w_scales, y, M, N, K);
}
