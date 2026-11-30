#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace {

constexpr int kTile = 16;

__device__ __forceinline__ float decode_fp4_f32(uint32_t nib) {
    const uint16_t sign = static_cast<uint16_t>(nib & 8u) << 12;
    const uint32_t mag = nib & 7u;
    const uint16_t hbits = sign | static_cast<uint16_t>(
        ((0x464442403e3c3800ULL >> (mag * 8u)) & 0xffULL) << 8);
    __half h;
    *reinterpret_cast<uint16_t*>(&h) = hbits;
    return __half2float(h);
}

__device__ __forceinline__ float decode_e4m3_f32(uint8_t b) {
    const uint16_t sign = static_cast<uint16_t>(b & 0x80u) << 8;
    const uint32_t em = b & 0x7fu;
    uint16_t hbits;
    if (em == 0x7fu) {
        hbits = 0x7e00u;
    } else if (em >= 8u) {
        hbits = sign | static_cast<uint16_t>((em << 7) + 0x2000u);
    } else {
        hbits = sign | static_cast<uint16_t>(
            ((0x232221201e1c1800ULL >> (em * 8u)) & 0xffULL) << 8);
    }
    __half h;
    *reinterpret_cast<uint16_t*>(&h) = hbits;
    return __half2float(h);
}

__device__ __forceinline__ float read_nvfp4_elem(const uint8_t* q,
                                                 const uint8_t* scales,
                                                 int row,
                                                 int k,
                                                 int K) {
    const uint8_t packed = q[static_cast<size_t>(row) * (K / 2) + (k >> 1)];
    const uint32_t nib = ((k & 1) == 0) ? ((packed >> 4) & 0x0fu) : (packed & 0x0fu);
    const uint8_t sc = scales[static_cast<size_t>(row) * (K / 16) + (k >> 4)];
    return decode_fp4_f32(nib) * decode_e4m3_f32(sc);
}

__global__ void nvfp4_matmul_baseline_kernel(const uint8_t* __restrict__ x_q,
                                             const uint8_t* __restrict__ x_scales,
                                             const uint8_t* __restrict__ w_q,
                                             const uint8_t* __restrict__ w_scales,
                                             float alpha,
                                             __half* __restrict__ y,
                                             int M,
                                             int N,
                                             int K) {
    __shared__ float sA[kTile][kTile];
    __shared__ float sB[kTile][kTile];

    const int row = static_cast<int>(blockIdx.y) * kTile + static_cast<int>(threadIdx.y);
    const int col = static_cast<int>(blockIdx.x) * kTile + static_cast<int>(threadIdx.x);

    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += kTile) {
        const int ak = k0 + static_cast<int>(threadIdx.x);
        const int bk = k0 + static_cast<int>(threadIdx.y);

        sA[threadIdx.y][threadIdx.x] =
            (row < M && ak < K) ? read_nvfp4_elem(x_q, x_scales, row, ak, K) : 0.0f;
        sB[threadIdx.y][threadIdx.x] =
            (col < N && bk < K) ? read_nvfp4_elem(w_q, w_scales, col, bk, K) : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < kTile; ++kk) {
            acc = fmaf(sA[threadIdx.y][kk], sB[kk][threadIdx.x], acc);
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        y[static_cast<size_t>(row) * N + col] = __float2half_rn(alpha * acc);
    }
}

}  // namespace

// x_q, x_scales, w_q, w_scales, y are device pointers
extern "C" void solve(const uint8_t* x_q, const uint8_t* x_scales, const uint8_t* w_q,
                      const uint8_t* w_scales, float alpha, __half* y, int M, int N, int K) {
    if (M <= 0 || N <= 0 || K <= 0) {
        return;
    }

    const dim3 block(kTile, kTile);
    const dim3 grid(static_cast<unsigned int>((N + kTile - 1) / kTile),
                    static_cast<unsigned int>((M + kTile - 1) / kTile));
    nvfp4_matmul_baseline_kernel<<<grid, block>>>(x_q, x_scales, w_q, w_scales, alpha, y, M, N, K);
}
