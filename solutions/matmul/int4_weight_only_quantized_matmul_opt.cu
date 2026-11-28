#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

constexpr int kFallbackTile = 16;

__global__ void int4_woq_matmul_fallback_kernel(const __half* __restrict__ x,
                                                const uint8_t* __restrict__ w_q,
                                                const __half* __restrict__ scales,
                                                __half* __restrict__ y,
                                                int M,
                                                int N,
                                                int K,
                                                int group_size) {
    const int row = blockIdx.y * kFallbackTile + threadIdx.y;
    const int col = blockIdx.x * kFallbackTile + threadIdx.x;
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
        acc = fmaf(__half2float(x_row[k]), static_cast<float>(w0) * scale, acc);
        acc = fmaf(__half2float(x_row[k + 1]), static_cast<float>(w1) * scale, acc);
    }

    y[static_cast<size_t>(row) * N + col] = __float2half(acc);
}

// -----------------------------------------------------------------------------
// SM 7.5+ (T4 / A100) Double-Buffered W4A16 MMA Kernel
// BM = 128, BN = 64, BK = 32, 8 warps (256 threads, 4x2 warp grid, each warp 32x32)
// Fast bitwise INT4 -> FP16 dequantization into shared memory sW[N][K] (row-major),
// which matches mma.sync.aligned.m16n8k8.row.col B-operand layout without transpose.
// -----------------------------------------------------------------------------
constexpr int kBM = 128;
constexpr int kBN = 64;
constexpr int kBK = 32;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750

constexpr int kStride = kBK + 8;  // 40 halfs (80 bytes, 16-byte aligned, bank-conflict free)

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0,
                                            uint32_t& r1,
                                            uint32_t& r2,
                                            uint32_t& r3,
                                            const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k8_f16(float& d0,
                                                float& d1,
                                                float& d2,
                                                float& d3,
                                                uint32_t a0,
                                                uint32_t a1,
                                                uint32_t b0,
                                                float c0,
                                                float c1,
                                                float c2,
                                                float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(b0), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

// Dequantize 8 packed INT4 weights (1 uint32_t, high nibble first per byte) into 8 halfs (uint4).
// Uses IEEE-754 FP16 magic-number trick: 0x6400 | u == 1024.0h + u (exact for u in [0, 15]).
__device__ __forceinline__ uint4 dequant_u32_to_half8(uint32_t q, __half scale) {
    const __half2 bias = __halves2half2(__short_as_half(0x6408), __short_as_half(0x6408));
    const __half2 s2 = __half2half2(scale);

    uint32_t u01 = ((q >> 4) & 0x000Fu) | ((q & 0x000Fu) << 16) | 0x64006400u;
    uint32_t u23 = ((q >> 12) & 0x000Fu) | ((q & 0x0F00u) << 8) | 0x64006400u;
    uint32_t u45 = ((q >> 20) & 0x000Fu) | (q & 0x000F0000u) | 0x64006400u;
    uint32_t u67 = ((q >> 28) & 0x000Fu) | ((q & 0x0F000000u) >> 8) | 0x64006400u;

    __half2 h01 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&u01), bias), s2);
    __half2 h23 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&u23), bias), s2);
    __half2 h45 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&u45), bias), s2);
    __half2 h67 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&u67), bias), s2);

    uint4 out;
    out.x = *reinterpret_cast<const uint32_t*>(&h01);
    out.y = *reinterpret_cast<const uint32_t*>(&h23);
    out.z = *reinterpret_cast<const uint32_t*>(&h45);
    out.w = *reinterpret_cast<const uint32_t*>(&h67);
    return out;
}

#endif

__global__ void __launch_bounds__(256, 2)
int4_woq_matmul_mma_128x64_kernel(const __half* __restrict__ x,
                                  const uint8_t* __restrict__ w_q,
                                  const __half* __restrict__ scales,
                                  __half* __restrict__ y,
                                  int M,
                                  int N,
                                  int K,
                                  int group_shift) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    __shared__ alignas(16) __half sA[2][kBM][kStride];
    __shared__ alignas(16) __half sW[2][kBN][kStride];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = (warp_id >> 1) * 32;  // 0, 32, 64, 96
    const int warp_n = (warp_id & 1) * 32;   // 0, 32

    const int block_m = blockIdx.y * kBM;
    const int block_n = blockIdx.x * kBN;

    // 256 threads load 128x32 A (512 uint4s -> 2/thread)
    const int a_r0 = tid >> 2;         // 0..63
    const int a_c = (tid & 3) * 8;     // 0, 8, 16, 24
    const int a_r1 = a_r0 + 64;        // 64..127

    // 256 threads load 64x32 W (256 uint32_ts -> 1/thread, each = 8 INT4 weights = 1 uint4 halfs)
    const int w_r = tid >> 2;          // 0..63
    const int w_c = (tid & 3) * 8;     // 0, 8, 16, 24 (in halfs; in bytes: (tid & 3) * 4)

    const int half_k = K >> 1;
    const int num_groups = K >> group_shift;

    // Accumulators: 2 (m16) x 4 (n8) = 8 tiles x 4 floats = 32 floats
    float acc[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j][0] = 0.0f;
            acc[i][j][1] = 0.0f;
            acc[i][j][2] = 0.0f;
            acc[i][j][3] = 0.0f;
        }
    }

    // Load tile 0 into stage 0
    uint4 reg_a0 = *reinterpret_cast<const uint4*>(&x[static_cast<size_t>(block_m + a_r0) * K + a_c]);
    uint4 reg_a1 = *reinterpret_cast<const uint4*>(&x[static_cast<size_t>(block_m + a_r1) * K + a_c]);
    uint32_t reg_wq = *reinterpret_cast<const uint32_t*>(
        &w_q[static_cast<size_t>(block_n + w_r) * half_k + (w_c >> 1)]);
    __half reg_s = scales[static_cast<size_t>(block_n + w_r) * num_groups + (w_c >> group_shift)];

    *reinterpret_cast<uint4*>(&sA[0][a_r0][a_c]) = reg_a0;
    *reinterpret_cast<uint4*>(&sA[0][a_r1][a_c]) = reg_a1;
    *reinterpret_cast<uint4*>(&sW[0][w_r][w_c]) = dequant_u32_to_half8(reg_wq, reg_s);
    __syncthreads();

    const int num_tiles = K / kBK;
    const int ld_row = lane;  // 0..31 covers 4 8x8 tiles (2 m16 for A, 4 n8 for W)

    for (int t = 0; t < num_tiles; ++t) {
        const int cur = t & 1;
        const int nxt = cur ^ 1;

        if (t + 1 < num_tiles) {
            const int k_next = (t + 1) * kBK;
            reg_a0 = *reinterpret_cast<const uint4*>(
                &x[static_cast<size_t>(block_m + a_r0) * K + k_next + a_c]);
            reg_a1 = *reinterpret_cast<const uint4*>(
                &x[static_cast<size_t>(block_m + a_r1) * K + k_next + a_c]);
            reg_wq = *reinterpret_cast<const uint32_t*>(
                &w_q[static_cast<size_t>(block_n + w_r) * half_k + ((k_next + w_c) >> 1)]);
            reg_s = scales[static_cast<size_t>(block_n + w_r) * num_groups +
                           ((k_next + w_c) >> group_shift)];
        }

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_off = ks * 8;
            uint32_t a_frag[2][2];
            uint32_t b_frag[4];

            ldmatrix_x4(a_frag[0][0], a_frag[0][1], a_frag[1][0], a_frag[1][1],
                        &sA[cur][warp_m + ld_row][k_off]);
            ldmatrix_x4(b_frag[0], b_frag[1], b_frag[2], b_frag[3],
                        &sW[cur][warp_n + ld_row][k_off]);

            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    mma_m16n8k8_f16(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3],
                                    a_frag[i][0], a_frag[i][1], b_frag[j],
                                    acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]);
                }
            }
        }

        if (t + 1 < num_tiles) {
            *reinterpret_cast<uint4*>(&sA[nxt][a_r0][a_c]) = reg_a0;
            *reinterpret_cast<uint4*>(&sA[nxt][a_r1][a_c]) = reg_a1;
            *reinterpret_cast<uint4*>(&sW[nxt][w_r][w_c]) = dequant_u32_to_half8(reg_wq, reg_s);
            __syncthreads();
        }
    }

    // Epilogue: write half2 directly to y
    const int group_id = lane >> 2;     // 0..7
    const int tid_in_group = lane & 3;  // 0..3

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int r0 = block_m + warp_m + i * 16 + group_id;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = block_n + warp_n + j * 8 + tid_in_group * 2;
            *reinterpret_cast<__half2*>(&y[static_cast<size_t>(r0) * N + c]) =
                __floats2half2_rn(acc[i][j][0], acc[i][j][1]);
            *reinterpret_cast<__half2*>(&y[static_cast<size_t>(r1) * N + c]) =
                __floats2half2_rn(acc[i][j][2], acc[i][j][3]);
        }
    }
#else
    const int block_m = blockIdx.y * kBM;
    const int block_n = blockIdx.x * kBN;
    const int half_k = K >> 1;
    const int num_groups = K >> group_shift;

    for (int idx = threadIdx.x; idx < kBM * kBN; idx += blockDim.x) {
        const int row = block_m + (idx / kBN);
        const int col = block_n + (idx % kBN);
        if (row >= M || col >= N) {
            continue;
        }
        const __half* x_row = x + static_cast<size_t>(row) * K;
        const uint8_t* w_row = w_q + static_cast<size_t>(col) * half_k;
        const __half* s_row = scales + static_cast<size_t>(col) * num_groups;

        float acc = 0.0f;
        for (int k = 0; k < K; k += 2) {
            const uint8_t packed = w_row[k >> 1];
            const int w0 = static_cast<int>(packed >> 4) - 8;
            const int w1 = static_cast<int>(packed & 0x0F) - 8;
            const float scale = __half2float(s_row[k >> group_shift]);
            acc = fmaf(__half2float(x_row[k]), static_cast<float>(w0) * scale, acc);
            acc = fmaf(__half2float(x_row[k + 1]), static_cast<float>(w1) * scale, acc);
        }
        y[static_cast<size_t>(row) * N + col] = __float2half(acc);
    }
#endif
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
    const bool aligned = ((reinterpret_cast<uintptr_t>(x) & 15) == 0) &&
                         ((reinterpret_cast<uintptr_t>(w_q) & 3) == 0) &&
                         ((reinterpret_cast<uintptr_t>(y) & 3) == 0);
    // group_size >= 8 guarantees all 8 weights in a uint32_t share one scale
    const bool pow2_group = (group_size >= 8) && ((group_size & (group_size - 1)) == 0);
    if (aligned && pow2_group && (M % kBM == 0) && (N % kBN == 0) && (K % kBK == 0)) {
        int group_shift = 0;
        for (int g = group_size; g > 1; g >>= 1) {
            ++group_shift;
        }
        dim3 block(256);
        dim3 grid(N / kBN, M / kBM);
        int4_woq_matmul_mma_128x64_kernel<<<grid, block>>>(
            x, w_q, scales, y, M, N, K, group_shift);
        return;
    }

    dim3 block(kFallbackTile, kFallbackTile);
    dim3 grid((N + kFallbackTile - 1) / kFallbackTile, (M + kFallbackTile - 1) / kFallbackTile);
    int4_woq_matmul_fallback_kernel<<<grid, block>>>(x, w_q, scales, y, M, N, K, group_size);
}
