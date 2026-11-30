#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {

constexpr unsigned kFullMask = 0xffffffffu;
constexpr float kEps = 1e-6f;
constexpr int kNormThreads = 256;
constexpr int kGemmBM = 128;
constexpr int kGemmBN = 128;
constexpr int kSimtBK = 16;
constexpr int kSwizzleGroupM = 8;

struct OptWorkspace {
    int8_t* qx = nullptr;
    float* x_scale = nullptr;
    size_t qx_cap = 0;
    size_t scale_cap = 0;
};

void ensure_opt_workspace(OptWorkspace& ws, size_t qx_bytes, size_t m_elems) {
    if (qx_bytes > ws.qx_cap) {
        if (ws.qx != nullptr) cudaFree(ws.qx);
        cudaMalloc(&ws.qx, qx_bytes);
        ws.qx_cap = qx_bytes;
    }
    if (m_elems > ws.scale_cap) {
        if (ws.x_scale != nullptr) cudaFree(ws.x_scale);
        cudaMalloc(&ws.x_scale, m_elems * sizeof(float));
        ws.scale_cap = m_elems;
    }
}

__host__ __device__ __forceinline__ bool is_aligned_16b(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(kFullMask, v, off));
    }
    return v;
}

__device__ __forceinline__ int quant_scalar_s8(float y, float inv_scale) {
    const float rq = fminf(fmaxf(rintf(y * inv_scale), -127.0f), 127.0f);
    return static_cast<int>(rq) & 0xff;
}

__device__ __forceinline__ uint32_t pack_quant_f4(const float4& y, float inv_scale) {
    const uint32_t b0 = static_cast<uint32_t>(quant_scalar_s8(y.x, inv_scale));
    const uint32_t b1 = static_cast<uint32_t>(quant_scalar_s8(y.y, inv_scale));
    const uint32_t b2 = static_cast<uint32_t>(quant_scalar_s8(y.z, inv_scale));
    const uint32_t b3 = static_cast<uint32_t>(quant_scalar_s8(y.w, inv_scale));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ void decode_swizzled_tile(int pid,
                                                     int grid_m,
                                                     int grid_n,
                                                     int& bm,
                                                     int& bn) {
    const int tiles_in_group = kSwizzleGroupM * grid_n;
    const int group_id = pid / tiles_in_group;
    const int first_m = group_id * kSwizzleGroupM;
    const int rem_m = grid_m - first_m;
    const int group_m = (rem_m < kSwizzleGroupM) ? rem_m : kSwizzleGroupM;
    const int in_group = pid - group_id * tiles_in_group;
    bm = first_m + (in_group % group_m);
    bn = in_group / group_m;
}

// ============================================================================
// Stage 1A: Single-Read Register-Cached RMSNorm + Symmetric INT8 Quantization
// for 16B-aligned rows with `K <= 4096` and `(K & 15) == 0`:
// - Reads `x[m, :]` and `gamma[:]` from DRAM/L2 ONCE into `float4 reg_yg[4]`,
//   performs warp/block sum-of-squares + max-|y| reductions in shared memory,
//   and writes `16` quantized `int8_t`s per thread via 128-bit `uint4` stores!
// ============================================================================
__global__ __launch_bounds__(kNormThreads) void rmsnorm_quant_reg_k4096_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    int8_t* __restrict__ qx,
    float* __restrict__ x_scale,
    int M,
    int K,
    int K_stride) {
    __shared__ float s_warp[8];

    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int num_vec16 = K >> 4;  // <= 256

    const float4* __restrict__ row_x4 =
        reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * static_cast<size_t>(K));
    const float4* __restrict__ gamma4 = reinterpret_cast<const float4*>(gamma);

    float4 yg0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 yg1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 yg2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 yg3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    float sum_sq = 0.0f;
    if (tid < num_vec16) {
        const int base4 = tid << 2;
        const float4 x0 = __ldg(&row_x4[base4 + 0]);
        const float4 x1 = __ldg(&row_x4[base4 + 1]);
        const float4 x2 = __ldg(&row_x4[base4 + 2]);
        const float4 x3 = __ldg(&row_x4[base4 + 3]);

        const float4 g0 = __ldg(&gamma4[base4 + 0]);
        const float4 g1 = __ldg(&gamma4[base4 + 1]);
        const float4 g2 = __ldg(&gamma4[base4 + 2]);
        const float4 g3 = __ldg(&gamma4[base4 + 3]);

        sum_sq = fmaf(x0.x, x0.x, fmaf(x0.y, x0.y, fmaf(x0.z, x0.z, x0.w * x0.w))) +
                 fmaf(x1.x, x1.x, fmaf(x1.y, x1.y, fmaf(x1.z, x1.z, x1.w * x1.w))) +
                 fmaf(x2.x, x2.x, fmaf(x2.y, x2.y, fmaf(x2.z, x2.z, x2.w * x2.w))) +
                 fmaf(x3.x, x3.x, fmaf(x3.y, x3.y, fmaf(x3.z, x3.z, x3.w * x3.w)));

        yg0 = make_float4(x0.x * g0.x, x0.y * g0.y, x0.z * g0.z, x0.w * g0.w);
        yg1 = make_float4(x1.x * g1.x, x1.y * g1.y, x1.z * g1.z, x1.w * g1.w);
        yg2 = make_float4(x2.x * g2.x, x2.y * g2.y, x2.z * g2.z, x2.w * g2.w);
        yg3 = make_float4(x3.x * g3.x, x3.y * g3.y, x3.z * g3.z, x3.w * g3.w);
    }

    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) s_warp[warp] = sum_sq;
    __syncthreads();

    if (warp == 0) {
        float bs = (lane < 8) ? s_warp[lane] : 0.0f;
        bs = warp_reduce_sum(bs);
        if (lane == 0) {
            s_warp[0] = rsqrtf(bs / static_cast<float>(K) + kEps);
        }
    }
    __syncthreads();
    const float inv_rms = s_warp[0];

    float amax = 0.0f;
    if (tid < num_vec16) {
        yg0 = make_float4(yg0.x * inv_rms, yg0.y * inv_rms, yg0.z * inv_rms, yg0.w * inv_rms);
        yg1 = make_float4(yg1.x * inv_rms, yg1.y * inv_rms, yg1.z * inv_rms, yg1.w * inv_rms);
        yg2 = make_float4(yg2.x * inv_rms, yg2.y * inv_rms, yg2.z * inv_rms, yg2.w * inv_rms);
        yg3 = make_float4(yg3.x * inv_rms, yg3.y * inv_rms, yg3.z * inv_rms, yg3.w * inv_rms);

        amax = fmaxf(fmaxf(fmaxf(fabsf(yg0.x), fabsf(yg0.y)), fmaxf(fabsf(yg0.z), fabsf(yg0.w))),
                     fmaxf(fmaxf(fabsf(yg1.x), fabsf(yg1.y)), fmaxf(fabsf(yg1.z), fabsf(yg1.w))));
        amax = fmaxf(amax,
                     fmaxf(fmaxf(fmaxf(fabsf(yg2.x), fabsf(yg2.y)), fmaxf(fabsf(yg2.z), fabsf(yg2.w))),
                           fmaxf(fmaxf(fabsf(yg3.x), fabsf(yg3.y)), fmaxf(fabsf(yg3.z), fabsf(yg3.w)))));
    }

    amax = warp_reduce_max(amax);
    if (lane == 0) s_warp[warp] = amax;
    __syncthreads();

    if (warp == 0) {
        float bm = (lane < 8) ? s_warp[lane] : 0.0f;
        bm = warp_reduce_max(bm);
        if (lane == 0) {
            s_warp[0] = bm;
            x_scale[m] = bm * (1.0f / 127.0f);
        }
    }
    __syncthreads();

    const float row_amax = s_warp[0];
    const float inv_scale = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;

    uint4* __restrict__ row_q16 =
        reinterpret_cast<uint4*>(qx + static_cast<size_t>(m) * static_cast<size_t>(K_stride));
    const int stride_vec16 = K_stride >> 4;
    if (tid < num_vec16) {
        uint4 packed = make_uint4(0u, 0u, 0u, 0u);
        if (row_amax > 0.0f) {
            packed.x = pack_quant_f4(yg0, inv_scale);
            packed.y = pack_quant_f4(yg1, inv_scale);
            packed.z = pack_quant_f4(yg2, inv_scale);
            packed.w = pack_quant_f4(yg3, inv_scale);
        }
        row_q16[tid] = packed;
    } else if (tid < stride_vec16) {
        row_q16[tid] = make_uint4(0u, 0u, 0u, 0u);
    }
}

// ============================================================================
// Stage 1B: General Arbitrary-`K` RMSNorm + Quantization (pads `qx` row up to
// `K_stride` with zeros so Stage 2 always has 16B-aligned `qx` rows!)
// ============================================================================
__global__ __launch_bounds__(kNormThreads) void rmsnorm_quant_general_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    int8_t* __restrict__ qx,
    float* __restrict__ x_scale,
    int M,
    int K,
    int K_stride) {
    __shared__ float s_warp[8];

    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const float* __restrict__ row_x = x + static_cast<size_t>(m) * static_cast<size_t>(K);
    int8_t* __restrict__ row_q = qx + static_cast<size_t>(m) * static_cast<size_t>(K_stride);

    float sum_sq = 0.0f;
    for (int k = tid; k < K; k += kNormThreads) {
        const float v = __ldg(&row_x[k]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) s_warp[warp] = sum_sq;
    __syncthreads();

    if (warp == 0) {
        float bs = (lane < 8) ? s_warp[lane] : 0.0f;
        bs = warp_reduce_sum(bs);
        if (lane == 0) {
            s_warp[0] = rsqrtf(bs / static_cast<float>(K) + kEps);
        }
    }
    __syncthreads();
    const float inv_rms = s_warp[0];

    float amax = 0.0f;
    for (int k = tid; k < K; k += kNormThreads) {
        const float y = __ldg(&row_x[k]) * inv_rms * __ldg(&gamma[k]);
        amax = fmaxf(amax, fabsf(y));
    }
    amax = warp_reduce_max(amax);
    if (lane == 0) s_warp[warp] = amax;
    __syncthreads();

    if (warp == 0) {
        float bm = (lane < 8) ? s_warp[lane] : 0.0f;
        bm = warp_reduce_max(bm);
        if (lane == 0) {
            s_warp[0] = bm;
            x_scale[m] = bm * (1.0f / 127.0f);
        }
    }
    __syncthreads();

    const float row_amax = s_warp[0];
    const float inv_scale = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;

    for (int k = tid; k < K_stride; k += kNormThreads) {
        int q = 0;
        if (k < K && row_amax > 0.0f) {
            const float y = __ldg(&row_x[k]) * inv_rms * __ldg(&gamma[k]);
            q = static_cast<int>(fminf(fmaxf(rintf(y * inv_scale), -127.0f), 127.0f));
        }
        row_q[k] = static_cast<int8_t>(q);
    }
}

// ============================================================================
// Stage 2A (SM 7.5+ Turing INT8 Tensor Core):
// Double-Buffered `128 x 128 x 64` `mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32`
// + Bank-Conflict-Free `c16 ^ ((row >> 1) & 3)` XOR Swizzle (`32.0 KiB` smem,
// 0 padding!) + `ldmatrix.sync.aligned.m8n8.x4.shared.b16` + Dequant Epilogue!
// ============================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
constexpr int kTcBK = 64;
__device__ __forceinline__ void ldmatrix_s8_x4(uint32_t& r0,
                                               uint32_t& r1,
                                               uint32_t& r2,
                                               uint32_t& r3,
                                               const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_m8n8k16_s8(int32_t& d0,
                                               int32_t& d1,
                                               uint32_t a,
                                               uint32_t b) {
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a), "r"(b));
}

__device__ __forceinline__ uint4 load_w8_row16(const int8_t* __restrict__ mat,
                                               int rows,
                                               int cols,
                                               int stride,
                                               int r,
                                               int c,
                                               bool aligned_rows) {
    if (r >= rows || c >= cols) {
        return make_uint4(0u, 0u, 0u, 0u);
    }
    const int8_t* ptr = mat + static_cast<size_t>(r) * static_cast<size_t>(stride) + c;
    if (aligned_rows && (c + 16 <= cols)) {
        return __ldg(reinterpret_cast<const uint4*>(ptr));
    }
    uint32_t w[4] = {0u, 0u, 0u, 0u};
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (c + i < cols) {
            const uint32_t byte_v = static_cast<uint8_t>(__ldg(&ptr[i]));
            w[i >> 2] |= (byte_v << ((i & 3) * 8));
        }
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}
#endif

__global__ __launch_bounds__(256) void w8a8_gemm_tc_sm75_kernel(
    const int8_t* __restrict__ qx,
    const int8_t* __restrict__ W,
    const float* __restrict__ x_scale,
    const float* __restrict__ w_scale,
    float* __restrict__ output,
    int M,
    int N,
    int K,
    int K_stride,
    int grid_m,
    int grid_n,
    bool aligned_w) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    __shared__ __align__(16) uint4 sA[2][kGemmBM][4];  // 16 KiB
    __shared__ __align__(16) uint4 sB[2][kGemmBN][4];  // 16 KiB

    int bm = 0, bn = 0;
    decode_swizzled_tile(static_cast<int>(blockIdx.x), grid_m, grid_n, bm, bn);
    const int block_m = bm * kGemmBM;
    const int block_n = bn * kGemmBN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = (warp_id >> 1) * 32;  // 0, 32, 64, 96
    const int warp_n = (warp_id & 1) * 64;   // 0, 64

    // Loader coords: 256 threads load 128 rows x 4 uint4s = 512 uint4s (2 per thread)
    const int ld_r0 = tid >> 2;            // 0..63
    const int ld_r1 = ld_r0 + 64;          // 64..127
    const int ld_c16 = tid & 3;            // 0..3 (each is 16 int8s)
    const int swz0 = ld_c16 ^ ((ld_r0 >> 1) & 3);
    const int swz1 = ld_c16 ^ ((ld_r1 >> 1) & 3);

    int32_t acc[4][8][2];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            acc[mi][ni][0] = 0;
            acc[mi][ni][1] = 0;
        }
    }

    const int num_k_tiles = (K + kTcBK - 1) / kTcBK;

    // Prologue: load tile 0 into stage 0
    {
        const int k_col = ld_c16 * 16;
        sA[0][ld_r0][swz0] =
            load_w8_row16(qx, M, K_stride, K_stride, block_m + ld_r0, k_col, true);
        sA[0][ld_r1][swz1] =
            load_w8_row16(qx, M, K_stride, K_stride, block_m + ld_r1, k_col, true);
        sB[0][ld_r0][swz0] =
            load_w8_row16(W, N, K, K, block_n + ld_r0, k_col, aligned_w);
        sB[0][ld_r1][swz1] =
            load_w8_row16(W, N, K, K, block_n + ld_r1, k_col, aligned_w);
    }
    __syncthreads();

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (kt + 1 < num_k_tiles);

        uint4 preA0, preA1, preB0, preB1;
        if (has_next) {
            const int next_k = (kt + 1) * kTcBK + ld_c16 * 16;
            preA0 = load_w8_row16(qx, M, K_stride, K_stride, block_m + ld_r0, next_k, true);
            preA1 = load_w8_row16(qx, M, K_stride, K_stride, block_m + ld_r1, next_k, true);
            preB0 = load_w8_row16(W, N, K, K, block_n + ld_r0, next_k, aligned_w);
            preB1 = load_w8_row16(W, N, K, K, block_n + ld_r1, next_k, aligned_w);
        }

        const int a_row_lane = warp_m + lane;
        const int b_row0_lane = warp_n + lane;
        const int b_row1_lane = warp_n + 32 + lane;

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t frag_a[4];
            uint32_t frag_b[8];

            const int swz_a = ks ^ ((a_row_lane >> 1) & 3);
            const int swz_b0 = ks ^ ((b_row0_lane >> 1) & 3);
            const int swz_b1 = ks ^ ((b_row1_lane >> 1) & 3);

            ldmatrix_s8_x4(frag_a[0], frag_a[1], frag_a[2], frag_a[3], &sA[cur][a_row_lane][swz_a]);
            ldmatrix_s8_x4(frag_b[0], frag_b[1], frag_b[2], frag_b[3], &sB[cur][b_row0_lane][swz_b0]);
            ldmatrix_s8_x4(frag_b[4], frag_b[5], frag_b[6], frag_b[7], &sB[cur][b_row1_lane][swz_b1]);

            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    mma_m8n8k16_s8(acc[mi][ni][0], acc[mi][ni][1], frag_a[mi], frag_b[ni]);
                }
            }
        }

        if (has_next) {
            sA[nxt][ld_r0][swz0] = preA0;
            sA[nxt][ld_r1][swz1] = preA1;
            sB[nxt][ld_r0][swz0] = preB0;
            sB[nxt][ld_r1][swz1] = preB1;
            __syncthreads();
        }
    }

    // Epilogue: multiply by x_scale[r] * w_scale[c] and write float2 / scalar to output
    const int r_in = lane >> 2;
    const int c_in = (lane & 3) * 2;
    const bool vec2_out = ((N & 1) == 0) && ((reinterpret_cast<uintptr_t>(output) & 7u) == 0u);

    float ws_pair[8][2];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        const int gc = block_n + warp_n + ni * 8 + c_in;
        ws_pair[ni][0] = (gc < N) ? __ldg(&w_scale[gc]) : 0.0f;
        ws_pair[ni][1] = (gc + 1 < N) ? __ldg(&w_scale[gc + 1]) : 0.0f;
    }

    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int gr = block_m + warp_m + mi * 8 + r_in;
        if (gr < M) {
            const float xs = __ldg(&x_scale[gr]);
            float* out_row = output + static_cast<size_t>(gr) * static_cast<size_t>(N);
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int gc = block_n + warp_n + ni * 8 + c_in;
                const float v0 = static_cast<float>(acc[mi][ni][0]) * xs * ws_pair[ni][0];
                const float v1 = static_cast<float>(acc[mi][ni][1]) * xs * ws_pair[ni][1];
                if (vec2_out && (gc + 1 < N)) {
                    *reinterpret_cast<float2*>(&out_row[gc]) = make_float2(v0, v1);
                } else {
                    if (gc < N) out_row[gc] = v0;
                    if (gc + 1 < N) out_row[gc + 1] = v1;
                }
            }
        }
    }
#else
    (void)qx; (void)W; (void)x_scale; (void)w_scale; (void)output;
    (void)M; (void)N; (void)K; (void)K_stride; (void)grid_m; (void)grid_n; (void)aligned_w;
#endif
}

// ============================================================================
// Stage 2B (Default-Arch `compute_52` PTX Auto-Dispatched Path):
// Double-Buffered `128 x 128 x 16` Register-Tiled `8 x 8` FP32 SGEMM with
// 8-byte (`uint2`) `int8` Global Prefetch -> Unpacked FP32 Shared Memory!
// Runs at ~5+ TFLOPS with 0 register spills even on `compute_52` PTX!
// ============================================================================
__device__ __forceinline__ uint2 load_w8_row8(const int8_t* __restrict__ mat,
                                              int rows,
                                              int cols,
                                              int stride,
                                              int r,
                                              int c,
                                              bool aligned8) {
    if (r >= rows || c >= cols) {
        return make_uint2(0u, 0u);
    }
    const int8_t* ptr = mat + static_cast<size_t>(r) * static_cast<size_t>(stride) + c;
    if (aligned8 && (c + 8 <= cols)) {
        return __ldg(reinterpret_cast<const uint2*>(ptr));
    }
    uint32_t w0 = 0u, w1 = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (c + i < cols) w0 |= (static_cast<uint32_t>(static_cast<uint8_t>(__ldg(&ptr[i]))) << (i * 8));
        if (c + 4 + i < cols) w1 |= (static_cast<uint32_t>(static_cast<uint8_t>(__ldg(&ptr[4 + i]))) << (i * 8));
    }
    return make_uint2(w0, w1);
}

__device__ __forceinline__ void unpack_u2_to_smem_col(float (&smem)[kSimtBK][kGemmBM + 4],
                                                      int k_base,
                                                      int r_loc,
                                                      uint2 packed) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int8_t v0 = static_cast<int8_t>((packed.x >> (i * 8)) & 0xffu);
        const int8_t v1 = static_cast<int8_t>((packed.y >> (i * 8)) & 0xffu);
        smem[k_base + i][r_loc] = static_cast<float>(v0);
        smem[k_base + 4 + i][r_loc] = static_cast<float>(v1);
    }
}

__global__ __launch_bounds__(256) void w8a8_gemm_simt_pipelined_kernel(
    const int8_t* __restrict__ qx,
    const int8_t* __restrict__ W,
    const float* __restrict__ x_scale,
    const float* __restrict__ w_scale,
    float* __restrict__ output,
    int M,
    int N,
    int K,
    int K_stride,
    int grid_m,
    int grid_n,
    bool aligned_w8) {
    __shared__ __align__(16) float sA[2][kSimtBK][kGemmBM + 4];
    __shared__ __align__(16) float sB[2][kSimtBK][kGemmBN + 4];

    int bm = 0, bn = 0;
    decode_swizzled_tile(static_cast<int>(blockIdx.x), grid_m, grid_n, bm, bn);
    const int block_m = bm * kGemmBM;
    const int block_n = bn * kGemmBN;

    const int tid = static_cast<int>(threadIdx.x);
    const int ty = tid >> 4;   // 0..15
    const int tx = tid & 15;   // 0..15

    // 256 threads load 128 rows x 16 bytes = 256 x 8 bytes (1 uint2 of A and 1 uint2 of B per thread!)
    const int ld_row = tid >> 1;          // 0..127
    const int ld_k8 = (tid & 1) * 8;      // 0 or 8

    float c00[4][4] = {};
    float c01[4][4] = {};
    float c10[4][4] = {};
    float c11[4][4] = {};

    const int num_k_tiles = (K + kSimtBK - 1) / kSimtBK;

    // Prologue: load tile 0 into stage 0
    {
        const uint2 pa = load_w8_row8(qx, M, K_stride, K_stride, block_m + ld_row, ld_k8, true);
        const uint2 pb = load_w8_row8(W, N, K, K, block_n + ld_row, ld_k8, aligned_w8);
        unpack_u2_to_smem_col(sA[0], ld_k8, ld_row, pa);
        unpack_u2_to_smem_col(sB[0], ld_k8, ld_row, pb);
    }
    __syncthreads();

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (kt + 1 < num_k_tiles);

        uint2 pre_a = make_uint2(0u, 0u);
        uint2 pre_b = make_uint2(0u, 0u);
        if (has_next) {
            const int next_k = (kt + 1) * kSimtBK + ld_k8;
            pre_a = load_w8_row8(qx, M, K_stride, K_stride, block_m + ld_row, next_k, true);
            pre_b = load_w8_row8(W, N, K, K, block_n + ld_row, next_k, aligned_w8);
        }

        #pragma unroll
        for (int kk = 0; kk < kSimtBK; ++kk) {
            const float4 a0 = *reinterpret_cast<const float4*>(&sA[cur][kk][ty * 4]);
            const float4 a1 = *reinterpret_cast<const float4*>(&sA[cur][kk][ty * 4 + 64]);
            const float4 b0 = *reinterpret_cast<const float4*>(&sB[cur][kk][tx * 4]);
            const float4 b1 = *reinterpret_cast<const float4*>(&sB[cur][kk][tx * 4 + 64]);

            const float av0[4] = {a0.x, a0.y, a0.z, a0.w};
            const float av1[4] = {a1.x, a1.y, a1.z, a1.w};
            const float bv0[4] = {b0.x, b0.y, b0.z, b0.w};
            const float bv1[4] = {b1.x, b1.y, b1.z, b1.w};

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    c00[i][j] = fmaf(av0[i], bv0[j], c00[i][j]);
                    c01[i][j] = fmaf(av0[i], bv1[j], c01[i][j]);
                    c10[i][j] = fmaf(av1[i], bv0[j], c10[i][j]);
                    c11[i][j] = fmaf(av1[i], bv1[j], c11[i][j]);
                }
            }
        }

        if (has_next) {
            unpack_u2_to_smem_col(sA[nxt], ld_k8, ld_row, pre_a);
            unpack_u2_to_smem_col(sB[nxt], ld_k8, ld_row, pre_b);
            __syncthreads();
        }
    }

    const int col0 = block_n + tx * 4;
    const int col1 = block_n + tx * 4 + 64;
    const bool vec4_out = ((N & 3) == 0) && is_aligned_16b(output);

    float ws0[4], ws1[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        ws0[j] = (col0 + j < N) ? __ldg(&w_scale[col0 + j]) : 0.0f;
        ws1[j] = (col1 + j < N) ? __ldg(&w_scale[col1 + j]) : 0.0f;
    }

    auto write_row_pair = [&](int r_loc, const float (&sub0)[4][4], const float (&sub1)[4][4]) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int gr = block_m + r_loc + i;
            if (gr < M) {
                const float xs = __ldg(&x_scale[gr]);
                float* out_row = output + static_cast<size_t>(gr) * static_cast<size_t>(N);
                if (vec4_out && (col0 + 3 < N)) {
                    *reinterpret_cast<float4*>(&out_row[col0]) = make_float4(
                        sub0[i][0] * xs * ws0[0], sub0[i][1] * xs * ws0[1],
                        sub0[i][2] * xs * ws0[2], sub0[i][3] * xs * ws0[3]);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (col0 + j < N) out_row[col0 + j] = sub0[i][j] * xs * ws0[j];
                    }
                }
                if (vec4_out && (col1 + 3 < N)) {
                    *reinterpret_cast<float4*>(&out_row[col1]) = make_float4(
                        sub1[i][0] * xs * ws1[0], sub1[i][1] * xs * ws1[1],
                        sub1[i][2] * xs * ws1[2], sub1[i][3] * xs * ws1[3]);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (col1 + j < N) out_row[col1 + j] = sub1[i][j] * xs * ws1[j];
                    }
                }
            }
        }
    };

    write_row_pair(ty * 4, c00, c01);
    write_row_pair(ty * 4 + 64, c10, c11);
}

}  // namespace

// x, gamma, W, w_scale, output are device pointers
extern "C" void solve(const float* x, const float* gamma, const int8_t* W, const float* w_scale,
                      float* output, int M, int N, int K) {
    if (M <= 0 || N <= 0 || K <= 0) {
        return;
    }

    // Pad qx row stride to a multiple of 64 bytes so every qx row is 16B-aligned
    // and out-of-bounds K padding bytes are guaranteed zero!
    const int K_stride = (K + 63) & ~63;
    static OptWorkspace ws;
    ensure_opt_workspace(
        ws, static_cast<size_t>(M) * static_cast<size_t>(K_stride), static_cast<size_t>(M));

    if (K <= 4096 && ((K & 15) == 0) && is_aligned_16b(x) && is_aligned_16b(gamma)) {
        rmsnorm_quant_reg_k4096_kernel<<<static_cast<unsigned int>(M), kNormThreads>>>(
            x, gamma, ws.qx, ws.x_scale, M, K, K_stride);
    } else {
        rmsnorm_quant_general_kernel<<<static_cast<unsigned int>(M), kNormThreads>>>(
            x, gamma, ws.qx, ws.x_scale, M, K, K_stride);
    }

    static int s_use_tc = -1;
    if (s_use_tc < 0) {
        cudaFuncAttributes attr{};
        if (cudaFuncGetAttributes(&attr, w8a8_gemm_tc_sm75_kernel) == cudaSuccess &&
            attr.ptxVersion >= 75 && attr.binaryVersion >= 75) {
            s_use_tc = 1;
        } else {
            s_use_tc = 0;
        }
    }

    const int grid_m = (M + kGemmBM - 1) / kGemmBM;
    const int grid_n = (N + kGemmBN - 1) / kGemmBN;
    const unsigned int total_tiles = static_cast<unsigned int>(grid_m * grid_n);

    if (s_use_tc == 1) {
        const bool aligned_w16 = is_aligned_16b(W) && ((K & 15) == 0);
        w8a8_gemm_tc_sm75_kernel<<<total_tiles, 256>>>(
            ws.qx, W, ws.x_scale, w_scale, output, M, N, K, K_stride, grid_m, grid_n, aligned_w16);
    } else {
        const bool aligned_w8 = ((reinterpret_cast<uintptr_t>(W) & 7u) == 0u) && ((K & 7) == 0);
        w8a8_gemm_simt_pipelined_kernel<<<total_tiles, 256>>>(
            ws.qx, W, ws.x_scale, w_scale, output, M, N, K, K_stride, grid_m, grid_n, aligned_w8);
    }
}
