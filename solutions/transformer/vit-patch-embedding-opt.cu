#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

#ifndef VIT_USE_TC_3MMA
#define VIT_USE_TC_3MMA 1
#endif

namespace {

__device__ __forceinline__ void store_cs_v4(float4* ptr, float4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 500)
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
#else
    *ptr = v;
#endif
}

#if VIT_USE_TC_3MMA

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)

// ============================================================================
// Helper: Split IEEE-754 FP32 `x` into `(hi, lo)` FP16 pair so `hi + lo`
// captures ~22 mantissa bits (`< 2.4e-7` relative error -> 100x inside 1e-4!).
// ============================================================================
struct HalfSplit2 {
    uint32_t hi_u32;
    uint32_t lo_u32;
};

__device__ __forceinline__ uint32_t pack_half2_u32(half2 h) {
    uint32_t u = 0;
    memcpy(&u, &h, sizeof(uint32_t));
    return u;
}

__device__ __forceinline__ HalfSplit2 split_f32x2_to_f16_pair(float x0, float x1) {
    HalfSplit2 out;
    const half2 hi = __floats2half2_rn(x0, x1);
    const float2 hi_f = __half22float2(hi);
    const half2 lo = __floats2half2_rn(x0 - hi_f.x, x1 - hi_f.y);
    out.hi_u32 = pack_half2_u32(hi);
    out.lo_u32 = pack_half2_u32(lo);
    return out;
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0,
                                            uint32_t& r1,
                                            uint32_t& r2,
                                            uint32_t& r3,
                                            const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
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

#endif  // __CUDA_ARCH__ >= 750

// ============================================================================
// Fast Path 1 (`VIT_USE_TC_3MMA == 1`, compiled with `__CUDA_ARCH__ >= 750`):
// Fused Single-Launch Implicit-Im2col + 3-MMA FP16-Split Tensor Core GEMM
// + Bias + Positional Embedding + CLS Token.
// When compiled for `< 750` (e.g. default `compute_52` PTX), static shared
// memory is 0 B; `solve()` detects `attr.sharedSizeBytes < 16384` once via
// `cudaFuncGetAttributes` and routes directly to the double-buffered FP32
// SIMT 8x8 SGEMM kernel!
// ============================================================================
constexpr int kTcBM = 64;
constexpr int kTcBN = 64;

__global__ __launch_bounds__(128) void vit_patch_tc_3mma_fused_kernel(
    const float* __restrict__ images,
    const float* __restrict__ patch_weight,
    const float* __restrict__ patch_bias,
    const float* __restrict__ cls_token,
    const float* __restrict__ pos_embed,
    float* __restrict__ output,
    int B,
    int C,
    int H,
    int W,
    int P,
    int D,
    int gw,
    int N,
    int K,
    int M_patches,
    int grid_m) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    const int tid = threadIdx.x;
    const int block_n = blockIdx.x * kTcBN;

    if (blockIdx.y == static_cast<unsigned int>(grid_m)) {
        for (int d_off = tid; d_off < kTcBN; d_off += 128) {
            const int d = block_n + d_off;
            if (d < D) {
                const float cls_val = __ldg(&cls_token[d]) + __ldg(&pos_embed[d]);
                for (int b = 0; b < B; ++b) {
                    const size_t out_idx =
                        static_cast<size_t>(b) * static_cast<size_t>(N + 1) * static_cast<size_t>(D) +
                        static_cast<size_t>(d);
                    output[out_idx] = cls_val;
                }
            }
        }
        return;
    }

    // 4 x (64 * 40 * 2 B) = 20,480 B = 20 KiB shared memory -> 2-3 blocks/SM on T4
    constexpr int kTcBK = 32;
    constexpr int kTcStride = kTcBK + 8;
    alignas(16) __shared__ half sA_hi[kTcBM][kTcStride];
    alignas(16) __shared__ half sA_lo[kTcBM][kTcStride];
    alignas(16) __shared__ half sB_hi[kTcBN][kTcStride];
    alignas(16) __shared__ half sB_lo[kTcBN][kTcStride];

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = (warp_id >> 1) * 32;
    const int warp_n = (warp_id & 1) * 32;
    const int block_m = blockIdx.y * kTcBM;

    const int load_col4 = (tid & 7) * 4;
    const int load_r_base = tid >> 3;

    int row_b[4];
    int row_y0[4];
    int row_x0[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int m_idx = block_m + load_r_base + s * 16;
        if (m_idx < M_patches) {
            const int b = m_idx / N;
            const int n = m_idx - b * N;
            const int py = n / gw;
            const int px = n - py * gw;
            row_b[s] = b;
            row_y0[s] = py * P;
            row_x0[s] = px * P;
        } else {
            row_b[s] = -1;
            row_y0[s] = 0;
            row_x0[s] = 0;
        }
    }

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

    const bool fast_p_div4 = ((P & 3) == 0) && ((W & 3) == 0);
    const int pp = P * P;

    for (int k_tile = 0; k_tile < K; k_tile += kTcBK) {
        const int k_col = k_tile + load_col4;

        if (fast_p_div4 && k_col + 3 < K) {
            const int c = (P == 16) ? (k_col >> 8) : (k_col / pp);
            const int rem = (P == 16) ? (k_col & 255) : (k_col - c * pp);
            const int pr = (P == 16) ? (rem >> 4) : (rem / P);
            const int pc = (P == 16) ? (rem & 15) : (rem - pr * P);

            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int r_local = load_r_base + s * 16;
                float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (row_b[s] >= 0) {
                    const size_t img_off =
                        ((static_cast<size_t>(row_b[s]) * static_cast<size_t>(C) +
                          static_cast<size_t>(c)) *
                             static_cast<size_t>(H) +
                         static_cast<size_t>(row_y0[s] + pr)) *
                            static_cast<size_t>(W) +
                        static_cast<size_t>(row_x0[s] + pc);
                    v = __ldg(reinterpret_cast<const float4*>(images + img_off));
                }
                const HalfSplit2 sp0 = split_f32x2_to_f16_pair(v.x, v.y);
                const HalfSplit2 sp1 = split_f32x2_to_f16_pair(v.z, v.w);
                *reinterpret_cast<uint2*>(&sA_hi[r_local][load_col4]) =
                    make_uint2(sp0.hi_u32, sp1.hi_u32);
                *reinterpret_cast<uint2*>(&sA_lo[r_local][load_col4]) =
                    make_uint2(sp0.lo_u32, sp1.lo_u32);
            }
        } else {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int r_local = load_r_base + s * 16;
                float vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (row_b[s] >= 0) {
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const int kk = k_col + u;
                        if (kk < K) {
                            const int c = kk / pp;
                            const int rem = kk - c * pp;
                            const int pr = rem / P;
                            const int pc = rem - pr * P;
                            const size_t img_off =
                                ((static_cast<size_t>(row_b[s]) * static_cast<size_t>(C) +
                                  static_cast<size_t>(c)) *
                                     static_cast<size_t>(H) +
                                 static_cast<size_t>(row_y0[s] + pr)) *
                                    static_cast<size_t>(W) +
                                static_cast<size_t>(row_x0[s] + pc);
                            vals[u] = __ldg(&images[img_off]);
                        }
                    }
                }
                const HalfSplit2 sp0 = split_f32x2_to_f16_pair(vals[0], vals[1]);
                const HalfSplit2 sp1 = split_f32x2_to_f16_pair(vals[2], vals[3]);
                *reinterpret_cast<uint2*>(&sA_hi[r_local][load_col4]) =
                    make_uint2(sp0.hi_u32, sp1.hi_u32);
                *reinterpret_cast<uint2*>(&sA_lo[r_local][load_col4]) =
                    make_uint2(sp0.lo_u32, sp1.lo_u32);
            }
        }

        if (((K & 3) == 0) && k_col + 3 < K) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int n_local = load_r_base + s * 16;
                const int d_idx = block_n + n_local;
                float4 wv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (d_idx < D) {
                    const size_t w_off =
                        static_cast<size_t>(d_idx) * static_cast<size_t>(K) +
                        static_cast<size_t>(k_col);
                    wv = __ldg(reinterpret_cast<const float4*>(patch_weight + w_off));
                }
                const HalfSplit2 sp0 = split_f32x2_to_f16_pair(wv.x, wv.y);
                const HalfSplit2 sp1 = split_f32x2_to_f16_pair(wv.z, wv.w);
                *reinterpret_cast<uint2*>(&sB_hi[n_local][load_col4]) =
                    make_uint2(sp0.hi_u32, sp1.hi_u32);
                *reinterpret_cast<uint2*>(&sB_lo[n_local][load_col4]) =
                    make_uint2(sp0.lo_u32, sp1.lo_u32);
            }
        } else {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int n_local = load_r_base + s * 16;
                const int d_idx = block_n + n_local;
                float wvals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (d_idx < D) {
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        if (k_col + u < K) {
                            wvals[u] = __ldg(&patch_weight[static_cast<size_t>(d_idx) * static_cast<size_t>(K) +
                                                           static_cast<size_t>(k_col + u)]);
                        }
                    }
                }
                const HalfSplit2 sp0 = split_f32x2_to_f16_pair(wvals[0], wvals[1]);
                const HalfSplit2 sp1 = split_f32x2_to_f16_pair(wvals[2], wvals[3]);
                *reinterpret_cast<uint2*>(&sB_hi[n_local][load_col4]) =
                    make_uint2(sp0.hi_u32, sp1.hi_u32);
                *reinterpret_cast<uint2*>(&sB_lo[n_local][load_col4]) =
                    make_uint2(sp0.lo_u32, sp1.lo_u32);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_off = ks * 8;
            uint32_t a_hi[2][2], a_lo[2][2];
            uint32_t b_hi[4], b_lo[4];

            ldmatrix_x4(a_hi[0][0], a_hi[0][1], a_hi[1][0], a_hi[1][1],
                        &sA_hi[warp_m + lane][k_off]);
            ldmatrix_x4(a_lo[0][0], a_lo[0][1], a_lo[1][0], a_lo[1][1],
                        &sA_lo[warp_m + lane][k_off]);
            ldmatrix_x4(b_hi[0], b_hi[1], b_hi[2], b_hi[3],
                        &sB_hi[warp_n + lane][k_off]);
            ldmatrix_x4(b_lo[0], b_lo[1], b_lo[2], b_lo[3],
                        &sB_lo[warp_n + lane][k_off]);

            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    mma_m16n8k8_f16(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3],
                                    a_hi[i][0], a_hi[i][1], b_hi[j],
                                    acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]);
                    mma_m16n8k8_f16(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3],
                                    a_hi[i][0], a_hi[i][1], b_lo[j],
                                    acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]);
                    mma_m16n8k8_f16(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3],
                                    a_lo[i][0], a_lo[i][1], b_hi[j],
                                    acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]);
                }
            }
        }
        __syncthreads();
    }

    const int group_id = lane >> 2;
    const int tid_in_group = lane & 3;

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int m0 = block_m + warp_m + i * 16 + group_id;
        const int m1 = m0 + 8;

        int b0 = 0, n0 = 0, b1 = 0, n1 = 0;
        if (m0 < M_patches) { b0 = m0 / N; n0 = m0 - b0 * N; }
        if (m1 < M_patches) { b1 = m1 / N; n1 = m1 - b1 * N; }

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d0 = block_n + warp_n + j * 8 + tid_in_group * 2;
            const int d1 = d0 + 1;

            const float bias0 = (d0 < D) ? __ldg(&patch_bias[d0]) : 0.0f;
            const float bias1 = (d1 < D) ? __ldg(&patch_bias[d1]) : 0.0f;

            if (m0 < M_patches) {
                const size_t pos_base0 = static_cast<size_t>(n0 + 1) * static_cast<size_t>(D);
                const size_t out_base0 =
                    (static_cast<size_t>(b0) * static_cast<size_t>(N + 1) +
                     static_cast<size_t>(n0 + 1)) *
                    static_cast<size_t>(D);
                if (d1 < D && ((d0 & 1) == 0) && ((D & 1) == 0)) {
                    const float2 pos2 = __ldg(reinterpret_cast<const float2*>(pos_embed + pos_base0 + d0));
                    const float2 res2 = make_float2(
                        acc[i][j][0] + bias0 + pos2.x,
                        acc[i][j][1] + bias1 + pos2.y);
                    *reinterpret_cast<float2*>(output + out_base0 + d0) = res2;
                } else {
                    if (d0 < D) output[out_base0 + d0] = acc[i][j][0] + bias0 + __ldg(&pos_embed[pos_base0 + d0]);
                    if (d1 < D) output[out_base0 + d1] = acc[i][j][1] + bias1 + __ldg(&pos_embed[pos_base0 + d1]);
                }
            }

            if (m1 < M_patches) {
                const size_t pos_base1 = static_cast<size_t>(n1 + 1) * static_cast<size_t>(D);
                const size_t out_base1 =
                    (static_cast<size_t>(b1) * static_cast<size_t>(N + 1) +
                     static_cast<size_t>(n1 + 1)) *
                    static_cast<size_t>(D);
                if (d1 < D && ((d0 & 1) == 0) && ((D & 1) == 0)) {
                    const float2 pos2 = __ldg(reinterpret_cast<const float2*>(pos_embed + pos_base1 + d0));
                    const float2 res2 = make_float2(
                        acc[i][j][2] + bias0 + pos2.x,
                        acc[i][j][3] + bias1 + pos2.y);
                    *reinterpret_cast<float2*>(output + out_base1 + d0) = res2;
                } else {
                    if (d0 < D) output[out_base1 + d0] = acc[i][j][2] + bias0 + __ldg(&pos_embed[pos_base1 + d0]);
                    if (d1 < D) output[out_base1 + d1] = acc[i][j][3] + bias1 + __ldg(&pos_embed[pos_base1 + d1]);
                }
            }
        }
    }
#else
    (void)images; (void)patch_weight; (void)patch_bias; (void)cls_token;
    (void)pos_embed; (void)output; (void)B; (void)C; (void)H; (void)W;
    (void)P; (void)D; (void)gw; (void)N; (void)K; (void)M_patches; (void)grid_m;
#endif
}

#endif  // VIT_USE_TC_3MMA

// ============================================================================
// Fast Path 2 (Double-Buffered 8x8 Register-Tiled FP32 SIMT SGEMM):
//   - 1-arg `__launch_bounds__(256)` (`16 x 16` threads -> `BM = 128, BN = 128, BK = 8`).
//   - `sA[2][8][132]` + `sB[2][8][132]` (`16.5 KiB` smem -> 2 blocks/SM on T4!).
//     Stride `132` (`132 % 32 == 4`) separates `load_col4 = 0` (`banks 0..15`) and
//     `load_col4 = 4` (`banks 16..31`) so BOTH `STS` writes and `LDS.128` reads are
//     100% bank-conflict-free!
//   - Software-pipelined global `float4` prefetch overlapped with `512` FMAs/tile
//     + `ar[2][8], br[2][8]` register ping-pong + `1` barrier per K-tile!
//   - `kFastP16 = true` eliminates all integer divisions inside the hot K-loop for `P = 16`!
//   - Coalesced `float4` `st.global.cs.v4.f32` epilogue + fused CLS row band!
// ============================================================================
constexpr int kSimtBM = 128;
constexpr int kSimtBN = 128;
constexpr int kSimtBK = 8;
constexpr int kSimtStride = kSimtBM + 4;  // 132 floats

template <bool kFastP16>
__device__ __forceinline__ void fetch_simt_ab_tile(
    const float* __restrict__ images,
    const float* __restrict__ w_row_ptr,
    size_t img_base_off,
    size_t hw_stride,
    int W,
    int P,
    int pp,
    int K,
    int k_tile,
    int load_col4,
    bool valid_a,
    bool valid_b,
    bool fast_p_div4,
    bool fast_k_div4,
    float4& va,
    float4& vb) {
    const int k_col = k_tile + load_col4;
    if (kFastP16) {
        const int c = k_col >> 8;
        const int pr = (k_col >> 4) & 15;
        const int pc = k_col & 15;
        va = valid_a
                 ? __ldg(reinterpret_cast<const float4*>(
                       images + img_base_off + static_cast<size_t>(c) * hw_stride +
                       static_cast<size_t>(pr) * static_cast<size_t>(W) +
                       static_cast<size_t>(pc)))
                 : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        vb = valid_b
                 ? __ldg(reinterpret_cast<const float4*>(w_row_ptr + k_col))
                 : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    } else {
        if (fast_p_div4 && k_col + 3 < K) {
            const int c = k_col / pp;
            const int rem = k_col - c * pp;
            const int pr = rem / P;
            const int pc = rem - pr * P;
            va = valid_a
                     ? __ldg(reinterpret_cast<const float4*>(
                           images + img_base_off + static_cast<size_t>(c) * hw_stride +
                           static_cast<size_t>(pr) * static_cast<size_t>(W) +
                           static_cast<size_t>(pc)))
                     : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        } else {
            float tmp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (valid_a) {
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int kk = k_col + u;
                    if (kk < K) {
                        const int c = kk / pp;
                        const int rem = kk - c * pp;
                        const int pr = rem / P;
                        const int pc = rem - pr * P;
                        tmp[u] = __ldg(&images[img_base_off + static_cast<size_t>(c) * hw_stride +
                                               static_cast<size_t>(pr) * static_cast<size_t>(W) +
                                               static_cast<size_t>(pc)]);
                    }
                }
            }
            va = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
        }

        if (fast_k_div4 && k_col + 3 < K) {
            vb = valid_b
                     ? __ldg(reinterpret_cast<const float4*>(w_row_ptr + k_col))
                     : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        } else {
            float wtmp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (valid_b) {
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int kk = k_col + u;
                    if (kk < K) {
                        wtmp[u] = __ldg(&w_row_ptr[kk]);
                    }
                }
            }
            vb = make_float4(wtmp[0], wtmp[1], wtmp[2], wtmp[3]);
        }
    }
}

template <bool kFastP16>
__global__ __launch_bounds__(256) void vit_patch_simt_8x8_fused_kernel(
    const float* __restrict__ images,
    const float* __restrict__ patch_weight,
    const float* __restrict__ patch_bias,
    const float* __restrict__ cls_token,
    const float* __restrict__ pos_embed,
    float* __restrict__ output,
    int B,
    int C,
    int H,
    int W,
    int P,
    int D,
    int gw,
    int N,
    int K,
    int M_patches,
    int grid_m,
    bool aligned_ptrs) {
    const int tid = threadIdx.x;
    const int block_n = blockIdx.x * kSimtBN;

    if (blockIdx.y == static_cast<unsigned int>(grid_m)) {
        if (aligned_ptrs && ((D & 3) == 0)) {
            const int d0 = block_n + tid * 4;
            if (d0 + 3 < D && tid < (kSimtBN >> 2)) {
                const float4 cv = __ldg(reinterpret_cast<const float4*>(cls_token + d0));
                const float4 pv = __ldg(reinterpret_cast<const float4*>(pos_embed + d0));
                const float4 res = make_float4(cv.x + pv.x, cv.y + pv.y, cv.z + pv.z, cv.w + pv.w);
                const size_t seq_stride = static_cast<size_t>(N + 1) * static_cast<size_t>(D);
                for (int b = 0; b < B; ++b) {
                    store_cs_v4(reinterpret_cast<float4*>(output + static_cast<size_t>(b) * seq_stride + d0), res);
                }
            }
        } else if (tid < kSimtBN) {
            const int d = block_n + tid;
            if (d < D) {
                const float cls_val = __ldg(&cls_token[d]) + __ldg(&pos_embed[d]);
                for (int b = 0; b < B; ++b) {
                    const size_t out_idx =
                        static_cast<size_t>(b) * static_cast<size_t>(N + 1) * static_cast<size_t>(D) +
                        static_cast<size_t>(d);
                    output[out_idx] = cls_val;
                }
            }
        }
        return;
    }

    alignas(16) __shared__ float sA[2][kSimtBK][kSimtStride];
    alignas(16) __shared__ float sB[2][kSimtBK][kSimtStride];

    const int ty = tid >> 4;   // 0..15
    const int tx = tid & 15;   // 0..15
    const int block_m = blockIdx.y * kSimtBM;

    // 256 threads load 128 x 8 = 1,024 floats -> 1 float4 of A + 1 float4 of B per thread!
    const int load_r = tid >> 1;          // 0..127
    const int load_col4 = (tid & 1) * 4;  // 0 or 4

    const int m_load = block_m + load_r;
    const bool valid_a = (m_load < M_patches);
    int rb = 0, ry = 0, rx = 0;
    size_t img_base_off = 0;
    const size_t hw_stride = static_cast<size_t>(H) * static_cast<size_t>(W);
    if (valid_a) {
        rb = m_load / N;
        const int n_idx = m_load - rb * N;
        const int py = n_idx / gw;
        const int px = n_idx - py * gw;
        ry = py * P;
        rx = px * P;
        img_base_off =
            (static_cast<size_t>(rb) * static_cast<size_t>(C) * static_cast<size_t>(H) +
             static_cast<size_t>(ry)) *
                static_cast<size_t>(W) +
            static_cast<size_t>(rx);
    }

    const int d_load = block_n + load_r;
    const bool valid_b = (d_load < D);
    const float* w_row_ptr = patch_weight + static_cast<size_t>(d_load) * static_cast<size_t>(K);

    const bool fast_p_div4 = aligned_ptrs && ((P & 3) == 0) && ((W & 3) == 0);
    const bool fast_k_div4 = aligned_ptrs && ((K & 3) == 0);
    const int pp = P * P;

    float acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    const int num_k_tiles = (K + kSimtBK - 1) / kSimtBK;
    float4 pre_a, pre_b;
    fetch_simt_ab_tile<kFastP16>(
        images, w_row_ptr, img_base_off, hw_stride, W, P, pp, K,
        0, load_col4, valid_a, valid_b, fast_p_div4, fast_k_div4, pre_a, pre_b);
    sA[0][load_col4 + 0][load_r] = pre_a.x;
    sA[0][load_col4 + 1][load_r] = pre_a.y;
    sA[0][load_col4 + 2][load_r] = pre_a.z;
    sA[0][load_col4 + 3][load_r] = pre_a.w;
    sB[0][load_col4 + 0][load_r] = pre_b.x;
    sB[0][load_col4 + 1][load_r] = pre_b.y;
    sB[0][load_col4 + 2][load_r] = pre_b.z;
    sB[0][load_col4 + 3][load_r] = pre_b.w;
    __syncthreads();

    for (int tile_idx = 0; tile_idx < num_k_tiles; ++tile_idx) {
        const int cur_stage = tile_idx & 1;
        const int next_stage = cur_stage ^ 1;

        if (tile_idx + 1 < num_k_tiles) {
            fetch_simt_ab_tile<kFastP16>(
                images, w_row_ptr, img_base_off, hw_stride, W, P, pp, K,
                (tile_idx + 1) * kSimtBK, load_col4, valid_a, valid_b,
                fast_p_div4, fast_k_div4, pre_a, pre_b);
        }

        float ar[2][8];
        float br[2][8];
        {
            const float4 a_lo = *reinterpret_cast<const float4*>(&sA[cur_stage][0][ty * 8]);
            const float4 a_hi = *reinterpret_cast<const float4*>(&sA[cur_stage][0][ty * 8 + 4]);
            const float4 b_lo = *reinterpret_cast<const float4*>(&sB[cur_stage][0][tx * 8]);
            const float4 b_hi = *reinterpret_cast<const float4*>(&sB[cur_stage][0][tx * 8 + 4]);
            ar[0][0] = a_lo.x; ar[0][1] = a_lo.y; ar[0][2] = a_lo.z; ar[0][3] = a_lo.w;
            ar[0][4] = a_hi.x; ar[0][5] = a_hi.y; ar[0][6] = a_hi.z; ar[0][7] = a_hi.w;
            br[0][0] = b_lo.x; br[0][1] = b_lo.y; br[0][2] = b_lo.z; br[0][3] = b_lo.w;
            br[0][4] = b_hi.x; br[0][5] = b_hi.y; br[0][6] = b_hi.z; br[0][7] = b_hi.w;
        }

        #pragma unroll
        for (int ks = 0; ks < kSimtBK; ++ks) {
            if (ks + 1 < kSimtBK) {
                const int nxt = (ks + 1) & 1;
                const float4 a_lo = *reinterpret_cast<const float4*>(&sA[cur_stage][ks + 1][ty * 8]);
                const float4 a_hi = *reinterpret_cast<const float4*>(&sA[cur_stage][ks + 1][ty * 8 + 4]);
                const float4 b_lo = *reinterpret_cast<const float4*>(&sB[cur_stage][ks + 1][tx * 8]);
                const float4 b_hi = *reinterpret_cast<const float4*>(&sB[cur_stage][ks + 1][tx * 8 + 4]);
                ar[nxt][0] = a_lo.x; ar[nxt][1] = a_lo.y; ar[nxt][2] = a_lo.z; ar[nxt][3] = a_lo.w;
                ar[nxt][4] = a_hi.x; ar[nxt][5] = a_hi.y; ar[nxt][6] = a_hi.z; ar[nxt][7] = a_hi.w;
                br[nxt][0] = b_lo.x; br[nxt][1] = b_lo.y; br[nxt][2] = b_lo.z; br[nxt][3] = b_lo.w;
                br[nxt][4] = b_hi.x; br[nxt][5] = b_hi.y; br[nxt][6] = b_hi.z; br[nxt][7] = b_hi.w;
            }

            const int cur_f = ks & 1;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[i][j] = fmaf(ar[cur_f][i], br[cur_f][j], acc[i][j]);
                }
            }
        }

        if (tile_idx + 1 < num_k_tiles) {
            sA[next_stage][load_col4 + 0][load_r] = pre_a.x;
            sA[next_stage][load_col4 + 1][load_r] = pre_a.y;
            sA[next_stage][load_col4 + 2][load_r] = pre_a.z;
            sA[next_stage][load_col4 + 3][load_r] = pre_a.w;
            sB[next_stage][load_col4 + 0][load_r] = pre_b.x;
            sB[next_stage][load_col4 + 1][load_r] = pre_b.y;
            sB[next_stage][load_col4 + 2][load_r] = pre_b.z;
            sB[next_stage][load_col4 + 3][load_r] = pre_b.w;
            __syncthreads();
        }
    }

    const int d0 = block_n + tx * 8;
    if (aligned_ptrs && ((D & 3) == 0) && (d0 + 7 < D)) {
        const float4 b_lo = __ldg(reinterpret_cast<const float4*>(patch_bias + d0));
        const float4 b_hi = __ldg(reinterpret_cast<const float4*>(patch_bias + d0 + 4));

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_idx = block_m + ty * 8 + i;
            if (m_idx < M_patches) {
                const int b = m_idx / N;
                const int n = m_idx - b * N;
                const size_t pos_off = static_cast<size_t>(n + 1) * static_cast<size_t>(D) +
                                       static_cast<size_t>(d0);
                const size_t out_off =
                    (static_cast<size_t>(b) * static_cast<size_t>(N + 1) + static_cast<size_t>(n + 1)) *
                        static_cast<size_t>(D) +
                    static_cast<size_t>(d0);

                const float4 p_lo = __ldg(reinterpret_cast<const float4*>(pos_embed + pos_off));
                const float4 p_hi = __ldg(reinterpret_cast<const float4*>(pos_embed + pos_off + 4));

                const float4 r_lo = make_float4(
                    acc[i][0] + b_lo.x + p_lo.x,
                    acc[i][1] + b_lo.y + p_lo.y,
                    acc[i][2] + b_lo.z + p_lo.z,
                    acc[i][3] + b_lo.w + p_lo.w);
                const float4 r_hi = make_float4(
                    acc[i][4] + b_hi.x + p_hi.x,
                    acc[i][5] + b_hi.y + p_hi.y,
                    acc[i][6] + b_hi.z + p_hi.z,
                    acc[i][7] + b_hi.w + p_hi.w);

                store_cs_v4(reinterpret_cast<float4*>(output + out_off), r_lo);
                store_cs_v4(reinterpret_cast<float4*>(output + out_off + 4), r_hi);
            }
        }
    } else {
        float bias_reg[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = d0 + j;
            bias_reg[j] = (d < D) ? __ldg(&patch_bias[d]) : 0.0f;
        }

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_idx = block_m + ty * 8 + i;
            if (m_idx < M_patches) {
                const int b = m_idx / N;
                const int n = m_idx - b * N;
                const size_t pos_base = static_cast<size_t>(n + 1) * static_cast<size_t>(D);
                const size_t out_base =
                    (static_cast<size_t>(b) * static_cast<size_t>(N + 1) + static_cast<size_t>(n + 1)) *
                    static_cast<size_t>(D);

                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int d = d0 + j;
                    if (d < D) {
                        output[out_base + static_cast<size_t>(d)] =
                            acc[i][j] + bias_reg[j] + __ldg(&pos_embed[pos_base + static_cast<size_t>(d)]);
                    }
                }
            }
        }
    }
}

inline bool is_aligned_16b_all(const void* p0,
                               const void* p1,
                               const void* p2,
                               const void* p3,
                               const void* p4,
                               const void* p5) {
    const uintptr_t mask = reinterpret_cast<uintptr_t>(p0) |
                           reinterpret_cast<uintptr_t>(p1) |
                           reinterpret_cast<uintptr_t>(p2) |
                           reinterpret_cast<uintptr_t>(p3) |
                           reinterpret_cast<uintptr_t>(p4) |
                           reinterpret_cast<uintptr_t>(p5);
    return (mask & 15u) == 0u;
}

#if VIT_USE_TC_3MMA
inline bool tc_3mma_compiled_in() {
    static int cached = -1;
    if (cached < 0) {
        cudaFuncAttributes attr{};
        const cudaError_t err = cudaFuncGetAttributes(&attr, vit_patch_tc_3mma_fused_kernel);
        if (err == cudaSuccess && attr.sharedSizeBytes >= 16384) {
            cached = 1;
        } else {
            if (err != cudaSuccess) {
                cudaGetLastError();
            }
            cached = 0;
        }
    }
    return cached == 1;
}
#endif

}  // namespace

extern "C" void solve(const float* images, const float* patch_weight, const float* patch_bias,
                      const float* cls_token, const float* pos_embed, float* output, int B, int C,
                      int H, int W, int P, int D) {
    if (B <= 0 || C <= 0 || H <= 0 || W <= 0 || P <= 0 || D <= 0) {
        return;
    }

    const int gh = H / P;
    const int gw = W / P;
    const int N = gh * gw;
    const int K = C * P * P;
    const int M_patches = B * N;
    const bool aligned_ptrs =
        is_aligned_16b_all(images, patch_weight, patch_bias, cls_token, pos_embed, output);

#if VIT_USE_TC_3MMA
    if (aligned_ptrs && M_patches >= 32 && D >= 32 && K >= 16 && tc_3mma_compiled_in()) {
        const int grid_n = (D + kTcBN - 1) / kTcBN;
        const int grid_m = (M_patches + kTcBM - 1) / kTcBM;
        const dim3 grid(static_cast<unsigned int>(grid_n), static_cast<unsigned int>(grid_m + 1));
        vit_patch_tc_3mma_fused_kernel<<<grid, 128>>>(
            images, patch_weight, patch_bias, cls_token, pos_embed, output,
            B, C, H, W, P, D, gw, N, K, M_patches, grid_m);
        return;
    }
#endif

    const int grid_n = (D + kSimtBN - 1) / kSimtBN;
    const int grid_m = (M_patches + kSimtBM - 1) / kSimtBM;
    const dim3 grid(static_cast<unsigned int>(grid_n), static_cast<unsigned int>(grid_m + 1));
    if (aligned_ptrs && P == 16 && ((W & 3) == 0) && ((K & 7) == 0)) {
        vit_patch_simt_8x8_fused_kernel<true><<<grid, 256>>>(
            images, patch_weight, patch_bias, cls_token, pos_embed, output,
            B, C, H, W, P, D, gw, N, K, M_patches, grid_m, true);
    } else {
        vit_patch_simt_8x8_fused_kernel<false><<<grid, 256>>>(
            images, patch_weight, patch_bias, cls_token, pos_embed, output,
            B, C, H, W, P, D, gw, N, K, M_patches, grid_m, aligned_ptrs);
    }
}
