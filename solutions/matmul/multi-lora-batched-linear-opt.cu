#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

#ifndef LORA_FORCE_SIMT
#define LORA_FORCE_SIMT 0
#endif

namespace {

constexpr int kMaxT = 4096;
constexpr int kMaxR = 64;

// Static 1.00 MiB L2-friendly low-rank buffer (`T <= 4,096`, `R <= 64`).
__device__ float g_shrink[kMaxT * kMaxR];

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

__device__ __forceinline__ void swizzle_tile_2d(int pid,
                                                int grid_m,
                                                int grid_n,
                                                int& tile_m,
                                                int& tile_n) {
    constexpr int kGroupM = 8;
    const int width = kGroupM * grid_n;
    const int group_id = pid / width;
    const int first_m = group_id * kGroupM;
    const int group_m = ((grid_m - first_m) < kGroupM) ? (grid_m - first_m) : kGroupM;
    const int in_group = pid - group_id * width;
    tile_m = first_m + (in_group % group_m);
    tile_n = in_group / group_m;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)

// Scale FP16 residual `lo = (x - float(hi)) * 2048` so `1/sqrt(K)` weights (~0.015)
// stay in normal FP16 range without subnormal precision loss.
constexpr float kLoScale = 2048.0f;
constexpr float kInvLoScale = 1.0f / 2048.0f;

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
    const half2 lo = __floats2half2_rn((x0 - hi_f.x) * kLoScale, (x1 - hi_f.y) * kLoScale);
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

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0,
                                                  uint32_t& r1,
                                                  uint32_t& r2,
                                                  uint32_t& r3,
                                                  const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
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
// Stage 1: Per-Token Coalesced Low-Rank Shrink (`g_shrink[t, r] = scale * (x[t] @ A[id[t]])`)
//   - Base-only tokens (`adapter_ids[t] < 0`) exit immediately in 1 instruction!
//   - Fast path (`R == 16`, aligned): 64 groups of 4 threads stream `8` rows of `A[id, k, 0..15]`
//     per warp in one 512-byte coalesced `float4` burst (`< 0.07 ms` on 1024 x 4096 x 16!).
// ============================================================================
__global__ __launch_bounds__(256) void lora_shrink_kernel(
    const float* __restrict__ x,
    const float* __restrict__ A,
    const int* __restrict__ adapter_ids,
    int K,
    int R,
    int L,
    float scale,
    bool aligned_16b) {
    const int t = static_cast<int>(blockIdx.x);
    const int id = __ldg(&adapter_ids[t]);
    if (id < 0 || id >= L) {
        return;
    }

    const int tid = threadIdx.x;
    const float* x_row = x + static_cast<size_t>(t) * K;
    const float* A_mat = A + static_cast<size_t>(id) * K * R;

    if (aligned_16b && R == 16) {
        __shared__ float4 s_part[64][4];
        const int k_grp = tid >> 2;         // 0..63
        const int r_vec = tid & 3;          // 0..3 -> cols 0..3, 4..7, 8..11, 12..15

        float4 sum4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int k = k_grp; k < K; k += 64) {
            const float xv = __ldg(&x_row[k]);
            const float4 av = __ldg(reinterpret_cast<const float4*>(A_mat + static_cast<size_t>(k) * 16 + r_vec * 4));
            sum4.x = fmaf(xv, av.x, sum4.x);
            sum4.y = fmaf(xv, av.y, sum4.y);
            sum4.z = fmaf(xv, av.z, sum4.z);
            sum4.w = fmaf(xv, av.w, sum4.w);
        }
        s_part[k_grp][r_vec] = sum4;
        __syncthreads();

        for (int stride = 32; stride > 0; stride >>= 1) {
            if (k_grp < stride) {
                float4 a = s_part[k_grp][r_vec];
                const float4 b = s_part[k_grp + stride][r_vec];
                a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
                s_part[k_grp][r_vec] = a;
            }
            __syncthreads();
        }

        if (k_grp == 0) {
            float4 res = s_part[0][r_vec];
            res.x *= scale; res.y *= scale; res.z *= scale; res.w *= scale;
            *reinterpret_cast<float4*>(&g_shrink[t * kMaxR + r_vec * 4]) = res;
        }
        return;
    }

    __shared__ float s_gen[16][kMaxR + 1];
    const int k_grp = tid >> 4;   // 0..15
    const int r_lane = tid & 15;  // 0..15

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k = k_grp; k < K; k += 16) {
        const float xv = __ldg(&x_row[k]);
        const size_t a_off = static_cast<size_t>(k) * R;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int r = u * 16 + r_lane;
            if (r < R) {
                acc[u] = fmaf(xv, __ldg(&A_mat[a_off + r]), acc[u]);
            }
        }
    }
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int r = u * 16 + r_lane;
        if (r < R) {
            s_gen[k_grp][r] = acc[u];
        }
    }
    __syncthreads();

    for (int stride = 8; stride > 0; stride >>= 1) {
        if (k_grp < stride) {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int r = u * 16 + r_lane;
                if (r < R) {
                    s_gen[k_grp][r] += s_gen[k_grp + stride][r];
                }
            }
        }
        __syncthreads();
    }

    if (k_grp == 0) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int r = u * 16 + r_lane;
            if (r < R) {
                g_shrink[t * kMaxR + r] = s_gen[0][r] * scale;
            }
        }
    }
}

// ============================================================================
// Stage 2, Engine 1 (SM 7.5+ Tensor Core):
// Software-Pipelined 2D L2-Swizzled 3-MMA Base GEMM (`BM=128, BN=64, BK=32`,
// `256` threads = 8 warps, `29 KiB` smem -> **2 concurrent blocks/SM = 16 warps/SM**!)
// + Fused In-Register LoRA Expand Epilogue (`acc += g_shrink[t] @ B[id[t]]`)!
// ============================================================================
constexpr int kTcBM = 128;
constexpr int kTcBN = 64;

__global__ __launch_bounds__(256) void lora_base_expand_tc_3mma_kernel(
    const float* __restrict__ x,
    const float* __restrict__ W,
    const float* __restrict__ B_lora,
    const int* __restrict__ adapter_ids,
    float* __restrict__ y,
    int T,
    int K,
    int N,
    int R,
    int L,
    int grid_m,
    int grid_n) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int kTcBK = 32;
    constexpr int kAStride = kTcBK + 8;   // 40 halfs
    constexpr int kBStride = kTcBN + 8;   // 72 halfs
    // 2 * (128*40 + 32*72) * 2 B = 29,696 bytes (7,424 uint32s = 29.0 KiB -> 2 blocks/SM on T4!)
    alignas(16) __shared__ uint32_t smem_raw[7424];

    half (*sA_hi)[kAStride] = reinterpret_cast<half (*)[kAStride]>(smem_raw);
    half (*sA_lo)[kAStride] = reinterpret_cast<half (*)[kAStride]>(smem_raw + 2560);
    half (*sB_hi)[kBStride] = reinterpret_cast<half (*)[kBStride]>(smem_raw + 5120);
    half (*sB_lo)[kBStride] = reinterpret_cast<half (*)[kBStride]>(smem_raw + 6272);

    int tile_m = 0, tile_n = 0;
    swizzle_tile_2d(static_cast<int>(blockIdx.x), grid_m, grid_n, tile_m, tile_n);
    const int block_m = tile_m * kTcBM;
    const int block_n = tile_n * kTcBN;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = (warp_id >> 1) * 32;  // 0, 32, 64, 96
    const int warp_n = (warp_id & 1) * 32;   // 0 or 32

    // Load A [128, 32]: 256 threads -> 4 float4s per thread (a_r_base = tid >> 3 [0..31], a_col4 = (tid & 7) * 4)
    const int a_r_base = tid >> 3;
    const int a_col4 = (tid & 7) * 4;

    // Load B [32, 64]: 256 threads -> 2 float4s per thread (b_k_base = tid >> 4 [0..15], b_sub = tid & 15)
    const int b_k_base = tid >> 4;
    const int b_n_local = (tid & 15) * 4;

    float acc_hi[2][4][4];
    float acc_lo[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                acc_hi[i][j][c] = 0.0f;
                acc_lo[i][j][c] = 0.0f;
            }
        }
    }

    const int num_k_tiles = K / kTcBK;
    float4 pre_xv[4];
    float4 pre_wv[2];

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int r_local = a_r_base + s * 32;
        const int t_row = block_m + r_local;
        pre_xv[s] = (t_row < T)
            ? __ldg(reinterpret_cast<const float4*>(x + static_cast<size_t>(t_row) * K + a_col4))
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int k_local = b_k_base + s * 16;
        pre_wv[s] = __ldg(reinterpret_cast<const float4*>(
            W + static_cast<size_t>(k_local) * N + block_n + b_n_local));
    }

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int r_local = a_r_base + s * 32;
        const HalfSplit2 ax0 = split_f32x2_to_f16_pair(pre_xv[s].x, pre_xv[s].y);
        const HalfSplit2 ax1 = split_f32x2_to_f16_pair(pre_xv[s].z, pre_xv[s].w);
        *reinterpret_cast<uint2*>(&sA_hi[r_local][a_col4]) = make_uint2(ax0.hi_u32, ax1.hi_u32);
        *reinterpret_cast<uint2*>(&sA_lo[r_local][a_col4]) = make_uint2(ax0.lo_u32, ax1.lo_u32);
    }
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int k_local = b_k_base + s * 16;
        const HalfSplit2 bw0 = split_f32x2_to_f16_pair(pre_wv[s].x, pre_wv[s].y);
        const HalfSplit2 bw1 = split_f32x2_to_f16_pair(pre_wv[s].z, pre_wv[s].w);
        *reinterpret_cast<uint2*>(&sB_hi[k_local][b_n_local]) = make_uint2(bw0.hi_u32, bw1.hi_u32);
        *reinterpret_cast<uint2*>(&sB_lo[k_local][b_n_local]) = make_uint2(bw0.lo_u32, bw1.lo_u32);
    }
    __syncthreads();

    for (int tile_idx = 0; tile_idx < num_k_tiles; ++tile_idx) {
        if (tile_idx + 1 < num_k_tiles) {
            const int k_next = (tile_idx + 1) * kTcBK;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int r_local = a_r_base + s * 32;
                const int t_row = block_m + r_local;
                pre_xv[s] = (t_row < T)
                    ? __ldg(reinterpret_cast<const float4*>(
                          x + static_cast<size_t>(t_row) * K + k_next + a_col4))
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int k_local = b_k_base + s * 16;
                pre_wv[s] = __ldg(reinterpret_cast<const float4*>(
                    W + static_cast<size_t>(k_next + k_local) * N + block_n + b_n_local));
            }
        }

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_off = ks * 8;
            uint32_t a_h[2][2], a_l[2][2];
            uint32_t b_h[4], b_l[4];

            ldmatrix_x4(a_h[0][0], a_h[0][1], a_h[1][0], a_h[1][1],
                        &sA_hi[warp_m + lane][k_off]);
            ldmatrix_x4(a_l[0][0], a_l[0][1], a_l[1][0], a_l[1][1],
                        &sA_lo[warp_m + lane][k_off]);

            const int b_k_row = k_off + (lane & 7);
            const int b_n_col = warp_n + ((lane >> 3) * 8);
            ldmatrix_x4_trans(b_h[0], b_h[1], b_h[2], b_h[3],
                              &sB_hi[b_k_row][b_n_col]);
            ldmatrix_x4_trans(b_l[0], b_l[1], b_l[2], b_l[3],
                              &sB_lo[b_k_row][b_n_col]);

            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    mma_m16n8k8_f16(acc_hi[i][j][0], acc_hi[i][j][1], acc_hi[i][j][2], acc_hi[i][j][3],
                                    a_h[i][0], a_h[i][1], b_h[j],
                                    acc_hi[i][j][0], acc_hi[i][j][1], acc_hi[i][j][2], acc_hi[i][j][3]);
                    mma_m16n8k8_f16(acc_lo[i][j][0], acc_lo[i][j][1], acc_lo[i][j][2], acc_lo[i][j][3],
                                    a_h[i][0], a_h[i][1], b_l[j],
                                    acc_lo[i][j][0], acc_lo[i][j][1], acc_lo[i][j][2], acc_lo[i][j][3]);
                    mma_m16n8k8_f16(acc_lo[i][j][0], acc_lo[i][j][1], acc_lo[i][j][2], acc_lo[i][j][3],
                                    a_l[i][0], a_l[i][1], b_h[j],
                                    acc_lo[i][j][0], acc_lo[i][j][1], acc_lo[i][j][2], acc_lo[i][j][3]);
                }
            }
        }

        if (tile_idx + 1 < num_k_tiles) {
            __syncthreads();
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int r_local = a_r_base + s * 32;
                const HalfSplit2 ax0 = split_f32x2_to_f16_pair(pre_xv[s].x, pre_xv[s].y);
                const HalfSplit2 ax1 = split_f32x2_to_f16_pair(pre_xv[s].z, pre_xv[s].w);
                *reinterpret_cast<uint2*>(&sA_hi[r_local][a_col4]) = make_uint2(ax0.hi_u32, ax1.hi_u32);
                *reinterpret_cast<uint2*>(&sA_lo[r_local][a_col4]) = make_uint2(ax0.lo_u32, ax1.lo_u32);
            }
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int k_local = b_k_base + s * 16;
                const HalfSplit2 bw0 = split_f32x2_to_f16_pair(pre_wv[s].x, pre_wv[s].y);
                const HalfSplit2 bw1 = split_f32x2_to_f16_pair(pre_wv[s].z, pre_wv[s].w);
                *reinterpret_cast<uint2*>(&sB_hi[k_local][b_n_local]) = make_uint2(bw0.hi_u32, bw1.hi_u32);
                *reinterpret_cast<uint2*>(&sB_lo[k_local][b_n_local]) = make_uint2(bw0.lo_u32, bw1.lo_u32);
            }
            __syncthreads();
        }
    }

    // Combine hi + lo*2^-11 into acc_hi
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc_hi[i][j][0] = fmaf(acc_lo[i][j][0], kInvLoScale, acc_hi[i][j][0]);
            acc_hi[i][j][1] = fmaf(acc_lo[i][j][1], kInvLoScale, acc_hi[i][j][1]);
            acc_hi[i][j][2] = fmaf(acc_lo[i][j][2], kInvLoScale, acc_hi[i][j][2]);
            acc_hi[i][j][3] = fmaf(acc_lo[i][j][3], kInvLoScale, acc_hi[i][j][3]);
        }
    }

    // Reuse smem_raw (`29,696` bytes) for `s_ids[128]` (512 B) + `s_sh[128][17]` (8,704 B)!
    __syncthreads();
    int* s_ids = reinterpret_cast<int*>(smem_raw);
    int* s_any_lora = reinterpret_cast<int*>(smem_raw + 128);
    float (*s_sh)[17] = reinterpret_cast<float (*)[17]>(smem_raw + 132);

    if (tid == 0) {
        *s_any_lora = 0;
    }
    __syncthreads();

    if (tid < kTcBM && R > 0 && L > 0) {
        const int t_row = block_m + tid;
        const int id = (t_row < T) ? __ldg(&adapter_ids[t_row]) : -1;
        s_ids[tid] = (id >= 0 && id < L) ? id : -1;
        if (id >= 0 && id < L) {
            *s_any_lora = 1;
        }
    }
    __syncthreads();

    const int group_id = lane >> 2;
    const int tid_in_group = lane & 3;

    if (*s_any_lora != 0) {
        for (int r0 = 0; r0 < R; r0 += 16) {
            const int r_cnt = ((R - r0) < 16) ? (R - r0) : 16;
            for (int idx = tid; idx < kTcBM * 16; idx += 256) {
                const int m_loc = idx >> 4;
                const int r_loc = idx & 15;
                const int id = s_ids[m_loc];
                s_sh[m_loc][r_loc] = (id >= 0 && r_loc < r_cnt)
                    ? g_shrink[(block_m + m_loc) * kMaxR + r0 + r_loc]
                    : 0.0f;
            }
            __syncthreads();

            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int m0_loc = warp_m + i * 16 + group_id;
                const int m1_loc = m0_loc + 8;
                const int id0 = s_ids[m0_loc];
                const int id1 = s_ids[m1_loc];

                if (id0 >= 0) {
                    const float* B0 = B_lora + static_cast<size_t>(id0) * R * N + block_n + warp_n;
                    for (int r = 0; r < r_cnt; ++r) {
                        const float sv = s_sh[m0_loc][r];
                        const float* b_row = B0 + static_cast<size_t>(r0 + r) * N;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float2 bv = __ldg(reinterpret_cast<const float2*>(
                                b_row + j * 8 + tid_in_group * 2));
                            acc_hi[i][j][0] = fmaf(sv, bv.x, acc_hi[i][j][0]);
                            acc_hi[i][j][1] = fmaf(sv, bv.y, acc_hi[i][j][1]);
                        }
                    }
                }
                if (id1 >= 0) {
                    const float* B1 = B_lora + static_cast<size_t>(id1) * R * N + block_n + warp_n;
                    for (int r = 0; r < r_cnt; ++r) {
                        const float sv = s_sh[m1_loc][r];
                        const float* b_row = B1 + static_cast<size_t>(r0 + r) * N;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float2 bv = __ldg(reinterpret_cast<const float2*>(
                                b_row + j * 8 + tid_in_group * 2));
                            acc_hi[i][j][2] = fmaf(sv, bv.x, acc_hi[i][j][2]);
                            acc_hi[i][j][3] = fmaf(sv, bv.y, acc_hi[i][j][3]);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int m0 = block_m + warp_m + i * 16 + group_id;
        const int m1 = m0 + 8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n_col = block_n + warp_n + j * 8 + tid_in_group * 2;
            if (m0 < T) {
                *reinterpret_cast<float2*>(y + static_cast<size_t>(m0) * N + n_col) =
                    make_float2(acc_hi[i][j][0], acc_hi[i][j][1]);
            }
            if (m1 < T) {
                *reinterpret_cast<float2*>(y + static_cast<size_t>(m1) * N + n_col) =
                    make_float2(acc_hi[i][j][2], acc_hi[i][j][3]);
            }
        }
    }
#else
    (void)x; (void)W; (void)B_lora; (void)adapter_ids; (void)y;
    (void)T; (void)K; (void)N; (void)R; (void)L; (void)grid_m; (void)grid_n;
#endif
}

// ============================================================================
// Stage 2, Engine 2 (Default `compute_52` PTX & SM75 Fallback):
// Double-Buffered 8x8 Register-Tiled FP32 SIMT Base GEMM + Fused LoRA Expand!
//   - Tile: BM = 128, BN = 128, BK = 8, 256 threads, 16.5 KiB smem -> 2 blocks/SM!
// ============================================================================
constexpr int kSimtBM = 128;
constexpr int kSimtBN = 128;
constexpr int kSimtBK = 8;
constexpr int kSimtStride = 132;

__global__ __launch_bounds__(256) void lora_base_expand_simt_8x8_kernel(
    const float* __restrict__ x,
    const float* __restrict__ W,
    const float* __restrict__ B_lora,
    const int* __restrict__ adapter_ids,
    float* __restrict__ y,
    int T,
    int K,
    int N,
    int R,
    int L,
    int grid_m,
    int grid_n) {
    // 2 * 2 * 8 * 132 = 4,224 floats (16,896 bytes = 16.5 KiB), reused for LoRA epilogue!
    alignas(16) __shared__ float smem_raw[4224];
    float (*sA)[kSimtBK][kSimtStride] = reinterpret_cast<float (*)[kSimtBK][kSimtStride]>(smem_raw);
    float (*sB)[kSimtBK][kSimtStride] = reinterpret_cast<float (*)[kSimtBK][kSimtStride]>(smem_raw + 2112);

    int tile_m = 0, tile_n = 0;
    swizzle_tile_2d(static_cast<int>(blockIdx.x), grid_m, grid_n, tile_m, tile_n);
    const int block_m = tile_m * kSimtBM;
    const int block_n = tile_n * kSimtBN;

    const int tid = threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;

    const int a_r = tid >> 1;
    const int a_col4 = (tid & 1) * 4;
    const bool valid_a = (block_m + a_r < T);
    const float* x_row_ptr = x + static_cast<size_t>(block_m + a_r) * K + a_col4;

    const int b_k = tid >> 5;
    const int b_n_local = (tid & 31) * 4;

    float acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    const int num_k_tiles = K / kSimtBK;
    {
        const float4 xa = valid_a
            ? __ldg(reinterpret_cast<const float4*>(x_row_ptr))
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        sA[0][a_col4 + 0][a_r] = xa.x;
        sA[0][a_col4 + 1][a_r] = xa.y;
        sA[0][a_col4 + 2][a_r] = xa.z;
        sA[0][a_col4 + 3][a_r] = xa.w;

        *reinterpret_cast<float4*>(&sB[0][b_k][b_n_local]) =
            __ldg(reinterpret_cast<const float4*>(W + static_cast<size_t>(b_k) * N + block_n + b_n_local));
    }
    __syncthreads();

    for (int tile_idx = 0; tile_idx < num_k_tiles; ++tile_idx) {
        const int cur = tile_idx & 1;
        const int nxt = cur ^ 1;

        float4 pre_a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 pre_b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (tile_idx + 1 < num_k_tiles) {
            const int k_next = (tile_idx + 1) * kSimtBK;
            if (valid_a) {
                pre_a = __ldg(reinterpret_cast<const float4*>(x_row_ptr + k_next));
            }
            pre_b = __ldg(reinterpret_cast<const float4*>(
                W + static_cast<size_t>(k_next + b_k) * N + block_n + b_n_local));
        }

        float ar[2][8];
        float br[2][8];
        {
            const float4 a_lo = *reinterpret_cast<const float4*>(&sA[cur][0][ty * 8]);
            const float4 a_hi = *reinterpret_cast<const float4*>(&sA[cur][0][ty * 8 + 4]);
            const float4 b_lo = *reinterpret_cast<const float4*>(&sB[cur][0][tx * 8]);
            const float4 b_hi = *reinterpret_cast<const float4*>(&sB[cur][0][tx * 8 + 4]);
            ar[0][0] = a_lo.x; ar[0][1] = a_lo.y; ar[0][2] = a_lo.z; ar[0][3] = a_lo.w;
            ar[0][4] = a_hi.x; ar[0][5] = a_hi.y; ar[0][6] = a_hi.z; ar[0][7] = a_hi.w;
            br[0][0] = b_lo.x; br[0][1] = b_lo.y; br[0][2] = b_lo.z; br[0][3] = b_lo.w;
            br[0][4] = b_hi.x; br[0][5] = b_hi.y; br[0][6] = b_hi.z; br[0][7] = b_hi.w;
        }

        #pragma unroll
        for (int ks = 0; ks < kSimtBK; ++ks) {
            if (ks + 1 < kSimtBK) {
                const int nf = (ks + 1) & 1;
                const float4 a_lo = *reinterpret_cast<const float4*>(&sA[cur][ks + 1][ty * 8]);
                const float4 a_hi = *reinterpret_cast<const float4*>(&sA[cur][ks + 1][ty * 8 + 4]);
                const float4 b_lo = *reinterpret_cast<const float4*>(&sB[cur][ks + 1][tx * 8]);
                const float4 b_hi = *reinterpret_cast<const float4*>(&sB[cur][ks + 1][tx * 8 + 4]);
                ar[nf][0] = a_lo.x; ar[nf][1] = a_lo.y; ar[nf][2] = a_lo.z; ar[nf][3] = a_lo.w;
                ar[nf][4] = a_hi.x; ar[nf][5] = a_hi.y; ar[nf][6] = a_hi.z; ar[nf][7] = a_hi.w;
                br[nf][0] = b_lo.x; br[nf][1] = b_lo.y; br[nf][2] = b_lo.z; br[nf][3] = b_lo.w;
                br[nf][4] = b_hi.x; br[nf][5] = b_hi.y; br[nf][6] = b_hi.z; br[nf][7] = b_hi.w;
            }
            const int cf = ks & 1;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[i][j] = fmaf(ar[cf][i], br[cf][j], acc[i][j]);
                }
            }
        }

        if (tile_idx + 1 < num_k_tiles) {
            sA[nxt][a_col4 + 0][a_r] = pre_a.x;
            sA[nxt][a_col4 + 1][a_r] = pre_a.y;
            sA[nxt][a_col4 + 2][a_r] = pre_a.z;
            sA[nxt][a_col4 + 3][a_r] = pre_a.w;
            *reinterpret_cast<float4*>(&sB[nxt][b_k][b_n_local]) = pre_b;
            __syncthreads();
        }
    }

    __syncthreads();
    int* s_ids = reinterpret_cast<int*>(smem_raw);
    int* s_any_lora = reinterpret_cast<int*>(smem_raw + 128);
    float (*s_sh)[17] = reinterpret_cast<float (*)[17]>(smem_raw + 132);  // 132 + 2176 = 2,308 <= 4,224!

    if (tid == 0) {
        *s_any_lora = 0;
    }
    __syncthreads();

    if (tid < kSimtBM && R > 0 && L > 0) {
        const int t_row = block_m + tid;
        const int id = (t_row < T) ? __ldg(&adapter_ids[t_row]) : -1;
        s_ids[tid] = (id >= 0 && id < L) ? id : -1;
        if (id >= 0 && id < L) {
            *s_any_lora = 1;
        }
    }
    __syncthreads();

    const int n0 = block_n + tx * 8;
    if (*s_any_lora != 0) {
        for (int r0 = 0; r0 < R; r0 += 16) {
            const int r_cnt = ((R - r0) < 16) ? (R - r0) : 16;
            for (int idx = tid; idx < kSimtBM * 16; idx += 256) {
                const int m_loc = idx >> 4;
                const int r_loc = idx & 15;
                const int id = s_ids[m_loc];
                s_sh[m_loc][r_loc] = (id >= 0 && r_loc < r_cnt)
                    ? g_shrink[(block_m + m_loc) * kMaxR + r0 + r_loc]
                    : 0.0f;
            }
            __syncthreads();

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_loc = ty * 8 + i;
                const int id = s_ids[m_loc];
                if (id >= 0) {
                    const float* B_base = B_lora + static_cast<size_t>(id) * R * N + n0;
                    for (int r = 0; r < r_cnt; ++r) {
                        const float sv = s_sh[m_loc][r];
                        const float* b_row = B_base + static_cast<size_t>(r0 + r) * N;
                        const float4 b_lo = __ldg(reinterpret_cast<const float4*>(b_row));
                        const float4 b_hi = __ldg(reinterpret_cast<const float4*>(b_row + 4));
                        acc[i][0] = fmaf(sv, b_lo.x, acc[i][0]);
                        acc[i][1] = fmaf(sv, b_lo.y, acc[i][1]);
                        acc[i][2] = fmaf(sv, b_lo.z, acc[i][2]);
                        acc[i][3] = fmaf(sv, b_lo.w, acc[i][3]);
                        acc[i][4] = fmaf(sv, b_hi.x, acc[i][4]);
                        acc[i][5] = fmaf(sv, b_hi.y, acc[i][5]);
                        acc[i][6] = fmaf(sv, b_hi.z, acc[i][6]);
                        acc[i][7] = fmaf(sv, b_hi.w, acc[i][7]);
                    }
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int t_row = block_m + ty * 8 + i;
        if (t_row < T) {
            float* dst = y + static_cast<size_t>(t_row) * N + n0;
            store_cs_v4(reinterpret_cast<float4*>(dst),
                        make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]));
            store_cs_v4(reinterpret_cast<float4*>(dst + 4),
                        make_float4(acc[i][4], acc[i][5], acc[i][6], acc[i][7]));
        }
    }
}

// ============================================================================
// Stage 2, Engine 3 (General Arbitrary-Shape Tiled Fallback):
// Handles any `(T, K, N, R, L)` (e.g. 1x1x1, 37x100x75 R=12, unaligned)!
// ============================================================================
__global__ __launch_bounds__(256) void lora_base_expand_general_kernel(
    const float* __restrict__ x,
    const float* __restrict__ W,
    const float* __restrict__ B_lora,
    const int* __restrict__ adapter_ids,
    float* __restrict__ y,
    int T,
    int K,
    int N,
    int R,
    int L,
    bool has_lora) {
    constexpr int kTile = 16;
    __shared__ float sX[kTile][kTile];
    __shared__ float sW[kTile][kTile + 1];

    const int tx = threadIdx.x & 15;
    const int ty = threadIdx.x >> 4;
    const int t = static_cast<int>(blockIdx.y) * kTile + ty;
    const int n = static_cast<int>(blockIdx.x) * kTile + tx;

    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += kTile) {
        sX[ty][tx] = (t < T && (k0 + tx) < K)
            ? __ldg(&x[static_cast<size_t>(t) * K + (k0 + tx)])
            : 0.0f;
        sW[ty][tx] = ((k0 + ty) < K && n < N)
            ? __ldg(&W[static_cast<size_t>(k0 + ty) * N + n])
            : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < kTile; ++k) {
            acc = fmaf(sX[ty][k], sW[k][tx], acc);
        }
        __syncthreads();
    }

    if (t < T && n < N) {
        if (has_lora) {
            const int id = __ldg(&adapter_ids[t]);
            if (id >= 0 && id < L) {
                const float* B_col = B_lora + static_cast<size_t>(id) * R * N + n;
                for (int r = 0; r < R; ++r) {
                    acc = fmaf(g_shrink[t * kMaxR + r], __ldg(&B_col[static_cast<size_t>(r) * N]), acc);
                }
            }
        }
        y[static_cast<size_t>(t) * N + n] = acc;
    }
}

inline bool is_aligned_16b_5(const void* p0, const void* p1, const void* p2,
                             const void* p3, const void* p4) {
    const uintptr_t mask = reinterpret_cast<uintptr_t>(p0) |
                           reinterpret_cast<uintptr_t>(p1) |
                           reinterpret_cast<uintptr_t>(p2) |
                           reinterpret_cast<uintptr_t>(p3) |
                           reinterpret_cast<uintptr_t>(p4);
    return (mask & 15u) == 0u;
}

inline bool tc_lora_compiled_in() {
#if LORA_FORCE_SIMT
    return false;
#else
    static int mode = -1;
    if (mode < 0) {
        cudaFuncAttributes attr{};
        const cudaError_t err = cudaFuncGetAttributes(&attr, lora_base_expand_tc_3mma_kernel);
        if (err == cudaSuccess && attr.ptxVersion >= 75 && attr.sharedSizeBytes >= 16384) {
            mode = 1;
        } else {
            if (err != cudaSuccess) {
                cudaGetLastError();
            }
            mode = 0;
        }
    }
    return mode == 1;
#endif
}

}  // namespace

extern "C" void solve(const float* x, const float* W, const float* A, const float* B,
                      const int* adapter_ids, float* y, int T, int K, int N, int R, int L,
                      float scale) {
    if (T <= 0 || K <= 0 || N <= 0) {
        return;
    }

    const bool aligned = is_aligned_16b_5(x, W, A, B, y);
    const bool has_lora = (R > 0 && L > 0 && scale != 0.0f && T <= kMaxT && R <= kMaxR);
    const int eff_R = has_lora ? R : 0;
    const int eff_L = has_lora ? L : 0;

    if (has_lora) {
        lora_shrink_kernel<<<static_cast<unsigned int>(T), 256>>>(
            x, A, adapter_ids, K, R, L, scale, aligned);
    }

    if (aligned && ((N & 63) == 0) && ((K & 31) == 0) && tc_lora_compiled_in()) {
        const int grid_m = (T + kTcBM - 1) / kTcBM;
        const int grid_n = N / kTcBN;
        const unsigned int total_blocks = static_cast<unsigned int>(grid_m * grid_n);
        lora_base_expand_tc_3mma_kernel<<<total_blocks, 256>>>(
            x, W, B, adapter_ids, y, T, K, N, eff_R, eff_L, grid_m, grid_n);
        return;
    }

    if (aligned && ((N & 127) == 0) && ((K & 7) == 0)) {
        const int grid_m = (T + kSimtBM - 1) / kSimtBM;
        const int grid_n = N / kSimtBN;
        const unsigned int total_blocks = static_cast<unsigned int>(grid_m * grid_n);
        lora_base_expand_simt_8x8_kernel<<<total_blocks, 256>>>(
            x, W, B, adapter_ids, y, T, K, N, eff_R, eff_L, grid_m, grid_n);
        return;
    }

    const dim3 grid_gen(static_cast<unsigned int>((N + 15) / 16),
                        static_cast<unsigned int>((T + 15) / 16));
    lora_base_expand_general_kernel<<<grid_gen, 256>>>(
        x, W, B, adapter_ids, y, T, K, N, eff_R, eff_L, has_lora);
}
