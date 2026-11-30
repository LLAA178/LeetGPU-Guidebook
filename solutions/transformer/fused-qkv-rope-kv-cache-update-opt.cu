#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

#ifndef QKV_FORCE_SIMT
#define QKV_FORCE_SIMT 0
#endif

#ifndef QKV_CARVEOUT
#define QKV_CARVEOUT -1
#endif

#ifndef QKV_THREADS
#define QKV_THREADS 128
#endif

#ifndef QKV_SKIP_V_EPI
#define QKV_SKIP_V_EPI 1
#endif

namespace {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
__device__ __forceinline__ void store_cs_v2(float2* ptr, float2 v) {
    asm volatile("st.global.cs.v2.f32 [%0], {%1, %2};"
                 :
                 : "l"(ptr), "f"(v.x), "f"(v.y)
                 : "memory");
}
#endif

__device__ __forceinline__ void store_cs_v4(float4* ptr, float4 v) {
#ifdef __CUDA_ARCH__
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
#else
    *ptr = v;
#endif
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)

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

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k8_f16(float& d0, float& d1, float& d2, float& d3,
                                                uint32_t a0, uint32_t a1, uint32_t b0,
                                                float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(b0), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

#endif

constexpr int kPairedBM = 64;
__device__ unsigned int g_qkv_dir = 0u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
constexpr int kTcPairedBN = 64;
constexpr int kTcEpiStride = 68;
#endif

#if QKV_THREADS == 256
// ============================================================================
// 256-Thread (`8` warps = `4 M x 2 N`) + `BK = 32` + 1-Pass `[64][68]` Epilogue!
// - `19,456 B` smem (`<= 32 KiB`), `<= 80` registers (`3` CTAs/SM register budget!).
// - `BK = 32` (half the `__syncthreads()` of `qkv_v2`), `2` `float4` loads of `A` and
//   `2` `float4` loads of `B` per thread, AND 1-pass `[64][68]` epilogue (`17,408 B <= 19,456 B`)!
// - For V heads (`head_id >= H_q + H_kv`), skips the `s_epi` shared-memory roundtrip &
//   `__syncthreads()` completely and writes `float2` / `float4` directly!
// ============================================================================
__global__ __launch_bounds__(256) void qkv_rope_tc_3mma_paired_kernel(
    const float* __restrict__ x,
    const float* __restrict__ W_qkv,
    const float* __restrict__ cos_sin_cache,
    const int* __restrict__ positions,
    float* __restrict__ K_cache,
    float* __restrict__ V_cache,
    float* __restrict__ Q_out,
    int B,
    int d_model,
    int H_q,
    int H_kv,
    int D,
    int S_max,
    int N_total,
    int chunks_per_head) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int kTcBK = 32;
    constexpr int kAStride = kTcBK + 8;       // 40 halfs
    constexpr int kBStride = kTcPairedBN + 8; // 72 halfs
    alignas(16) __shared__ uint32_t smem_raw[4864];  // 19,456 bytes

    half (*sA_hi)[kAStride] = reinterpret_cast<half (*)[kAStride]>(smem_raw);
    half (*sA_lo)[kAStride] = reinterpret_cast<half (*)[kAStride]>(smem_raw + 1280);
    half (*sB_hi)[kBStride] = reinterpret_cast<half (*)[kBStride]>(smem_raw + 2560);
    half (*sB_lo)[kBStride] = reinterpret_cast<half (*)[kBStride]>(smem_raw + 3712);

    const int tid = threadIdx.x;     // 0..255
    const int warp_id = tid >> 5;    // 0..7
    const int lane = tid & 31;
    const int warp_m = (warp_id >> 1) * 16;  // 0, 16, 32, 48
    const int warp_n = (warp_id & 1) * 32;   // 0, 32

    const int block_m = static_cast<int>(blockIdx.y) * kPairedBM;
    const int pair_block = static_cast<int>(blockIdx.x);
    const int head_id = pair_block / chunks_per_head;
    const int chunk_id = pair_block - head_id * chunks_per_head;
    const int j0 = chunk_id * 32;
    const int half_D = D >> 1;

    // Load A [64, 32]: 256 threads -> 2 float4s per thread (`a_r_base = tid >> 3` [0..31], `a_col4 = (tid & 7)*4`)
    const int a_r_base = tid >> 3;
    const int a_col4 = (tid & 7) * 4;

    // Load B [32, 64]: 256 threads -> 2 float4s per thread (`b_k_base = tid >> 4` [0..15], `b_sub = tid & 15`)
    const int b_k_base = tid >> 4;
    const int b_sub = tid & 15;
    const int b_n_local = b_sub * 4;
    const size_t w_col_off =
        static_cast<size_t>(head_id) * D + j0 +
        ((b_sub < 8) ? (b_sub * 4) : (half_D + (b_sub - 8) * 4));

    float acc[4][4];
    float acc_lo[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            acc[j][c] = 0.0f;
            acc_lo[j][c] = 0.0f;
        }
    }

    const int a_row_lm = warp_m + (lane & 15);
    const int a_col_lm_base = (lane >> 4) * 8;

    for (int k_tile = 0; k_tile < d_model; k_tile += kTcBK) {
        const int k_a = k_tile + a_col4;
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int r_local = a_r_base + s * 32;
            const int b_row = block_m + r_local;
            float4 xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (b_row < B) {
                xv = __ldg(reinterpret_cast<const float4*>(
                    x + static_cast<size_t>(b_row) * d_model + k_a));
            }
            const HalfSplit2 sp0 = split_f32x2_to_f16_pair(xv.x, xv.y);
            const HalfSplit2 sp1 = split_f32x2_to_f16_pair(xv.z, xv.w);
            *reinterpret_cast<uint2*>(&sA_hi[r_local][a_col4]) = make_uint2(sp0.hi_u32, sp1.hi_u32);
            *reinterpret_cast<uint2*>(&sA_lo[r_local][a_col4]) = make_uint2(sp0.lo_u32, sp1.lo_u32);
        }

        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int k_local = b_k_base + s * 16;
            const int k_w = k_tile + k_local;
            const float4 wv = __ldg(reinterpret_cast<const float4*>(
                W_qkv + static_cast<size_t>(k_w) * N_total + w_col_off));
            const HalfSplit2 sp0 = split_f32x2_to_f16_pair(wv.x, wv.y);
            const HalfSplit2 sp1 = split_f32x2_to_f16_pair(wv.z, wv.w);
            *reinterpret_cast<uint2*>(&sB_hi[k_local][b_n_local]) = make_uint2(sp0.hi_u32, sp1.hi_u32);
            *reinterpret_cast<uint2*>(&sB_lo[k_local][b_n_local]) = make_uint2(sp0.lo_u32, sp1.lo_u32);
        }
        __syncthreads();

        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            uint32_t a_hi_p[2][2], a_lo_p[2][2];
            const int a_col_lm = kh * 16 + a_col_lm_base;
            ldmatrix_x4(a_hi_p[0][0], a_hi_p[0][1], a_hi_p[1][0], a_hi_p[1][1],
                        &sA_hi[a_row_lm][a_col_lm]);
            ldmatrix_x4(a_lo_p[0][0], a_lo_p[0][1], a_lo_p[1][0], a_lo_p[1][1],
                        &sA_lo[a_row_lm][a_col_lm]);

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int k_off = kh * 16 + ks * 8;
                uint32_t b_hi[4], b_lo[4];
                const int b_k_row = k_off + (lane & 7);
                const int b_n_col = warp_n + ((lane >> 3) * 8);
                ldmatrix_x4_trans(b_hi[0], b_hi[1], b_hi[2], b_hi[3], &sB_hi[b_k_row][b_n_col]);
                ldmatrix_x4_trans(b_lo[0], b_lo[1], b_lo[2], b_lo[3], &sB_lo[b_k_row][b_n_col]);

                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    mma_m16n8k8_f16(acc[j][0], acc[j][1], acc[j][2], acc[j][3],
                                    a_hi_p[ks][0], a_hi_p[ks][1], b_hi[j],
                                    acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
                    mma_m16n8k8_f16(acc_lo[j][0], acc_lo[j][1], acc_lo[j][2], acc_lo[j][3],
                                    a_hi_p[ks][0], a_hi_p[ks][1], b_lo[j],
                                    acc_lo[j][0], acc_lo[j][1], acc_lo[j][2], acc_lo[j][3]);
                    mma_m16n8k8_f16(acc_lo[j][0], acc_lo[j][1], acc_lo[j][2], acc_lo[j][3],
                                    a_lo_p[ks][0], a_lo_p[ks][1], b_hi[j],
                                    acc_lo[j][0], acc_lo[j][1], acc_lo[j][2], acc_lo[j][3]);
                }
            }
        }
        __syncthreads();
    }

    const int group_id = lane >> 2;
    const int tid_in_group = lane & 3;

    if (QKV_SKIP_V_EPI && head_id >= H_q + H_kv) {
        // Direct register writeout for V heads (skips `s_epi` write + `__syncthreads()` + `s_epi` read!)
        const int h_v = head_id - (H_q + H_kv);
        const int r0 = block_m + warp_m + group_id;
        const int r1 = r0 + 8;
        const int d_half_off = (warp_id & 1) ? half_D : 0;
        const int pos0 = (r0 < B) ? __ldg(&positions[r0]) : 0;
        const int pos1 = (r1 < B) ? __ldg(&positions[r1]) : 0;
        float* dst_v0 = V_cache + ((static_cast<size_t>(r0) * H_kv + h_v) * S_max + pos0) * D + d_half_off + j0;
        float* dst_v1 = V_cache + ((static_cast<size_t>(r1) * H_kv + h_v) * S_max + pos1) * D + d_half_off + j0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c_off = j * 8 + tid_in_group * 2;
            if (r0 < B) {
                *reinterpret_cast<float2*>(dst_v0 + c_off) = make_float2(
                    fmaf(acc_lo[j][0], kInvLoScale, acc[j][0]),
                    fmaf(acc_lo[j][1], kInvLoScale, acc[j][1]));
            }
            if (r1 < B) {
                *reinterpret_cast<float2*>(dst_v1 + c_off) = make_float2(
                    fmaf(acc_lo[j][2], kInvLoScale, acc[j][2]),
                    fmaf(acc_lo[j][3], kInvLoScale, acc[j][3]));
            }
        }
        return;
    }

    // 1-pass `[64][68]` epilogue in `17,408 B <= 19,456 B`!
    float (*s_epi)[kTcEpiStride] = reinterpret_cast<float (*)[kTcEpiStride]>(smem_raw);
    {
        const int r0 = warp_m + group_id;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c0 = warp_n + j * 8 + tid_in_group * 2;
            *reinterpret_cast<float2*>(&s_epi[r0][c0]) = make_float2(
                fmaf(acc_lo[j][0], kInvLoScale, acc[j][0]),
                fmaf(acc_lo[j][1], kInvLoScale, acc[j][1]));
            *reinterpret_cast<float2*>(&s_epi[r1][c0]) = make_float2(
                fmaf(acc_lo[j][2], kInvLoScale, acc[j][2]),
                fmaf(acc_lo[j][3], kInvLoScale, acc[j][3]));
        }
    }
    __syncthreads();

    // 256 threads -> `r_step = tid >> 3` [0..31], `j_local = (tid & 7)*4` [0..28] -> 2 steps of 32 rows!
    const int r_step = tid >> 3;
    const int j_local = (tid & 7) * 4;
    const int j = j0 + j_local;

    if (head_id < H_q + H_kv) {
        const bool is_q = (head_id < H_q);
        const int h_idx = is_q ? head_id : (head_id - H_q);
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int m_local = r_step + s * 32;
            const int b = block_m + m_local;
            if (b < B) {
                const int pos = __ldg(&positions[b]);
                const size_t cs_base = static_cast<size_t>(pos) * static_cast<size_t>(D);
                const float4 cv = __ldg(reinterpret_cast<const float4*>(cos_sin_cache + cs_base + j));
                const float4 sv = __ldg(reinterpret_cast<const float4*>(cos_sin_cache + cs_base + half_D + j));
                const float4 t1 = *reinterpret_cast<const float4*>(&s_epi[m_local][j_local]);
                const float4 t2 = *reinterpret_cast<const float4*>(&s_epi[m_local][32 + j_local]);
                const float4 r1 = make_float4(
                    t1.x * cv.x - t2.x * sv.x, t1.y * cv.y - t2.y * sv.y,
                    t1.z * cv.z - t2.z * sv.z, t1.w * cv.w - t2.w * sv.w);
                const float4 r2 = make_float4(
                    t2.x * cv.x + t1.x * sv.x, t2.y * cv.y + t1.y * sv.y,
                    t2.z * cv.z + t1.z * sv.z, t2.w * cv.w + t1.w * sv.w);
                float* dst_head = is_q
                    ? (Q_out + (static_cast<size_t>(b) * H_q + h_idx) * D)
                    : (K_cache + ((static_cast<size_t>(b) * H_kv + h_idx) * S_max + pos) * D);
                store_cs_v4(reinterpret_cast<float4*>(dst_head + j), r1);
                store_cs_v4(reinterpret_cast<float4*>(dst_head + half_D + j), r2);
            }
        }
    } else {
        const int h_v = head_id - (H_q + H_kv);
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int m_local = r_step + s * 32;
            const int b = block_m + m_local;
            if (b < B) {
                const int pos = __ldg(&positions[b]);
                const float4 v1 = *reinterpret_cast<const float4*>(&s_epi[m_local][j_local]);
                const float4 v2 = *reinterpret_cast<const float4*>(&s_epi[m_local][32 + j_local]);
                float* dst_v = V_cache + ((static_cast<size_t>(b) * H_kv + h_v) * S_max + pos) * D;
                store_cs_v4(reinterpret_cast<float4*>(dst_v + j), v1);
                store_cs_v4(reinterpret_cast<float4*>(dst_v + half_D + j), v2);
            }
        }
    }
#else
    (void)x; (void)W_qkv; (void)cos_sin_cache; (void)positions;
    (void)K_cache; (void)V_cache; (void)Q_out; (void)B; (void)d_model;
    (void)H_q; (void)H_kv; (void)D; (void)S_max; (void)N_total; (void)chunks_per_head;
    (void)g_qkv_dir;
#endif
}
#else
// 128-Thread version with direct V writeout + optional carveout!
__global__ __launch_bounds__(128) void qkv_rope_tc_3mma_paired_kernel(
    const float* __restrict__ x,
    const float* __restrict__ W_qkv,
    const float* __restrict__ cos_sin_cache,
    const int* __restrict__ positions,
    float* __restrict__ K_cache,
    float* __restrict__ V_cache,
    float* __restrict__ Q_out,
    int B,
    int d_model,
    int H_q,
    int H_kv,
    int D,
    int S_max,
    int N_total,
    int chunks_per_head) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int kTcBK = 32;
    constexpr int kAStride = kTcBK + 8;
    constexpr int kBStride = kTcPairedBN + 8;
    alignas(16) __shared__ uint32_t smem_raw[4864];

    half (*sA_hi)[kAStride] = reinterpret_cast<half (*)[kAStride]>(smem_raw);
    half (*sA_lo)[kAStride] = reinterpret_cast<half (*)[kAStride]>(smem_raw + 1280);
    half (*sB_hi)[kBStride] = reinterpret_cast<half (*)[kBStride]>(smem_raw + 2560);
    half (*sB_lo)[kBStride] = reinterpret_cast<half (*)[kBStride]>(smem_raw + 3712);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = (warp_id >> 1) * 32;
    const int warp_n = (warp_id & 1) * 32;

    const int block_m = static_cast<int>(blockIdx.y) * kPairedBM;
    const int pair_block = static_cast<int>(blockIdx.x);
    const int head_id = pair_block / chunks_per_head;
    const int chunk_id = pair_block - head_id * chunks_per_head;
    const int j0 = chunk_id * 32;
    const int half_D = D >> 1;

    const int a_r_base = tid >> 3;
    const int a_col4 = (tid & 7) * 4;
    const int b_k_base = tid >> 4;
    const int b_sub = tid & 15;
    const int b_n_local = b_sub * 4;
    const size_t w_col_off =
        static_cast<size_t>(head_id) * D + j0 +
        ((b_sub < 8) ? (b_sub * 4) : (half_D + (b_sub - 8) * 4));

    float acc[2][4][4] = {};
    float acc_lo[2][4][4] = {};

    const unsigned int rev = g_qkv_dir & 1u;
    const int num_tiles = d_model / kTcBK;
    const int k_start = rev ? ((num_tiles - 1) * kTcBK) : 0;
    const int k_step = rev ? -kTcBK : kTcBK;

    for (int t = 0, k_tile = k_start; t < num_tiles; ++t, k_tile += k_step) {
        const int k_a = k_tile + a_col4;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int r_local = a_r_base + s * 16;
            const int b_row = block_m + r_local;
            float4 xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (b_row < B) {
                xv = __ldg(reinterpret_cast<const float4*>(x + static_cast<size_t>(b_row) * d_model + k_a));
            }
            const HalfSplit2 sp0 = split_f32x2_to_f16_pair(xv.x, xv.y);
            const HalfSplit2 sp1 = split_f32x2_to_f16_pair(xv.z, xv.w);
            *reinterpret_cast<uint2*>(&sA_hi[r_local][a_col4]) = make_uint2(sp0.hi_u32, sp1.hi_u32);
            *reinterpret_cast<uint2*>(&sA_lo[r_local][a_col4]) = make_uint2(sp0.lo_u32, sp1.lo_u32);
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int k_local = b_k_base + s * 8;
            const int k_w = k_tile + k_local;
            const float4 wv = __ldg(reinterpret_cast<const float4*>(
                W_qkv + static_cast<size_t>(k_w) * N_total + w_col_off));
            const HalfSplit2 sp0 = split_f32x2_to_f16_pair(wv.x, wv.y);
            const HalfSplit2 sp1 = split_f32x2_to_f16_pair(wv.z, wv.w);
            *reinterpret_cast<uint2*>(&sB_hi[k_local][b_n_local]) = make_uint2(sp0.hi_u32, sp1.hi_u32);
            *reinterpret_cast<uint2*>(&sB_lo[k_local][b_n_local]) = make_uint2(sp0.lo_u32, sp1.lo_u32);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_off = ks * 8;
            uint32_t a_hi[2][2], a_lo[2][2], b_hi[4], b_lo[4];
            ldmatrix_x4(a_hi[0][0], a_hi[0][1], a_hi[1][0], a_hi[1][1], &sA_hi[warp_m + lane][k_off]);
            ldmatrix_x4(a_lo[0][0], a_lo[0][1], a_lo[1][0], a_lo[1][1], &sA_lo[warp_m + lane][k_off]);
            const int b_k_row = k_off + (lane & 7);
            const int b_n_col = warp_n + ((lane >> 3) * 8);
            ldmatrix_x4_trans(b_hi[0], b_hi[1], b_hi[2], b_hi[3], &sB_hi[b_k_row][b_n_col]);
            ldmatrix_x4_trans(b_lo[0], b_lo[1], b_lo[2], b_lo[3], &sB_lo[b_k_row][b_n_col]);
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    mma_m16n8k8_f16(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3],
                                    a_hi[i][0], a_hi[i][1], b_hi[j],
                                    acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]);
                    mma_m16n8k8_f16(acc_lo[i][j][0], acc_lo[i][j][1], acc_lo[i][j][2], acc_lo[i][j][3],
                                    a_hi[i][0], a_hi[i][1], b_lo[j],
                                    acc_lo[i][j][0], acc_lo[i][j][1], acc_lo[i][j][2], acc_lo[i][j][3]);
                    mma_m16n8k8_f16(acc_lo[i][j][0], acc_lo[i][j][1], acc_lo[i][j][2], acc_lo[i][j][3],
                                    a_lo[i][0], a_lo[i][1], b_hi[j],
                                    acc_lo[i][j][0], acc_lo[i][j][1], acc_lo[i][j][2], acc_lo[i][j][3]);
                }
            }
        }
        __syncthreads();
    }

    const int group_id = lane >> 2;
    const int tid_in_group = lane & 3;
    if (QKV_SKIP_V_EPI && head_id >= H_q + H_kv) {
        const int h_v = head_id - (H_q + H_kv);
        const int d_half_off = (warp_id & 1) ? half_D : 0;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r0 = block_m + warp_m + i * 16 + group_id;
            const int r1 = r0 + 8;
            const int pos0 = (r0 < B) ? __ldg(&positions[r0]) : 0;
            const int pos1 = (r1 < B) ? __ldg(&positions[r1]) : 0;
            float* dst_v0 = V_cache + ((static_cast<size_t>(r0) * H_kv + h_v) * S_max + pos0) * D + d_half_off + j0;
            float* dst_v1 = V_cache + ((static_cast<size_t>(r1) * H_kv + h_v) * S_max + pos1) * D + d_half_off + j0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c_off = j * 8 + tid_in_group * 2;
                if (r0 < B) {
                    store_cs_v2(reinterpret_cast<float2*>(dst_v0 + c_off), make_float2(
                        fmaf(acc_lo[i][j][0], kInvLoScale, acc[i][j][0]),
                        fmaf(acc_lo[i][j][1], kInvLoScale, acc[i][j][1])));
                }
                if (r1 < B) {
                    store_cs_v2(reinterpret_cast<float2*>(dst_v1 + c_off), make_float2(
                        fmaf(acc_lo[i][j][2], kInvLoScale, acc[i][j][2]),
                        fmaf(acc_lo[i][j][3], kInvLoScale, acc[i][j][3])));
                }
            }
        }
        return;
    }

    if (blockIdx.x == 0 && blockIdx.y == 0 && tid == 0) {
        g_qkv_dir = rev ^ 1u;
    }

    float (*s_epi)[kTcEpiStride] = reinterpret_cast<float (*)[kTcEpiStride]>(smem_raw);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int r0 = warp_m + i * 16 + group_id, r1 = r0 + 8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c0 = warp_n + j * 8 + tid_in_group * 2;
            *reinterpret_cast<float2*>(&s_epi[r0][c0]) = make_float2(fmaf(acc_lo[i][j][0], kInvLoScale, acc[i][j][0]), fmaf(acc_lo[i][j][1], kInvLoScale, acc[i][j][1]));
            *reinterpret_cast<float2*>(&s_epi[r1][c0]) = make_float2(fmaf(acc_lo[i][j][2], kInvLoScale, acc[i][j][2]), fmaf(acc_lo[i][j][3], kInvLoScale, acc[i][j][3]));
        }
    }
    __syncthreads();

    const int r_step = tid >> 3, j_local = (tid & 7) * 4, j = j0 + j_local;
    const bool is_q = (head_id < H_q);
    const int h_idx = is_q ? head_id : (head_id - H_q);
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int m_local = r_step + s * 16, b = block_m + m_local;
        if (b < B) {
            const int pos = __ldg(&positions[b]);
            const size_t cs_base = static_cast<size_t>(pos) * D;
            const float4 cv = __ldg(reinterpret_cast<const float4*>(cos_sin_cache + cs_base + j));
            const float4 sv = __ldg(reinterpret_cast<const float4*>(cos_sin_cache + cs_base + half_D + j));
            const float4 t1 = *reinterpret_cast<const float4*>(&s_epi[m_local][j_local]);
            const float4 t2 = *reinterpret_cast<const float4*>(&s_epi[m_local][32 + j_local]);
            const float4 r1 = make_float4(t1.x*cv.x - t2.x*sv.x, t1.y*cv.y - t2.y*sv.y, t1.z*cv.z - t2.z*sv.z, t1.w*cv.w - t2.w*sv.w);
            const float4 r2 = make_float4(t2.x*cv.x + t1.x*sv.x, t2.y*cv.y + t1.y*sv.y, t2.z*cv.z + t1.z*sv.z, t2.w*cv.w + t1.w*sv.w);
            float* dst_head = is_q ? (Q_out + (static_cast<size_t>(b) * H_q + h_idx) * D)
                                   : (K_cache + ((static_cast<size_t>(b) * H_kv + h_idx) * S_max + pos) * D);
            store_cs_v4(reinterpret_cast<float4*>(dst_head + j), r1);
            store_cs_v4(reinterpret_cast<float4*>(dst_head + half_D + j), r2);
        }
    }
#else
    (void)x; (void)W_qkv; (void)cos_sin_cache; (void)positions;
    (void)K_cache; (void)V_cache; (void)Q_out; (void)B; (void)d_model;
    (void)H_q; (void)H_kv; (void)D; (void)S_max; (void)N_total; (void)chunks_per_head;
    (void)g_qkv_dir;
#endif
}
#endif

__global__ __launch_bounds__(128) void qkv_rope_simt_paired32_kernel(
    const float* __restrict__ x, const float* __restrict__ W_qkv, const float* __restrict__ cos_sin_cache,
    const int* __restrict__ positions, float* __restrict__ K_cache, float* __restrict__ V_cache, float* __restrict__ Q_out,
    int B, int d_model, int H_q, int H_kv, int D, int S_max, int N_total, int chunks32_per_head) {
    constexpr int kSimtBK = 16, kAStride = 68, kBStride = 36;
    alignas(16) __shared__ float sA[2][kSimtBK][kAStride];
    alignas(16) __shared__ float sB[2][kSimtBK][kBStride];

    const int tid = threadIdx.x, ty = tid >> 3, tx = tid & 7;
    const int block_m = static_cast<int>(blockIdx.y) * kPairedBM;
    const int pair_block = static_cast<int>(blockIdx.x);
    const int head_id = pair_block / chunks32_per_head;
    const int chunk_id = pair_block - head_id * chunks32_per_head;
    const int j0 = chunk_id * 16, half_D = D >> 1;

    const int a_r0 = tid >> 2, a_r1 = a_r0 + 32, a_col4 = (tid & 3) * 4;
    const bool valid_a0 = (block_m + a_r0 < B), valid_a1 = (block_m + a_r1 < B);
    const int b_k = tid >> 3, b_sub = tid & 7, b_n_local = b_sub * 4;
    const size_t w_col_off = static_cast<size_t>(head_id) * D + j0 + ((b_sub < 4) ? (b_sub * 4) : (half_D + (b_sub - 4) * 4));

    float acc[4][4] = {};
    const int num_k_tiles = d_model / kSimtBK;
    {
        const float4 xa0 = valid_a0 ? __ldg(reinterpret_cast<const float4*>(x + static_cast<size_t>(block_m + a_r0) * d_model + a_col4)) : make_float4(0,0,0,0);
        const float4 xa1 = valid_a1 ? __ldg(reinterpret_cast<const float4*>(x + static_cast<size_t>(block_m + a_r1) * d_model + a_col4)) : make_float4(0,0,0,0);
        sA[0][a_col4+0][a_r0] = xa0.x; sA[0][a_col4+1][a_r0] = xa0.y; sA[0][a_col4+2][a_r0] = xa0.z; sA[0][a_col4+3][a_r0] = xa0.w;
        sA[0][a_col4+0][a_r1] = xa1.x; sA[0][a_col4+1][a_r1] = xa1.y; sA[0][a_col4+2][a_r1] = xa1.z; sA[0][a_col4+3][a_r1] = xa1.w;
        *reinterpret_cast<float4*>(&sB[0][b_k][b_n_local]) = __ldg(reinterpret_cast<const float4*>(W_qkv + static_cast<size_t>(b_k) * N_total + w_col_off));
    }
    __syncthreads();

    for (int tile_idx = 0; tile_idx < num_k_tiles; ++tile_idx) {
        const int cur = tile_idx & 1, nxt = cur ^ 1;
        float4 pre_xa0 = make_float4(0,0,0,0), pre_xa1 = make_float4(0,0,0,0), pre_wb = make_float4(0,0,0,0);
        if (tile_idx + 1 < num_k_tiles) {
            const int k_next = (tile_idx + 1) * kSimtBK;
            if (valid_a0) pre_xa0 = __ldg(reinterpret_cast<const float4*>(x + static_cast<size_t>(block_m + a_r0) * d_model + k_next + a_col4));
            if (valid_a1) pre_xa1 = __ldg(reinterpret_cast<const float4*>(x + static_cast<size_t>(block_m + a_r1) * d_model + k_next + a_col4));
            pre_wb = __ldg(reinterpret_cast<const float4*>(W_qkv + static_cast<size_t>(k_next + b_k) * N_total + w_col_off));
        }
        float4 a_frag[2], b_frag[2];
        a_frag[0] = *reinterpret_cast<const float4*>(&sA[cur][0][ty * 4]);
        b_frag[0] = *reinterpret_cast<const float4*>(&sB[cur][0][tx * 4]);
        #pragma unroll
        for (int ks = 0; ks < kSimtBK; ++ks) {
            if (ks + 1 < kSimtBK) {
                const int nf = (ks + 1) & 1;
                a_frag[nf] = *reinterpret_cast<const float4*>(&sA[cur][ks + 1][ty * 4]);
                b_frag[nf] = *reinterpret_cast<const float4*>(&sB[cur][ks + 1][tx * 4]);
            }
            const float4 av = a_frag[ks & 1], bv = b_frag[ks & 1];
            const float ar[4] = {av.x, av.y, av.z, av.w}, br[4] = {bv.x, bv.y, bv.z, bv.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(ar[i], br[j], acc[i][j]);
            }
        }
        if (tile_idx + 1 < num_k_tiles) {
            sA[nxt][a_col4+0][a_r0] = pre_xa0.x; sA[nxt][a_col4+1][a_r0] = pre_xa0.y; sA[nxt][a_col4+2][a_r0] = pre_xa0.z; sA[nxt][a_col4+3][a_r0] = pre_xa0.w;
            sA[nxt][a_col4+0][a_r1] = pre_xa1.x; sA[nxt][a_col4+1][a_r1] = pre_xa1.y; sA[nxt][a_col4+2][a_r1] = pre_xa1.z; sA[nxt][a_col4+3][a_r1] = pre_xa1.w;
            *reinterpret_cast<float4*>(&sB[nxt][b_k][b_n_local]) = pre_wb;
            __syncthreads();
        }
    }

    const bool is_second_half = (tx >= 4);
    const int j_sub = (tx & 3) * 4, j = j0 + j_sub;
    const int d_out_col = is_second_half ? (half_D + j) : j;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float p0 = __shfl_xor_sync(0xffffffffu, acc[i][0], 4);
        const float p1 = __shfl_xor_sync(0xffffffffu, acc[i][1], 4);
        const float p2 = __shfl_xor_sync(0xffffffffu, acc[i][2], 4);
        const float p3 = __shfl_xor_sync(0xffffffffu, acc[i][3], 4);
        const int b = block_m + ty * 4 + i;
        if (b < B) {
            const int pos = __ldg(&positions[b]);
            if (head_id < H_q + H_kv) {
                const size_t cs_base = static_cast<size_t>(pos) * D;
                const float4 cv = __ldg(reinterpret_cast<const float4*>(cos_sin_cache + cs_base + j));
                const float4 sv = __ldg(reinterpret_cast<const float4*>(cos_sin_cache + cs_base + half_D + j));
                float4 out_v = !is_second_half
                    ? make_float4(acc[i][0]*cv.x - p0*sv.x, acc[i][1]*cv.y - p1*sv.y, acc[i][2]*cv.z - p2*sv.z, acc[i][3]*cv.w - p3*sv.w)
                    : make_float4(acc[i][0]*cv.x + p0*sv.x, acc[i][1]*cv.y + p1*sv.y, acc[i][2]*cv.z + p2*sv.z, acc[i][3]*cv.w + p3*sv.w);
                float* dst_head = (head_id < H_q) ? (Q_out + (static_cast<size_t>(b) * H_q + head_id) * D)
                                                  : (K_cache + ((static_cast<size_t>(b) * H_kv + (head_id - H_q)) * S_max + pos) * D);
                store_cs_v4(reinterpret_cast<float4*>(dst_head + d_out_col), out_v);
            } else {
                const int h_v = head_id - (H_q + H_kv);
                float* dst_v = V_cache + ((static_cast<size_t>(b) * H_kv + h_v) * S_max + pos) * D;
                store_cs_v4(reinterpret_cast<float4*>(dst_v + d_out_col), make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]));
            }
        }
    }
}

__global__ __launch_bounds__(128) void qkv_rope_general_head_kernel(
    const float* __restrict__ x, const float* __restrict__ W_qkv, const float* __restrict__ cos_sin_cache,
    const int* __restrict__ positions, float* __restrict__ K_cache, float* __restrict__ V_cache, float* __restrict__ Q_out,
    int B, int d_model, int H_q, int H_kv, int D, int S_max, int N_total) {
    constexpr int kGenBM = 16, kGenBK = 32;
    __shared__ float sX[kGenBM][kGenBK + 1], sW[kGenBK][132], sOut[kGenBM][132];
    const int tid = threadIdx.x, head_id = blockIdx.x, block_m = blockIdx.y * kGenBM;
    const size_t head_col_base = static_cast<size_t>(head_id) * D;
    const int ty = tid >> 3, tx = tid & 7;
    float acc[16] = {};
    for (int k_tile = 0; k_tile < d_model; k_tile += kGenBK) {
        for (int idx = tid; idx < kGenBM * kGenBK; idx += 128) {
            const int r = idx >> 5, c = idx & 31, b = block_m + r, k = k_tile + c;
            sX[r][c] = (b < B && k < d_model) ? __ldg(&x[static_cast<size_t>(b) * d_model + k]) : 0.0f;
        }
        for (int idx = tid; idx < kGenBK * D; idx += 128) {
            const int r = idx / D, c = idx - r * D, k = k_tile + r;
            sW[r][c] = (k < d_model) ? __ldg(&W_qkv[static_cast<size_t>(k) * N_total + head_col_base + c]) : 0.0f;
        }
        __syncthreads();
        const int k_len = (k_tile + kGenBK <= d_model) ? kGenBK : (d_model - k_tile);
        for (int ks = 0; ks < k_len; ++ks) {
            const float xv = sX[ty][ks];
            #pragma unroll
            for (int u = 0; u < 16; ++u) { const int d_col = u * 8 + tx; if (d_col < D) acc[u] = fmaf(xv, sW[ks][d_col], acc[u]); }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int u = 0; u < 16; ++u) { const int d_col = u * 8 + tx; if (d_col < D) sOut[ty][d_col] = acc[u]; }
    __syncthreads();
    const int half_D = D >> 1, total_pairs = kGenBM * half_D;
    for (int idx = tid; idx < total_pairs; idx += 128) {
        const int r = idx / half_D, j = idx - r * half_D, b = block_m + r;
        if (b < B) {
            const int pos = __ldg(&positions[b]);
            const float t1 = sOut[r][j], t2 = sOut[r][j + half_D];
            if (head_id < H_q) {
                const float c = __ldg(&cos_sin_cache[static_cast<size_t>(pos) * D + j]);
                const float s = __ldg(&cos_sin_cache[static_cast<size_t>(pos) * D + half_D + j]);
                float* q_dst = Q_out + (static_cast<size_t>(b) * H_q + head_id) * D;
                q_dst[j] = t1 * c - t2 * s; q_dst[j + half_D] = t2 * c + t1 * s;
            } else if (head_id < H_q + H_kv) {
                const int h_kv = head_id - H_q;
                const float c = __ldg(&cos_sin_cache[static_cast<size_t>(pos) * D + j]);
                const float s = __ldg(&cos_sin_cache[static_cast<size_t>(pos) * D + half_D + j]);
                float* k_dst = K_cache + ((static_cast<size_t>(b) * H_kv + h_kv) * S_max + pos) * D;
                k_dst[j] = t1 * c - t2 * s; k_dst[j + half_D] = t2 * c + t1 * s;
            } else {
                const int h_v = head_id - (H_q + H_kv);
                float* v_dst = V_cache + ((static_cast<size_t>(b) * H_kv + h_v) * S_max + pos) * D;
                v_dst[j] = t1; v_dst[j + half_D] = t2;
            }
        }
    }
}

inline bool is_aligned_16b_6(const void* p0, const void* p1, const void* p2,
                             const void* p3, const void* p4, const void* p5) {
    const uintptr_t mask = reinterpret_cast<uintptr_t>(p0) | reinterpret_cast<uintptr_t>(p1) |
                           reinterpret_cast<uintptr_t>(p2) | reinterpret_cast<uintptr_t>(p3) |
                           reinterpret_cast<uintptr_t>(p4) | reinterpret_cast<uintptr_t>(p5);
    return (mask & 15u) == 0u;
}

inline bool tc_qkv_compiled_in() {
#if QKV_FORCE_SIMT
    return false;
#else
    static int mode = -1;
    if (mode < 0) {
        cudaFuncAttributes attr{};
        const cudaError_t err = cudaFuncGetAttributes(&attr, qkv_rope_tc_3mma_paired_kernel);
        if (err == cudaSuccess && attr.ptxVersion >= 75 && attr.sharedSizeBytes >= 8192) {
            if (QKV_CARVEOUT >= 0) {
                cudaFuncSetAttribute(qkv_rope_tc_3mma_paired_kernel,
                                     cudaFuncAttributePreferredSharedMemoryCarveout, QKV_CARVEOUT);
            }
            mode = 1;
        } else {
            if (err != cudaSuccess) cudaGetLastError();
            mode = 0;
        }
    }
    return mode == 1;
#endif
}

}  // namespace

extern "C" void solve(const float* x, const float* W_qkv, const float* cos_sin_cache,
                      const int* positions, float* K_cache, float* V_cache, float* Q_out, int B,
                      int d_model, int H_q, int H_kv, int D, int S_max) {
    if (B <= 0 || d_model <= 0 || D <= 0) return;

    const int H_total = H_q + 2 * H_kv;
    const int N_total = H_total * D;
    const bool aligned = is_aligned_16b_6(x, W_qkv, cos_sin_cache, K_cache, V_cache, Q_out);

    if (aligned && (D == 64 || D == 128) && ((d_model & 31) == 0) && tc_qkv_compiled_in()) {
        const int chunks_per_head = D / 64;
        const dim3 grid(static_cast<unsigned int>(H_total * chunks_per_head),
                        static_cast<unsigned int>((B + kPairedBM - 1) / kPairedBM));
        qkv_rope_tc_3mma_paired_kernel<<<grid, QKV_THREADS>>>(
            x, W_qkv, cos_sin_cache, positions, K_cache, V_cache, Q_out,
            B, d_model, H_q, H_kv, D, S_max, N_total, chunks_per_head);
        return;
    }

    if (aligned && ((D & 31) == 0) && ((d_model & 15) == 0)) {
        const int chunks32_per_head = D / 32;
        const dim3 grid(static_cast<unsigned int>(H_total * chunks32_per_head),
                        static_cast<unsigned int>((B + kPairedBM - 1) / kPairedBM));
        qkv_rope_simt_paired32_kernel<<<grid, 128>>>(
            x, W_qkv, cos_sin_cache, positions, K_cache, V_cache, Q_out,
            B, d_model, H_q, H_kv, D, S_max, N_total, chunks32_per_head);
        return;
    }

    const dim3 grid_gen(static_cast<unsigned int>(H_total),
                        static_cast<unsigned int>((B + 15) / 16));
    qkv_rope_general_head_kernel<<<grid_gen, 128>>>(
        x, W_qkv, cos_sin_cache, positions, K_cache, V_cache, Q_out,
        B, d_model, H_q, H_kv, D, S_max, N_total);
}
