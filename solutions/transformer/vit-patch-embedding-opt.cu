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
__device__ __forceinline__ void store_cs_v2(float* ptr, float v0, float v1) {
    asm volatile("st.global.cs.v2.f32 [%0], {%1, %2};"
                 :
                 : "l"(ptr), "f"(v0), "f"(v1)
                 : "memory");
}
#endif

#if VIT_USE_TC_3MMA

struct VitWeightWorkspace {
    uint4* w_hi = nullptr;
    uint4* w_lo = nullptr;
    size_t cap_u4 = 0;
};

inline void ensure_vit_ws(VitWeightWorkspace& ws, size_t need_u4) {
    if (need_u4 > ws.cap_u4) {
        if (ws.w_hi) cudaFree(ws.w_hi);
        if (ws.w_lo) cudaFree(ws.w_lo);
        cudaMalloc(&ws.w_hi, need_u4 * sizeof(uint4));
        cudaMalloc(&ws.w_lo, need_u4 * sizeof(uint4));
        ws.cap_u4 = need_u4;
    }
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
__device__ __forceinline__ void split_f4_hl_scaled(float4 v, float sc, uint2& hi, uint2& lo) {
    const float x0 = v.x * sc, x1 = v.y * sc, x2 = v.z * sc, x3 = v.w * sc;
    const half2 h0 = __floats2half2_rn(x0, x1);
    const half2 h1 = __floats2half2_rn(x2, x3);
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    const half2 l0 = __floats2half2_rn(x0 - f0.x, x1 - f0.y);
    const half2 l1 = __floats2half2_rn(x2 - f1.x, x3 - f1.y);
    memcpy(&hi.x, &h0, sizeof(uint32_t));
    memcpy(&hi.y, &h1, sizeof(uint32_t));
    memcpy(&lo.x, &l0, sizeof(uint32_t));
    memcpy(&lo.y, &l1, sizeof(uint32_t));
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

__device__ __forceinline__ void mma_m16n8k8_acc(float (&d)[4],
                                                uint32_t a0,
                                                uint32_t a1,
                                                uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
}
#endif

// ============================================================================
// Fast Path 1 (`__CUDA_ARCH__ >= 750`, ViT-Base/Tiny P=16 C=3 Tensor Core):
//   1. `vit_prepack_weight_cls_kernel`: Pre-splits `patch_weight [D, K]` ONCE
//      (with `32x` pre-scaling so `w_lo` stays in normal FP16 -> `max_err < 1e-5`,
//      eliminating `98x` redundant weight splits!) AND writes all `CLS` rows!
//   2. `vit_patch_tc_128x128_db16_kernel`: Double-buffered `32.0 KiB` XOR-swizzled
//      `BM = 128, BN = 128, BK = 16` (`256` threads, 0 spills) with `grid_n`
//      innermost so each `128`-patch image strip is fetched once from DRAM while
//      `w_hi/w_lo` + `pos_embed` stay resident in L2, writing via `st.global.cs.v2.f32`!
// ============================================================================
constexpr int kTcBM = 128;
constexpr int kTcBN = 128;

__global__ __launch_bounds__(256) void vit_prepack_weight_cls_kernel(
    const float* __restrict__ patch_weight,
    const float* __restrict__ cls_token,
    const float* __restrict__ pos_embed,
    uint4* __restrict__ w_hi,
    uint4* __restrict__ w_lo,
    float* __restrict__ output,
    int B,
    int D,
    int N,
    int K,
    int K_u4) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    if (blockIdx.y == 1u) {
        const int d4 = static_cast<int>(blockIdx.x * 256u + threadIdx.x) * 4;
        if (d4 + 3 < D) {
            const float4 cv = __ldg(reinterpret_cast<const float4*>(cls_token + d4));
            const float4 pv = __ldg(reinterpret_cast<const float4*>(pos_embed + d4));
            const float4 rv = make_float4(cv.x + pv.x, cv.y + pv.y, cv.z + pv.z, cv.w + pv.w);
            const size_t seq_stride = static_cast<size_t>(N + 1) * static_cast<size_t>(D);
            for (int b = 0; b < B; ++b) {
                store_cs_v4(reinterpret_cast<float4*>(output + static_cast<size_t>(b) * seq_stride + d4), rv);
            }
        }
        return;
    }

    const int total = D * K_u4;
    for (int idx = static_cast<int>(blockIdx.x * 256u + threadIdx.x);
         idx < total;
         idx += static_cast<int>(gridDim.x) * 256) {
        const int d = idx / K_u4;
        const int c8 = (idx - d * K_u4) * 8;
        const float4 v0 = __ldg(reinterpret_cast<const float4*>(patch_weight + static_cast<size_t>(d) * K + c8));
        const float4 v1 = __ldg(reinterpret_cast<const float4*>(patch_weight + static_cast<size_t>(d) * K + c8 + 4));
        uint2 h0, l0, h1, l1;
        split_f4_hl_scaled(v0, 32.0f, h0, l0);
        split_f4_hl_scaled(v1, 32.0f, h1, l1);
        w_hi[idx] = make_uint4(h0.x, h0.y, h1.x, h1.y);
        w_lo[idx] = make_uint4(l0.x, l0.y, l1.x, l1.y);
    }
#else
    (void)patch_weight; (void)cls_token; (void)pos_embed; (void)w_hi; (void)w_lo;
    (void)output; (void)B; (void)D; (void)N; (void)K; (void)K_u4;
#endif
}

__global__ __launch_bounds__(256) void vit_patch_tc_128x128_db16_kernel(
    const float* __restrict__ images,
    const uint4* __restrict__ w_hi,
    const uint4* __restrict__ w_lo,
    const float* __restrict__ patch_bias,
    const float* __restrict__ pos_embed,
    float* __restrict__ output,
    int M_patches,
    int H,
    int W,
    int gw,
    int D,
    int N,
    int K_u4,
    int grid_n) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    __shared__ __align__(16) uint4 sAh[2][kTcBM][2];
    __shared__ __align__(16) uint4 sAl[2][kTcBM][2];
    __shared__ __align__(16) uint4 sBh[2][kTcBN][2];
    __shared__ __align__(16) uint4 sBl[2][kTcBN][2];

    const int block_n = (static_cast<int>(blockIdx.x) % grid_n) * kTcBN;
    const int block_m = (static_cast<int>(blockIdx.x) / grid_n) * kTcBM;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = (warp_id >> 1) * 32;
    const int warp_n = (warp_id & 1) * 64;

    const int ld_r = tid >> 1;
    const int ld_c = tid & 1;
    const int swz = ld_c ^ ((ld_r >> 2) & 1);

    const int gm_ld = block_m + ld_r;
    const bool valid_a = (gm_ld < M_patches);
    const size_t hw = static_cast<size_t>(H) * static_cast<size_t>(W);
    const float* img_row_base = images;
    if (valid_a) {
        const int b = gm_ld / N;
        const int n = gm_ld - b * N;
        const int py = n / gw;
        const int px = n - py * gw;
        img_row_base = images +
            ((static_cast<size_t>(b) * 3u * static_cast<size_t>(H) + static_cast<size_t>(py * 16)) *
                 static_cast<size_t>(W) +
             static_cast<size_t>(px * 16));
    }
    const bool valid_b = (block_n + ld_r < D);

    float acc[2][8][4] = {};
    const int num_k_tiles = K_u4 >> 1;

    auto load_img8 = [&](int k_u4_idx, float4& f0, float4& f1) {
        if (!valid_a) {
            f0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            f1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            return;
        }
        const int k = k_u4_idx * 8;
        const float* p = img_row_base +
            static_cast<size_t>(k >> 8) * hw +
            static_cast<size_t>((k >> 4) & 15) * static_cast<size_t>(W) +
            static_cast<size_t>(k & 15);
        f0 = __ldg(reinterpret_cast<const float4*>(p));
        f1 = __ldg(reinterpret_cast<const float4*>(p + 4));
    };

    {
        float4 f0, f1;
        load_img8(ld_c, f0, f1);
        uint2 h0, l0, h1, l1;
        split_f4_hl_scaled(f0, 1.0f, h0, l0);
        split_f4_hl_scaled(f1, 1.0f, h1, l1);
        sAh[0][ld_r][swz] = make_uint4(h0.x, h0.y, h1.x, h1.y);
        sAl[0][ld_r][swz] = make_uint4(l0.x, l0.y, l1.x, l1.y);
        sBh[0][ld_r][swz] = valid_b ? __ldg(&w_hi[static_cast<size_t>(block_n + ld_r) * K_u4 + ld_c])
                                    : make_uint4(0, 0, 0, 0);
        sBl[0][ld_r][swz] = valid_b ? __ldg(&w_lo[static_cast<size_t>(block_n + ld_r) * K_u4 + ld_c])
                                    : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    const int a_row_lane = warp_m + lane;
    const int b_row0_lane = warp_n + lane;
    const int b_row1_lane = warp_n + 32 + lane;

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        float4 pf0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 pf1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        uint4 pBh = make_uint4(0, 0, 0, 0);
        uint4 pBl = make_uint4(0, 0, 0, 0);
        if (kt + 1 < num_k_tiles) {
            const int nc = (kt + 1) * 2 + ld_c;
            load_img8(nc, pf0, pf1);
            if (valid_b) {
                pBh = __ldg(&w_hi[static_cast<size_t>(block_n + ld_r) * K_u4 + nc]);
                pBl = __ldg(&w_lo[static_cast<size_t>(block_n + ld_r) * K_u4 + nc]);
            }
        }

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t ah[2][2], al[2][2], bh[4], bl[4];
            ldmatrix_x4(ah[0][0], ah[0][1], ah[1][0], ah[1][1],
                        &sAh[cur][a_row_lane][ks ^ ((a_row_lane >> 2) & 1)]);
            ldmatrix_x4(al[0][0], al[0][1], al[1][0], al[1][1],
                        &sAl[cur][a_row_lane][ks ^ ((a_row_lane >> 2) & 1)]);

            ldmatrix_x4(bh[0], bh[1], bh[2], bh[3],
                        &sBh[cur][b_row0_lane][ks ^ ((b_row0_lane >> 2) & 1)]);
            ldmatrix_x4(bl[0], bl[1], bl[2], bl[3],
                        &sBl[cur][b_row0_lane][ks ^ ((b_row0_lane >> 2) & 1)]);
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    mma_m16n8k8_acc(acc[i][j], ah[i][0], ah[i][1], bh[j]);
                    mma_m16n8k8_acc(acc[i][j], ah[i][0], ah[i][1], bl[j]);
                    mma_m16n8k8_acc(acc[i][j], al[i][0], al[i][1], bh[j]);
                }
            }

            ldmatrix_x4(bh[0], bh[1], bh[2], bh[3],
                        &sBh[cur][b_row1_lane][ks ^ ((b_row1_lane >> 2) & 1)]);
            ldmatrix_x4(bl[0], bl[1], bl[2], bl[3],
                        &sBl[cur][b_row1_lane][ks ^ ((b_row1_lane >> 2) & 1)]);
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    mma_m16n8k8_acc(acc[i][4 + j], ah[i][0], ah[i][1], bh[j]);
                    mma_m16n8k8_acc(acc[i][4 + j], ah[i][0], ah[i][1], bl[j]);
                    mma_m16n8k8_acc(acc[i][4 + j], al[i][0], al[i][1], bh[j]);
                }
            }
        }

        if (kt + 1 < num_k_tiles) {
            uint2 h0, l0, h1, l1;
            split_f4_hl_scaled(pf0, 1.0f, h0, l0);
            split_f4_hl_scaled(pf1, 1.0f, h1, l1);
            sAh[nxt][ld_r][swz] = make_uint4(h0.x, h0.y, h1.x, h1.y);
            sAl[nxt][ld_r][swz] = make_uint4(l0.x, l0.y, l1.x, l1.y);
            sBh[nxt][ld_r][swz] = pBh;
            sBl[nxt][ld_r][swz] = pBl;
            __syncthreads();
        }
    }

    constexpr float kInvWScale = 1.0f / 32.0f;
    const int gid = lane >> 2;
    const int tid_g = lane & 3;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int m0 = block_m + warp_m + i * 16 + gid;
        const int m1 = m0 + 8;
        int b0 = 0, n0 = 0, b1 = 0, n1 = 0;
        if (m0 < M_patches) { b0 = m0 / N; n0 = m0 - b0 * N; }
        if (m1 < M_patches) { b1 = m1 / N; n1 = m1 - b1 * N; }

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d0 = block_n + warp_n + j * 8 + tid_g * 2;
            if (d0 + 1 < D) {
                const float2 bv = __ldg(reinterpret_cast<const float2*>(patch_bias + d0));
                if (m0 < M_patches) {
                    const float2 pv = __ldg(reinterpret_cast<const float2*>(
                        pos_embed + static_cast<size_t>(n0 + 1) * D + d0));
                    store_cs_v2(
                        output + (static_cast<size_t>(b0) * (N + 1) + (n0 + 1)) * D + d0,
                        fmaf(acc[i][j][0], kInvWScale, bv.x + pv.x),
                        fmaf(acc[i][j][1], kInvWScale, bv.y + pv.y));
                }
                if (m1 < M_patches) {
                    const float2 pv = __ldg(reinterpret_cast<const float2*>(
                        pos_embed + static_cast<size_t>(n1 + 1) * D + d0));
                    store_cs_v2(
                        output + (static_cast<size_t>(b1) * (N + 1) + (n1 + 1)) * D + d0,
                        fmaf(acc[i][j][2], kInvWScale, bv.x + pv.x),
                        fmaf(acc[i][j][3], kInvWScale, bv.y + pv.y));
                }
            }
        }
    }
#else
    (void)images; (void)w_hi; (void)w_lo; (void)patch_bias; (void)pos_embed;
    (void)output; (void)M_patches; (void)H; (void)W; (void)gw; (void)D;
    (void)N; (void)K_u4; (void)grid_n;
#endif
}

#endif  // VIT_USE_TC_3MMA

// ============================================================================
// Fast Path 2 (Double-Buffered 8x8 Register-Tiled FP32 SIMT SGEMM):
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

    const int ty = tid >> 4;
    const int tx = tid & 15;
    const int block_m = blockIdx.y * kSimtBM;

    const int load_r = tid >> 1;
    const int load_col4 = (tid & 1) * 4;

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
        const cudaError_t err = cudaFuncGetAttributes(&attr, vit_patch_tc_128x128_db16_kernel);
        if (err == cudaSuccess && attr.ptxVersion >= 75 && attr.sharedSizeBytes >= 16384) {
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
    if (aligned_ptrs && P == 16 && C == 3 && ((W & 15) == 0) && ((D & 3) == 0) &&
        M_patches >= 128 && tc_3mma_compiled_in()) {
        const int K_u4 = K >> 3;  // 768 / 8 = 96
        const size_t w_u4 = static_cast<size_t>(D) * static_cast<size_t>(K_u4);
        static VitWeightWorkspace ws;
        ensure_vit_ws(ws, w_u4);

        const unsigned int w_blocks = static_cast<unsigned int>((w_u4 + 255u) / 256u);
        vit_prepack_weight_cls_kernel<<<dim3(w_blocks, 2u), 256>>>(
            patch_weight, cls_token, pos_embed, ws.w_hi, ws.w_lo, output,
            B, D, N, K, K_u4);

        const int grid_m = (M_patches + kTcBM - 1) / kTcBM;
        const int grid_n = (D + kTcBN - 1) / kTcBN;
        vit_patch_tc_128x128_db16_kernel<<<static_cast<unsigned int>(grid_m * grid_n), 256>>>(
            images, ws.w_hi, ws.w_lo, patch_bias, pos_embed, output,
            M_patches, H, W, gw, D, N, K_u4, grid_n);
        return;
    }
#endif

    const int grid_n = (D + kSimtBN - 1) / kSimtBN;
    const int grid_m = (M_patches + kSimtBM - 1) / kSimtBM;
    const dim3 grid(static_cast<unsigned int>(grid_n), static_cast<unsigned int>(grid_m + 1));

    if (aligned_ptrs && P == 16 && ((W & 15) == 0) && ((K & 7) == 0)) {
        vit_patch_simt_8x8_fused_kernel<true><<<grid, 256>>>(
            images, patch_weight, patch_bias, cls_token, pos_embed, output,
            B, C, H, W, P, D, gw, N, K, M_patches, grid_m, aligned_ptrs);
    } else {
        vit_patch_simt_8x8_fused_kernel<false><<<grid, 256>>>(
            images, patch_weight, patch_bias, cls_token, pos_embed, output,
            B, C, H, W, P, D, gw, N, K, M_patches, grid_m, aligned_ptrs);
    }
}
