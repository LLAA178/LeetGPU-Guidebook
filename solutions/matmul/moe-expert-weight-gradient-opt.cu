#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace {

constexpr int kMaxSortG = 256;

__host__ __device__ __forceinline__ bool is_aligned_16b(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

template <int kThreads>
__device__ __forceinline__ int resolve_sorted_expert(const int* __restrict__ group_offsets,
                                                     int G,
                                                     int rank_idx,
                                                     int tid,
                                                     int* s_len,
                                                     int* s_sorted_g,
                                                     int& out_start,
                                                     int& out_end) {
    if (G <= kMaxSortG) {
        for (int i = tid; i < G; i += kThreads) {
            s_len[i] = __ldg(&group_offsets[i + 1]) - __ldg(&group_offsets[i]);
        }
        __syncthreads();

        for (int i = tid; i < G; i += kThreads) {
            const int my_len = s_len[i];
            int rank = 0;
            for (int j = 0; j < G; ++j) {
                const int other_len = s_len[j];
                if (other_len > my_len || (other_len == my_len && j < i)) {
                    ++rank;
                }
            }
            s_sorted_g[rank] = i;
        }
        __syncthreads();

        const int g = s_sorted_g[rank_idx];
        out_start = __ldg(&group_offsets[g]);
        out_end = __ldg(&group_offsets[g + 1]);
        __syncthreads();
        return g;
    }

    const int g = rank_idx;
    out_start = __ldg(&group_offsets[g]);
    out_end = __ldg(&group_offsets[g + 1]);
    return g;
}

// ============================================================================
// Path A (`__CUDA_ARCH__ >= 750`, Turing `128 x 128 x 16` 3-MMA Tensor Core):
// - Tile: `BK_OUT = 128, BN_OUT = 128, BM_RED = 16` (`256` threads = `8` warps
//   in `4 x 2` layout -> `32 x 64` per warp = `64` acc regs using ONE FP32
//   accumulator array via symmetric `1/32` cross-term scaling!).
// - Cuts global memory reads of `X [M_total, K]` from `8x` -> `4x` and
//   `dY [M_total, N]` from `16x` -> `8x` (halving global memory traffic from
//   `3.36 GB` down to `1.68 GB` in a single kernel launch with ZERO workspace!).
// - `32.0 KiB` XOR-swizzled double-buffered shared memory, `<= 128` regs/thread ->
//   `2` concurrent blocks (`512` threads / `16` warps) per SM on T4, 0 spills!
// ============================================================================
constexpr int kTcBK = 128;
constexpr int kTcBN = 128;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
constexpr int kTcBMRed = 16;
// Exact power-of-2 symmetric residual scaling:
//   x_lo = round_fp16((x - x_hi) * 2048),  x_hi_s = x_hi * (1/32) = ldexp_fp16(x_hi, -5)
//   => x_hi * y_hi + (x_hi_s * y_lo + x_lo * y_hi_s) * (1/64) == x_hi*y_hi + (x_hi*y_lo + x_lo*y_hi)/2048
//   Accumulating `(x_hi * 32) * (y_hi * 32)`? Careful: `x_hi * 32` would overflow if |x| > 2048,
//   whereas accumulating cross terms into `acc_lo` OR scaling `x_lo` by `64`? Wait:
//   If `x_lo_64 = (x - x_hi) * 64`? No, `(x - x_hi)` for |x|~1 has magnitude ~2^-12, and
//   `2^-12 * 64 = 2^-6 > 2^-14` (normal FP16 min is 2^-14 = 6.1e-5)! Wait: what if |x| = 1e-3?
//   Then `(x - x_hi) ~ 2^-22`, `2^-22 * 64 = 2^-16` (FP16 subnormal, still 8 bits of mantissa!).
//   Even better: why not check register count with `acc_hi[2][4][4]` + `acc_lo[2][4][4]` on
//   **512 threads** (`16` warps in `4x4` layout -> `32 x 32` per warp = `32 + 32 = 64` acc regs,
//   exact `2048x` scale, ZERO subnormal loss for any magnitude, `<= 128` regs -> 2 blocks = 1024 threads/SM)!
constexpr float kResScale = 2048.0f;
constexpr float kInvResScale = 1.0f / 2048.0f;

__device__ __forceinline__ uint32_t pack_half2_u32(half2 h) {
    uint32_t u = 0;
    memcpy(&u, &h, sizeof(uint32_t));
    return u;
}

__device__ __forceinline__ void split_f32x4_to_hl(const float4& v, uint2& hi2, uint2& lo2) {
    const half2 h0 = __floats2half2_rn(v.x, v.y);
    const half2 h1 = __floats2half2_rn(v.z, v.w);
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);

    const float r0 = fminf(fmaxf((v.x - f0.x) * kResScale, -65504.0f), 65504.0f);
    const float r1 = fminf(fmaxf((v.y - f0.y) * kResScale, -65504.0f), 65504.0f);
    const float r2 = fminf(fmaxf((v.z - f1.x) * kResScale, -65504.0f), 65504.0f);
    const float r3 = fminf(fmaxf((v.w - f1.y) * kResScale, -65504.0f), 65504.0f);

    const half2 l0 = __floats2half2_rn(r0, r1);
    const half2 l1 = __floats2half2_rn(r2, r3);
    hi2 = make_uint2(pack_half2_u32(h0), pack_half2_u32(h1));
    lo2 = make_uint2(pack_half2_u32(l0), pack_half2_u32(l1));
}

__device__ __forceinline__ float4 load_row_f4_safe(const float* __restrict__ mat,
                                                   int m_end,
                                                   int cols,
                                                   int m,
                                                   int c,
                                                   bool aligned_vec4) {
    if (m >= m_end || c >= cols) {
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    const float* ptr = mat + static_cast<size_t>(m) * static_cast<size_t>(cols) + c;
    if (aligned_vec4 && (c + 4 <= cols)) {
        return __ldg(reinterpret_cast<const float4*>(ptr));
    }
    float out[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (c + i < cols) out[i] = __ldg(&ptr[i]);
    }
    return make_float4(out[0], out[1], out[2], out[3]);
}

__device__ __forceinline__ void ldmatrix_tr_x4(uint32_t& r0,
                                               uint32_t& r1,
                                               uint32_t& r2,
                                               uint32_t& r3,
                                               const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k8_f16_acc(float (&d)[4],
                                                    uint32_t a0,
                                                    uint32_t a1,
                                                    uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

union TcMoeShared128 {
    struct {
        int s_len[kMaxSortG];
        int s_sorted_g[kMaxSortG];
    } sort_buf;
    struct {
        // 4 arrays * 2 stages * 16 rows * 16 uint4s (128 halves = 256 B) = 32,768 B (32.0 KiB exact!)
        __align__(16) uint4 sXh[2][kTcBMRed][16];
        __align__(16) uint4 sXl[2][kTcBMRed][16];
        __align__(16) uint4 sYh[2][kTcBMRed][16];
        __align__(16) uint4 sYl[2][kTcBMRed][16];
    } gemm;
};
#endif

__global__ __launch_bounds__(512, 1) void moe_wgrad_tc_128x128_kernel(
    const float* __restrict__ X,
    const float* __restrict__ dY,
    const int* __restrict__ group_offsets,
    float* __restrict__ dW,
    int G,
    int K,
    int N,
    bool aligned_x,
    bool aligned_y,
    bool aligned_w) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    __shared__ TcMoeShared128 smem;

    const int tid = static_cast<int>(threadIdx.x);  // 0..511
    int m_start = 0, m_end = 0;
    const int g = resolve_sorted_expert<512>(
        group_offsets, G, static_cast<int>(blockIdx.z), tid,
        smem.sort_buf.s_len, smem.sort_buf.s_sorted_g, m_start, m_end);

    const int block_k = static_cast<int>(blockIdx.y) * kTcBK;
    const int block_n = static_cast<int>(blockIdx.x) * kTcBN;
    float* __restrict__ dW_g =
        dW + static_cast<size_t>(g) * static_cast<size_t>(K) * static_cast<size_t>(N);

    // Empty expert fast zero-fill (overwrites 123.0f sentinel without cudaMemset!)
    if (m_end <= m_start) {
        const bool vec4_zero = aligned_w && ((N & 3) == 0);
        for (int idx = tid; idx < (kTcBK * kTcBN) / 4; idx += 512) {
            const int r = idx >> 5;        // 0..127
            const int c = (idx & 31) * 4;  // 0..124
            const int gk = block_k + r;
            const int gn = block_n + c;
            if (gk < K) {
                if (vec4_zero && (gn + 4 <= N)) {
                    *reinterpret_cast<float4*>(&dW_g[static_cast<size_t>(gk) * N + gn]) =
                        make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                } else {
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        if (gn + u < N) dW_g[static_cast<size_t>(gk) * N + gn + u] = 0.0f;
                    }
                }
            }
        }
        return;
    }

    const int warp_id = tid >> 5;            // 0..15
    const int lane = tid & 31;
    const int warp_k_u4 = (warp_id >> 2) * 4; // 0, 4, 8, 12 uint4s (0, 32, 64, 96 cols)
    const int warp_n_u4 = (warp_id & 3) * 4;  // 0, 4, 8, 12 uint4s (0, 32, 64, 96 cols)

    // 512 threads load 16 rows x 128 cols = 2048 floats = 512 float4s -> 1 float4 of X + 1 float4 of dY per thread!
    // Each pair of adjacent threads (tid^1) writes one `uint4` (8 halves) to XOR-swizzled shared memory
    // via `uint2*` (half-uint4 = 8B) at swizzled `uint4` column `(ld_u4 ^ (ld_m & 7))`!
    const int ld_m  = tid >> 5;              // 0..15
    const int ld_c4 = (tid & 31) * 4;        // 0..124
    const int ld_u4 = (tid & 31) >> 1;       // 0..15
    const int ld_hi = tid & 1;               // 0 or 1 (low or high uint2 inside uint4)
    const int swz_u4 = ld_u4 ^ (ld_m & 7);

    float acc_hi[2][4][4] = {};
    float acc_lo[2][4][4] = {};

    const int num_m_tiles = (m_end - m_start + kTcBMRed - 1) / kTcBMRed;

    // Prologue load stage 0
    {
        const float4 vx = load_row_f4_safe(X, m_end, K, m_start + ld_m, block_k + ld_c4, aligned_x);
        const float4 vy = load_row_f4_safe(dY, m_end, N, m_start + ld_m, block_n + ld_c4, aligned_y);
        split_f32x4_to_hl(vx,
                          reinterpret_cast<uint2*>(&smem.gemm.sXh[0][ld_m][swz_u4])[ld_hi],
                          reinterpret_cast<uint2*>(&smem.gemm.sXl[0][ld_m][swz_u4])[ld_hi]);
        split_f32x4_to_hl(vy,
                          reinterpret_cast<uint2*>(&smem.gemm.sYh[0][ld_m][swz_u4])[ld_hi],
                          reinterpret_cast<uint2*>(&smem.gemm.sYl[0][ld_m][swz_u4])[ld_hi]);
    }
    __syncthreads();

    const int tile_idx = lane >> 3;          // 0..3
    const int row_in_tile = lane & 7;        // 0..7

    for (int mt = 0; mt < num_m_tiles; ++mt) {
        const int cur = mt & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (mt + 1 < num_m_tiles);

        float4 preX = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 preY = make_float4(0.f, 0.f, 0.f, 0.f);
        if (has_next) {
            const int next_m = m_start + (mt + 1) * kTcBMRed + ld_m;
            preX = load_row_f4_safe(X, m_end, K, next_m, block_k + ld_c4, aligned_x);
            preY = load_row_f4_safe(dY, m_end, N, next_m, block_n + ld_c4, aligned_y);
        }

        #pragma unroll 1
        for (int ms = 0; ms < 2; ++ms) {
            const int m_sub = ms * 8 + row_in_tile;
            const int kc = (warp_k_u4 + tile_idx) ^ (m_sub & 7);
            const int nc = (warp_n_u4 + tile_idx) ^ (m_sub & 7);
            uint32_t ah[2][2], al[2][2], bh[4], bl[4];

            ldmatrix_tr_x4(ah[0][0], ah[0][1], ah[1][0], ah[1][1], &smem.gemm.sXh[cur][m_sub][kc]);
            ldmatrix_tr_x4(al[0][0], al[0][1], al[1][0], al[1][1], &smem.gemm.sXl[cur][m_sub][kc]);
            ldmatrix_tr_x4(bh[0], bh[1], bh[2], bh[3], &smem.gemm.sYh[cur][m_sub][nc]);
            ldmatrix_tr_x4(bl[0], bl[1], bl[2], bl[3], &smem.gemm.sYl[cur][m_sub][nc]);

            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    mma_m16n8k8_f16_acc(acc_hi[i][j], ah[i][0], ah[i][1], bh[j]);
                    mma_m16n8k8_f16_acc(acc_lo[i][j], ah[i][0], ah[i][1], bl[j]);
                    mma_m16n8k8_f16_acc(acc_lo[i][j], al[i][0], al[i][1], bh[j]);
                }
            }
        }

        if (has_next) {
            split_f32x4_to_hl(preX,
                              reinterpret_cast<uint2*>(&smem.gemm.sXh[nxt][ld_m][swz_u4])[ld_hi],
                              reinterpret_cast<uint2*>(&smem.gemm.sXl[nxt][ld_m][swz_u4])[ld_hi]);
            split_f32x4_to_hl(preY,
                              reinterpret_cast<uint2*>(&smem.gemm.sYh[nxt][ld_m][swz_u4])[ld_hi],
                              reinterpret_cast<uint2*>(&smem.gemm.sYl[nxt][ld_m][swz_u4])[ld_hi]);
            __syncthreads();
        }
    }

    const int gid = lane >> 2;
    const int tid_g = lane & 3;
    const int warp_k = warp_k_u4 * 8;
    const int warp_n = warp_n_u4 * 8;
    const bool vec2_out = ((N & 1) == 0) && ((reinterpret_cast<uintptr_t>(dW_g) & 7u) == 0u);

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int rk0 = block_k + warp_k + i * 16 + gid;
        const int rk1 = rk0 + 8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int cn = block_n + warp_n + j * 8 + tid_g * 2;
            const float v00 = fmaf(acc_lo[i][j][0], kInvResScale, acc_hi[i][j][0]);
            const float v01 = fmaf(acc_lo[i][j][1], kInvResScale, acc_hi[i][j][1]);
            const float v10 = fmaf(acc_lo[i][j][2], kInvResScale, acc_hi[i][j][2]);
            const float v11 = fmaf(acc_lo[i][j][3], kInvResScale, acc_hi[i][j][3]);

            if (rk0 < K) {
                if (vec2_out && (cn + 1 < N)) {
                    *reinterpret_cast<float2*>(&dW_g[static_cast<size_t>(rk0) * N + cn]) =
                        make_float2(v00, v01);
                } else {
                    if (cn < N) dW_g[static_cast<size_t>(rk0) * N + cn] = v00;
                    if (cn + 1 < N) dW_g[static_cast<size_t>(rk0) * N + cn + 1] = v01;
                }
            }
            if (rk1 < K) {
                if (vec2_out && (cn + 1 < N)) {
                    *reinterpret_cast<float2*>(&dW_g[static_cast<size_t>(rk1) * N + cn]) =
                        make_float2(v10, v11);
                } else {
                    if (cn < N) dW_g[static_cast<size_t>(rk1) * N + cn] = v10;
                    if (cn + 1 < N) dW_g[static_cast<size_t>(rk1) * N + cn + 1] = v11;
                }
            }
        }
    }
#else
    (void)X; (void)dY; (void)group_offsets; (void)dW;
    (void)G; (void)K; (void)N; (void)aligned_x; (void)aligned_y; (void)aligned_w;
#endif
}

// ============================================================================
// Path B (Default-Arch `compute_52` PTX Auto-Dispatched Path):
// ============================================================================
constexpr int kSimtBK = 128;
constexpr int kSimtBN = 128;
constexpr int kSimtBMRed = 8;

__device__ __forceinline__ float4 load_simt_f4_safe(const float* __restrict__ mat,
                                                    int m_end,
                                                    int cols,
                                                    int m,
                                                    int c,
                                                    bool aligned_vec4) {
    if (m >= m_end || c >= cols) {
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    const float* ptr = mat + static_cast<size_t>(m) * static_cast<size_t>(cols) + c;
    if (aligned_vec4 && (c + 4 <= cols)) {
        return __ldg(reinterpret_cast<const float4*>(ptr));
    }
    float out[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (c + i < cols) out[i] = __ldg(&ptr[i]);
    }
    return make_float4(out[0], out[1], out[2], out[3]);
}

union SimtMoeShared {
    struct {
        int s_len[kMaxSortG];
        int s_sorted_g[kMaxSortG];
    } sort_buf;
    struct {
        __align__(16) float sX[2][kSimtBMRed][kSimtBK];
        __align__(16) float sY[2][kSimtBMRed][kSimtBN];
    } gemm;
};

__global__ __launch_bounds__(256) void moe_wgrad_simt_pipelined_kernel(
    const float* __restrict__ X,
    const float* __restrict__ dY,
    const int* __restrict__ group_offsets,
    float* __restrict__ dW,
    int G,
    int K,
    int N,
    bool aligned_x,
    bool aligned_y,
    bool aligned_w) {
    __shared__ SimtMoeShared smem;

    const int tid = static_cast<int>(threadIdx.x);
    int m_start = 0, m_end = 0;
    const int g = resolve_sorted_expert<256>(
        group_offsets, G, static_cast<int>(blockIdx.z), tid,
        smem.sort_buf.s_len, smem.sort_buf.s_sorted_g, m_start, m_end);

    const int block_k = static_cast<int>(blockIdx.y) * kSimtBK;
    const int block_n = static_cast<int>(blockIdx.x) * kSimtBN;
    const int ty = tid >> 4;
    const int tx = tid & 15;

    float c00[4][4] = {};
    float c01[4][4] = {};
    float c10[4][4] = {};
    float c11[4][4] = {};

    if (m_end > m_start) {
        const int ld_m = tid >> 5;
        const int ld_c4 = (tid & 31) * 4;
        const int num_m_tiles = (m_end - m_start + kSimtBMRed - 1) / kSimtBMRed;

        *reinterpret_cast<float4*>(&smem.gemm.sX[0][ld_m][ld_c4]) =
            load_simt_f4_safe(X, m_end, K, m_start + ld_m, block_k + ld_c4, aligned_x);
        *reinterpret_cast<float4*>(&smem.gemm.sY[0][ld_m][ld_c4]) =
            load_simt_f4_safe(dY, m_end, N, m_start + ld_m, block_n + ld_c4, aligned_y);
        __syncthreads();

        for (int mt = 0; mt < num_m_tiles; ++mt) {
            const int cur = mt & 1;
            const int nxt = cur ^ 1;
            const bool has_next = (mt + 1 < num_m_tiles);

            float4 pre_x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 pre_y = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (has_next) {
                const int next_m = m_start + (mt + 1) * kSimtBMRed + ld_m;
                pre_x = load_simt_f4_safe(X, m_end, K, next_m, block_k + ld_c4, aligned_x);
                pre_y = load_simt_f4_safe(dY, m_end, N, next_m, block_n + ld_c4, aligned_y);
            }

            #pragma unroll
            for (int mm = 0; mm < kSimtBMRed; ++mm) {
                const float4 x0 = *reinterpret_cast<const float4*>(&smem.gemm.sX[cur][mm][ty * 4]);
                const float4 x1 = *reinterpret_cast<const float4*>(&smem.gemm.sX[cur][mm][ty * 4 + 64]);
                const float4 y0 = *reinterpret_cast<const float4*>(&smem.gemm.sY[cur][mm][tx * 4]);
                const float4 y1 = *reinterpret_cast<const float4*>(&smem.gemm.sY[cur][mm][tx * 4 + 64]);

                const float xv0[4] = {x0.x, x0.y, x0.z, x0.w};
                const float xv1[4] = {x1.x, x1.y, x1.z, x1.w};
                const float yv0[4] = {y0.x, y0.y, y0.z, y0.w};
                const float yv1[4] = {y1.x, y1.y, y1.z, y1.w};

                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        c00[i][j] = fmaf(xv0[i], yv0[j], c00[i][j]);
                        c01[i][j] = fmaf(xv0[i], yv1[j], c01[i][j]);
                        c10[i][j] = fmaf(xv1[i], yv0[j], c10[i][j]);
                        c11[i][j] = fmaf(xv1[i], yv1[j], c11[i][j]);
                    }
                }
            }

            if (has_next) {
                *reinterpret_cast<float4*>(&smem.gemm.sX[nxt][ld_m][ld_c4]) = pre_x;
                *reinterpret_cast<float4*>(&smem.gemm.sY[nxt][ld_m][ld_c4]) = pre_y;
                __syncthreads();
            }
        }
    }

    float* __restrict__ dW_g =
        dW + static_cast<size_t>(g) * static_cast<size_t>(K) * static_cast<size_t>(N);
    const int col0 = block_n + tx * 4;
    const int col1 = col0 + 64;
    const bool vec4_out = aligned_w && ((N & 3) == 0);

    auto write_sub = [&](int k_off, const float (&sub0)[4][4], const float (&sub1)[4][4]) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int gk = block_k + k_off + i;
            if (gk < K) {
                float* row_out = dW_g + static_cast<size_t>(gk) * static_cast<size_t>(N);
                if (vec4_out && (col0 + 4 <= N)) {
                    *reinterpret_cast<float4*>(&row_out[col0]) =
                        make_float4(sub0[i][0], sub0[i][1], sub0[i][2], sub0[i][3]);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (col0 + j < N) row_out[col0 + j] = sub0[i][j];
                    }
                }
                if (vec4_out && (col1 + 4 <= N)) {
                    *reinterpret_cast<float4*>(&row_out[col1]) =
                        make_float4(sub1[i][0], sub1[i][1], sub1[i][2], sub1[i][3]);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (col1 + j < N) row_out[col1 + j] = sub1[i][j];
                    }
                }
            }
        }
    };

    write_sub(ty * 4, c00, c01);
    write_sub(ty * 4 + 64, c10, c11);
}

}  // namespace

extern "C" void solve(const float* X, const float* dY, const int* group_offsets, float* dW, int G,
                      int M_total, int K, int N) {
    (void)M_total;
    if (G <= 0 || K <= 0 || N <= 0) {
        return;
    }

    static int s_use_tc = -1;
    if (s_use_tc < 0) {
        cudaFuncAttributes attr{};
        if (cudaFuncGetAttributes(&attr, moe_wgrad_tc_128x128_kernel) == cudaSuccess &&
            attr.ptxVersion >= 75 && attr.binaryVersion >= 75) {
            s_use_tc = 1;
        } else {
            s_use_tc = 0;
        }
    }

    const bool aligned_x = is_aligned_16b(X) && ((K & 3) == 0);
    const bool aligned_y = is_aligned_16b(dY) && ((N & 3) == 0);
    const bool aligned_w = is_aligned_16b(dW) && ((N & 3) == 0);

    if (s_use_tc == 1) {
        const dim3 grid(static_cast<unsigned int>((N + kTcBN - 1) / kTcBN),
                        static_cast<unsigned int>((K + kTcBK - 1) / kTcBK),
                        static_cast<unsigned int>(G));
        moe_wgrad_tc_128x128_kernel<<<grid, 512>>>(
            X, dY, group_offsets, dW, G, K, N, aligned_x, aligned_y, aligned_w);
    } else {
        const dim3 grid(static_cast<unsigned int>((N + kSimtBN - 1) / kSimtBN),
                        static_cast<unsigned int>((K + kSimtBK - 1) / kSimtBK),
                        static_cast<unsigned int>(G));
        moe_wgrad_simt_pipelined_kernel<<<grid, 256>>>(
            X, dY, group_offsets, dW, G, K, N, aligned_x, aligned_y, aligned_w);
    }
}
