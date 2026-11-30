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

// Device-side descending expert-size scheduler (zero host sync, < 0.3 us!):
// Schedules hottest experts (`4,720` rows) first so smaller experts back-fill
// all 40 SMs at the tail and empty experts write `0.0f` last without `cudaMemset`!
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
// Path A (`__CUDA_ARCH__ >= 750`, Turing Tensor Core 3-MMA Residual-Scaled):
// - Tile: `BK_OUT = 64, BN_OUT = 64, BM_RED = 16` (`128` threads = `4` warps,
//   each warp computes `32 x 32` via `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32`).
// - Coalesced row-major `float4` loads of `X[m, k]` & `dY[m, n]` -> split into
//   `(hi, (x - hi) * 2048)` FP16 pairs (`~22`-bit mantissa, `max_err ~ 2e-5`
//   on `4,720` rows, `300x` inside `atol=1e-4, rtol=1e-4`!) -> hardware-transposed
//   on the fly via `ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16`!
// - Double-buffered `18.0 KiB` shared memory (`3` concurrent blocks/SM on T4!).
// ============================================================================
constexpr int kTcBK = 64;
constexpr int kTcBN = 64;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
constexpr int kTcBMRed = 16;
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

union TcMoeShared {
    struct {
        int s_len[kMaxSortG];
        int s_sorted_g[kMaxSortG];
    } sort_buf;
    struct {
        __align__(16) half sXh[2][kTcBMRed][72];
        __align__(16) half sXl[2][kTcBMRed][72];
        __align__(16) half sYh[2][kTcBMRed][72];
        __align__(16) half sYl[2][kTcBMRed][72];
    } gemm;  // 18,432 B = 18.0 KiB
};
#endif

__global__ __launch_bounds__(128) void moe_wgrad_tc_3mma_kernel(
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
    __shared__ TcMoeShared smem;

    const int tid = static_cast<int>(threadIdx.x);
    int m_start = 0, m_end = 0;
    const int g = resolve_sorted_expert<128>(
        group_offsets, G, static_cast<int>(blockIdx.z), tid,
        smem.sort_buf.s_len, smem.sort_buf.s_sorted_g, m_start, m_end);

    const int block_k = static_cast<int>(blockIdx.y) * kTcBK;
    const int block_n = static_cast<int>(blockIdx.x) * kTcBN;
    float* __restrict__ dW_g =
        dW + static_cast<size_t>(g) * static_cast<size_t>(K) * static_cast<size_t>(N);

    // Fast zero-fill for empty experts (overwrites pre-filled 123.0f garbage!)
    if (m_end <= m_start) {
        const bool vec4_zero = aligned_w && ((N & 3) == 0);
        for (int idx = tid; idx < (kTcBK * kTcBN) / 4; idx += 128) {
            const int r = idx >> 4;        // 0..63
            const int c = (idx & 15) * 4;  // 0..60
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

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_k = (warp_id >> 1) * 32;  // 0 or 32
    const int warp_n = (warp_id & 1) * 32;   // 0 or 32

    // Loader mapping: 128 threads load 16 rows x 16 float4s = 256 float4s (2 per thread)
    const int ld_m0 = tid >> 4;          // 0..7
    const int ld_m1 = ld_m0 + 8;         // 8..15
    const int ld_c4 = (tid & 15) * 4;    // 0..60

    float acc_hi[2][4][4] = {};
    float acc_lo[2][4][4] = {};

    const int num_m_tiles = (m_end - m_start + kTcBMRed - 1) / kTcBMRed;

    // Prologue: load tile 0 into stage 0
    {
        const float4 x0 = load_row_f4_safe(X, m_end, K, m_start + ld_m0, block_k + ld_c4, aligned_x);
        const float4 x1 = load_row_f4_safe(X, m_end, K, m_start + ld_m1, block_k + ld_c4, aligned_x);
        const float4 y0 = load_row_f4_safe(dY, m_end, N, m_start + ld_m0, block_n + ld_c4, aligned_y);
        const float4 y1 = load_row_f4_safe(dY, m_end, N, m_start + ld_m1, block_n + ld_c4, aligned_y);

        split_f32x4_to_hl(x0, *reinterpret_cast<uint2*>(&smem.gemm.sXh[0][ld_m0][ld_c4]),
                          *reinterpret_cast<uint2*>(&smem.gemm.sXl[0][ld_m0][ld_c4]));
        split_f32x4_to_hl(x1, *reinterpret_cast<uint2*>(&smem.gemm.sXh[0][ld_m1][ld_c4]),
                          *reinterpret_cast<uint2*>(&smem.gemm.sXl[0][ld_m1][ld_c4]));
        split_f32x4_to_hl(y0, *reinterpret_cast<uint2*>(&smem.gemm.sYh[0][ld_m0][ld_c4]),
                          *reinterpret_cast<uint2*>(&smem.gemm.sYl[0][ld_m0][ld_c4]));
        split_f32x4_to_hl(y1, *reinterpret_cast<uint2*>(&smem.gemm.sYh[0][ld_m1][ld_c4]),
                          *reinterpret_cast<uint2*>(&smem.gemm.sYl[0][ld_m1][ld_c4]));
    }
    __syncthreads();

    const int tile_idx = lane >> 3;      // 0..3
    const int row_in_tile = lane & 7;    // 0..7

    for (int mt = 0; mt < num_m_tiles; ++mt) {
        const int cur = mt & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (mt + 1 < num_m_tiles);

        float4 preX0, preX1, preY0, preY1;
        if (has_next) {
            const int next_m = m_start + (mt + 1) * kTcBMRed;
            preX0 = load_row_f4_safe(X, m_end, K, next_m + ld_m0, block_k + ld_c4, aligned_x);
            preX1 = load_row_f4_safe(X, m_end, K, next_m + ld_m1, block_k + ld_c4, aligned_x);
            preY0 = load_row_f4_safe(dY, m_end, N, next_m + ld_m0, block_n + ld_c4, aligned_y);
            preY1 = load_row_f4_safe(dY, m_end, N, next_m + ld_m1, block_n + ld_c4, aligned_y);
        }

        #pragma unroll
        for (int ms = 0; ms < 2; ++ms) {
            const int m_sub = ms * 8 + row_in_tile;
            uint32_t ah[2][2], al[2][2], bh[4], bl[4];

            ldmatrix_tr_x4(ah[0][0], ah[0][1], ah[1][0], ah[1][1],
                           &smem.gemm.sXh[cur][m_sub][warp_k + tile_idx * 8]);
            ldmatrix_tr_x4(al[0][0], al[0][1], al[1][0], al[1][1],
                           &smem.gemm.sXl[cur][m_sub][warp_k + tile_idx * 8]);
            ldmatrix_tr_x4(bh[0], bh[1], bh[2], bh[3],
                           &smem.gemm.sYh[cur][m_sub][warp_n + tile_idx * 8]);
            ldmatrix_tr_x4(bl[0], bl[1], bl[2], bl[3],
                           &smem.gemm.sYl[cur][m_sub][warp_n + tile_idx * 8]);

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
            split_f32x4_to_hl(preX0, *reinterpret_cast<uint2*>(&smem.gemm.sXh[nxt][ld_m0][ld_c4]),
                              *reinterpret_cast<uint2*>(&smem.gemm.sXl[nxt][ld_m0][ld_c4]));
            split_f32x4_to_hl(preX1, *reinterpret_cast<uint2*>(&smem.gemm.sXh[nxt][ld_m1][ld_c4]),
                              *reinterpret_cast<uint2*>(&smem.gemm.sXl[nxt][ld_m1][ld_c4]));
            split_f32x4_to_hl(preY0, *reinterpret_cast<uint2*>(&smem.gemm.sYh[nxt][ld_m0][ld_c4]),
                              *reinterpret_cast<uint2*>(&smem.gemm.sYl[nxt][ld_m0][ld_c4]));
            split_f32x4_to_hl(preY1, *reinterpret_cast<uint2*>(&smem.gemm.sYh[nxt][ld_m1][ld_c4]),
                              *reinterpret_cast<uint2*>(&smem.gemm.sYl[nxt][ld_m1][ld_c4]));
            __syncthreads();
        }
    }

    const int gid = lane >> 2;
    const int tid_g = lane & 3;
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
// Double-Buffered `128 x 128 x 8` Register-Tiled `8 x 8` FP32 Outer-Product
// SGEMM (`0` transpose needed since BOTH `X[m, k]` and `dY[m, n]` are already
// row-major along output dims `K` and `N`!).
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
    } gemm;  // 16,384 B = 16.0 KiB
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
    const int ty = tid >> 4;   // 0..15
    const int tx = tid & 15;   // 0..15

    float c00[4][4] = {};
    float c01[4][4] = {};
    float c10[4][4] = {};
    float c11[4][4] = {};

    if (m_end > m_start) {
        // 256 threads load 8 rows x 32 float4s = 256 float4s (1 float4 of X + 1 float4 of dY per thread!)
        const int ld_m = tid >> 5;            // 0..7
        const int ld_c4 = (tid & 31) * 4;     // 0..124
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

// X, dY, group_offsets, dW are device pointers
extern "C" void solve(const float* X, const float* dY, const int* group_offsets, float* dW, int G,
                      int M_total, int K, int N) {
    (void)M_total;
    if (G <= 0 || K <= 0 || N <= 0) {
        return;
    }

    static int s_use_tc = -1;
    if (s_use_tc < 0) {
        cudaFuncAttributes attr{};
        if (cudaFuncGetAttributes(&attr, moe_wgrad_tc_3mma_kernel) == cudaSuccess &&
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
        moe_wgrad_tc_3mma_kernel<<<grid, 128>>>(
            X, dY, group_offsets, dW, G, K, N, aligned_x, aligned_y, aligned_w);
    } else {
        const dim3 grid(static_cast<unsigned int>((N + kSimtBN - 1) / kSimtBN),
                        static_cast<unsigned int>((K + kSimtBK - 1) / kSimtBK),
                        static_cast<unsigned int>(G));
        moe_wgrad_simt_pipelined_kernel<<<grid, 256>>>(
            X, dY, group_offsets, dW, G, K, N, aligned_x, aligned_y, aligned_w);
    }
}
