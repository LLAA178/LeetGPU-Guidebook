#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kWarpSize = 32;
constexpr int kThreads = 128;  // 4 warps per block
constexpr int kHalf2Stride = 66;   // 64 half2 (128 elems) + 2 half2 padding
constexpr int kTile32Stride = 18;  // 16 half2 (32 elems) + 2 half2 padding

#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750)
__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
constexpr int kHalfStride = 132;   // 128 half + 4 half padding

__device__ __forceinline__ void split_f32_to_half2(float x, float y, uint32_t& hi, uint32_t& lo) {
    __half hx = __float2half(x);
    __half hy = __float2half(y);
    __half lx = __float2half(x - __half2float(hx));
    __half ly = __float2half(y - __half2float(hy));
    __half2 h2 = __halves2half2(hx, hy);
    __half2 l2 = __halves2half2(lx, ly);
    hi = *reinterpret_cast<const uint32_t*>(&h2);
    lo = *reinterpret_cast<const uint32_t*>(&l2);
}

__device__ __forceinline__ void mma_m16n8k8_f32(float& d0,
                                                float& d1,
                                                float& d2,
                                                float& d3,
                                                uint32_t a0,
                                                uint32_t a1,
                                                uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(b0));
}

__device__ __forceinline__ void mma_3x_m16n8k8_f32(float& d0,
                                                   float& d1,
                                                   float& d2,
                                                   float& d3,
                                                   uint32_t a0_hi,
                                                   uint32_t a1_hi,
                                                   uint32_t a0_lo,
                                                   uint32_t a1_lo,
                                                   uint32_t b0_hi,
                                                   uint32_t b0_lo) {
    mma_m16n8k8_f32(d0, d1, d2, d3, a0_hi, a1_hi, b0_hi);
    mma_m16n8k8_f32(d0, d1, d2, d3, a0_hi, a1_hi, b0_lo);
    mma_m16n8k8_f32(d0, d1, d2, d3, a0_lo, a1_lo, b0_hi);
}

__device__ __forceinline__ void load_tile32_to_smem(const float* __restrict__ src,
                                                    uint32_t* __restrict__ s_hi,
                                                    uint32_t* __restrict__ s_lo,
                                                    int row_start,
                                                    int num_rows,
                                                    int d,
                                                    int tid) {
    if ((d & 3) == 0) {
        // Vectorized float4 path: 32 rows * 32 float4 = 1024 float4; 128 threads -> 8 iters
        const int d4 = d >> 2;
#pragma unroll
        for (int idx = tid; idx < 32 * 32; idx += kThreads) {
            const int r = idx >> 5;
            const int c4 = idx & 31;
            const int gr = row_start + r;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (gr < num_rows && c4 < d4) {
                v = reinterpret_cast<const float4*>(src + static_cast<size_t>(gr) * d)[c4];
            }
            uint32_t hi0, lo0, hi1, lo1;
            split_f32_to_half2(v.x, v.y, hi0, lo0);
            split_f32_to_half2(v.z, v.w, hi1, lo1);
            const int base = r * kHalf2Stride + c4 * 2;
            s_hi[base] = hi0;
            s_lo[base] = lo0;
            s_hi[base + 1] = hi1;
            s_lo[base + 1] = lo1;
        }
    } else {
        for (int idx = tid; idx < 32 * 64; idx += kThreads) {
            const int r = idx >> 6;
            const int c2 = idx & 63;
            const int gr = row_start + r;
            const int gc = c2 * 2;
            float v0 = 0.0f;
            float v1 = 0.0f;
            if (gr < num_rows) {
                const float* row_ptr = src + static_cast<size_t>(gr) * d;
                if (gc < d) v0 = row_ptr[gc];
                if (gc + 1 < d) v1 = row_ptr[gc + 1];
            }
            uint32_t hi, lo;
            split_f32_to_half2(v0, v1, hi, lo);
            s_hi[r * kHalf2Stride + c2] = hi;
            s_lo[r * kHalf2Stride + c2] = lo;
        }
    }
}

__device__ __forceinline__ uint32_t pack_col_half2(const uint16_t* __restrict__ s_half,
                                                   int k_row,
                                                   int n_col) {
    uint32_t h0 = s_half[k_row * kHalfStride + n_col];
    uint32_t h1 = s_half[(k_row + 1) * kHalfStride + n_col];
    return h0 | (h1 << 16);
}
#endif

// ============================================================================
// Pass 1: Compute L[i] = logsumexp(Q[i] K^T / sqrt(d)) and D[i] = sum_j P_ij dP_ij
// Grid: ceil(M / 64), Block: 128 (4 warps, 16 Q rows per warp)
// ============================================================================
__global__ void __launch_bounds__(kThreads, 2)
bwd_ld_kernel(const float* __restrict__ Q,
              const float* __restrict__ K,
              const float* __restrict__ V,
              const float* __restrict__ dO,
              float* __restrict__ L,
              float* __restrict__ D,
              int M,
              int N,
              int d,
              float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    __shared__ uint32_t s_hi[32 * kHalf2Stride];
    __shared__ uint32_t s_lo[32 * kHalf2Stride];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tid_in_grp = lane & 3;

    const int q_base = blockIdx.x * 64 + warp_id * 16;
    const int row0 = q_base + group;
    const int row1 = row0 + 8;

    const int k_tiles = (d + 7) >> 3;  // <= 16

    // Load Q and dO (16 x d per warp) into FP16-split registers
    uint32_t q_hi[16][2], q_lo[16][2];
    uint32_t do_hi[16][2], do_lo[16][2];
#pragma unroll
    for (int kt = 0; kt < 16; ++kt) {
        const int col = kt * 8 + tid_in_grp * 2;
        float q00 = 0.0f, q01 = 0.0f, q10 = 0.0f, q11 = 0.0f;
        float o00 = 0.0f, o01 = 0.0f, o10 = 0.0f, o11 = 0.0f;
        if (kt < k_tiles) {
            if (row0 < M) {
                const float* qp = Q + static_cast<size_t>(row0) * d;
                const float* op = dO + static_cast<size_t>(row0) * d;
                if (col < d) { q00 = qp[col]; o00 = op[col]; }
                if (col + 1 < d) { q01 = qp[col + 1]; o01 = op[col + 1]; }
            }
            if (row1 < M) {
                const float* qp = Q + static_cast<size_t>(row1) * d;
                const float* op = dO + static_cast<size_t>(row1) * d;
                if (col < d) { q10 = qp[col]; o10 = op[col]; }
                if (col + 1 < d) { q11 = qp[col + 1]; o11 = op[col + 1]; }
            }
        }
        split_f32_to_half2(q00, q01, q_hi[kt][0], q_lo[kt][0]);
        split_f32_to_half2(q10, q11, q_hi[kt][1], q_lo[kt][1]);
        split_f32_to_half2(o00, o01, do_hi[kt][0], do_lo[kt][0]);
        split_f32_to_half2(o10, o11, do_hi[kt][1], do_lo[kt][1]);
    }

    float m0 = -INFINITY, l0 = 0.0f, num0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f, num1 = 0.0f;

    for (int j_start = 0; j_start < N; j_start += 32) {
        // 1. Load K tile -> compute S = Q K^T (16 x 32 per warp)
        load_tile32_to_smem(K, s_hi, s_lo, j_start, N, d, tid);
        __syncthreads();

        float s[4][4] = {{0.0f}};
#pragma unroll
        for (int kt = 0; kt < 16; ++kt) {
            if (kt < k_tiles) {
                const int c2 = kt * 4 + tid_in_grp;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int k_row = nt * 8 + group;
                    const uint32_t b_hi = s_hi[k_row * kHalf2Stride + c2];
                    const uint32_t b_lo = s_lo[k_row * kHalf2Stride + c2];
                    mma_3x_m16n8k8_f32(s[nt][0], s[nt][1], s[nt][2], s[nt][3],
                                       q_hi[kt][0], q_hi[kt][1], q_lo[kt][0], q_lo[kt][1],
                                       b_hi, b_lo);
                }
            }
        }
        __syncthreads();

        // 2. Load V tile -> compute dP = dO V^T (16 x 32 per warp)
        load_tile32_to_smem(V, s_hi, s_lo, j_start, N, d, tid);
        __syncthreads();

        float dp[4][4] = {{0.0f}};
#pragma unroll
        for (int kt = 0; kt < 16; ++kt) {
            if (kt < k_tiles) {
                const int c2 = kt * 4 + tid_in_grp;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int v_row = nt * 8 + group;
                    const uint32_t b_hi = s_hi[v_row * kHalf2Stride + c2];
                    const uint32_t b_lo = s_lo[v_row * kHalf2Stride + c2];
                    mma_3x_m16n8k8_f32(dp[nt][0], dp[nt][1], dp[nt][2], dp[nt][3],
                                       do_hi[kt][0], do_hi[kt][1], do_lo[kt][0], do_lo[kt][1],
                                       b_hi, b_lo);
                }
            }
        }
        __syncthreads();

        // 3. Online softmax + D numerator update across 32 columns (4 threads per group)
        float tile_m0 = -INFINITY;
        float tile_m1 = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int j0 = j_start + nt * 8 + tid_in_grp * 2;
            const int j1 = j0 + 1;
            s[nt][0] = (j0 < N) ? s[nt][0] * scale : -INFINITY;
            s[nt][1] = (j1 < N) ? s[nt][1] * scale : -INFINITY;
            s[nt][2] = (j0 < N) ? s[nt][2] * scale : -INFINITY;
            s[nt][3] = (j1 < N) ? s[nt][3] * scale : -INFINITY;
            tile_m0 = fmaxf(tile_m0, fmaxf(s[nt][0], s[nt][1]));
            tile_m1 = fmaxf(tile_m1, fmaxf(s[nt][2], s[nt][3]));
        }
        tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffff, tile_m0, 1));
        tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffff, tile_m0, 2));
        tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffff, tile_m1, 1));
        tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffff, tile_m1, 2));

        const float m0_new = fmaxf(m0, tile_m0);
        const float m1_new = fmaxf(m1, tile_m1);
        const float alpha0 = __expf(m0 - m0_new);
        const float alpha1 = __expf(m1 - m1_new);

        float sum_p0 = 0.0f, sum_num0 = 0.0f;
        float sum_p1 = 0.0f, sum_num1 = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float p00 = __expf(s[nt][0] - m0_new);
            const float p01 = __expf(s[nt][1] - m0_new);
            const float p10 = __expf(s[nt][2] - m1_new);
            const float p11 = __expf(s[nt][3] - m1_new);
            sum_p0 += p00 + p01;
            sum_num0 = fmaf(p00, dp[nt][0], fmaf(p01, dp[nt][1], sum_num0));
            sum_p1 += p10 + p11;
            sum_num1 = fmaf(p10, dp[nt][2], fmaf(p11, dp[nt][3], sum_num1));
        }
        sum_p0 += __shfl_xor_sync(0xffffffff, sum_p0, 1);
        sum_p0 += __shfl_xor_sync(0xffffffff, sum_p0, 2);
        sum_num0 += __shfl_xor_sync(0xffffffff, sum_num0, 1);
        sum_num0 += __shfl_xor_sync(0xffffffff, sum_num0, 2);

        sum_p1 += __shfl_xor_sync(0xffffffff, sum_p1, 1);
        sum_p1 += __shfl_xor_sync(0xffffffff, sum_p1, 2);
        sum_num1 += __shfl_xor_sync(0xffffffff, sum_num1, 1);
        sum_num1 += __shfl_xor_sync(0xffffffff, sum_num1, 2);

        l0 = l0 * alpha0 + sum_p0;
        num0 = num0 * alpha0 + sum_num0;
        m0 = m0_new;

        l1 = l1 * alpha1 + sum_p1;
        num1 = num1 * alpha1 + sum_num1;
        m1 = m1_new;
    }

    if (tid_in_grp == 0) {
        if (row0 < M) {
            L[row0] = m0 + logf(l0);
            D[row0] = num0 / l0;
        }
        if (row1 < M) {
            L[row1] = m1 + logf(l1);
            D[row1] = num1 / l1;
        }
    }
#else
    // Complete SIMT fallback for __CUDA_ARCH__ < 750 (1 warp per 16 rows in block)
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int q_base = blockIdx.x * 64 + warp_id * 16;

    for (int r = 0; r < 16; ++r) {
        const int row = q_base + r;
        if (row >= M) break;
        const float* q_row = Q + static_cast<size_t>(row) * d;
        const float* do_row = dO + static_cast<size_t>(row) * d;

        float q_reg[4], do_reg[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int col = lane + e * 32;
            q_reg[e] = (col < d) ? q_row[col] : 0.0f;
            do_reg[e] = (col < d) ? do_row[col] : 0.0f;
        }

        float m = -INFINITY, l = 0.0f, num = 0.0f;
        for (int j = 0; j < N; ++j) {
            const float* k_row = K + static_cast<size_t>(j) * d;
            const float* v_row = V + static_cast<size_t>(j) * d;
            float qk = 0.0f, dov = 0.0f;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int col = lane + e * 32;
                if (col < d) {
                    qk = fmaf(q_reg[e], k_row[col], qk);
                    dov = fmaf(do_reg[e], v_row[col], dov);
                }
            }
            float score = __shfl_sync(0xffffffff, warp_reduce_sum(qk), 0) * scale;
            float dp = __shfl_sync(0xffffffff, warp_reduce_sum(dov), 0);
            float m_new = fmaxf(m, score);
            float alpha = expf(m - m_new);
            float p = expf(score - m_new);
            l = l * alpha + p;
            num = num * alpha + p * dp;
            m = m_new;
        }
        if (lane == 0) {
            L[row] = m + logf(l);
            D[row] = num / l;
        }
    }
#endif
}

// ============================================================================
// Pass 2: Compute dK and dV (zero atomics)
// Grid: ceil(N / 32), Block: 128 (2 x 2 warp grid: 16 K/V rows x 64 d-cols per warp)
// ============================================================================
__global__ void __launch_bounds__(kThreads, 1)
bwd_dkdv_kernel(const float* __restrict__ Q,
                const float* __restrict__ K,
                const float* __restrict__ V,
                const float* __restrict__ dO,
                const float* __restrict__ L,
                const float* __restrict__ D,
                float* __restrict__ dK,
                float* __restrict__ dV,
                int M,
                int N,
                int d,
                float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    extern __shared__ uint32_t smem[];
    uint32_t* sK_hi = smem;
    uint32_t* sK_lo = sK_hi + 32 * kHalf2Stride;
    uint32_t* sV_hi = sK_lo + 32 * kHalf2Stride;
    uint32_t* sV_lo = sV_hi + 32 * kHalf2Stride;
    uint32_t* sX_hi = sV_lo + 32 * kHalf2Stride;
    uint32_t* sX_lo = sX_hi + 32 * kHalf2Stride;
    uint32_t* sP_hi = sX_lo + 32 * kHalf2Stride;
    uint32_t* sP_lo = sP_hi + 32 * kTile32Stride;
    float* sL = reinterpret_cast<float*>(sP_lo + 32 * kTile32Stride);
    float* sD = sL + 32;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int warp_m = warp_id >> 1;  // 0 or 1 (16 rows of K/V)
    const int warp_n = warp_id & 1;   // 0 or 1 (64 cols of dK/dV, or 16 rows of Q/dO)
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tid_in_grp = lane & 3;

    const int kv_start = blockIdx.x * 32;
    const int k_tiles = (d + 7) >> 3;

    load_tile32_to_smem(K, sK_hi, sK_lo, kv_start, N, d, tid);
    load_tile32_to_smem(V, sV_hi, sV_lo, kv_start, N, d, tid);
    __syncthreads();

    float dk[8][4] = {{0.0f}};
    float dv[8][4] = {{0.0f}};

    const uint16_t* sX_hi_h = reinterpret_cast<const uint16_t*>(sX_hi);
    const uint16_t* sX_lo_h = reinterpret_cast<const uint16_t*>(sX_lo);

    for (int i_start = 0; i_start < M; i_start += 32) {
        // 1. Load Q tile + L/D
        load_tile32_to_smem(Q, sX_hi, sX_lo, i_start, M, d, tid);
        if (tid < 32) {
            const int gi = i_start + tid;
            sL[tid] = (gi < M) ? L[gi] : 0.0f;
            sD[tid] = (gi < M) ? D[gi] : 0.0f;
        }
        __syncthreads();

        // 2. S^T = K Q^T (32 x 32, each warp computes 16 x 16)
        float s[2][4] = {{0.0f}};
        for (int kt = 0; kt < k_tiles; ++kt) {
            const int c2 = kt * 4 + tid_in_grp;
            const int kr0 = warp_m * 16 + group;
            const int kr1 = kr0 + 8;
            const uint32_t a0_hi = sK_hi[kr0 * kHalf2Stride + c2];
            const uint32_t a1_hi = sK_hi[kr1 * kHalf2Stride + c2];
            const uint32_t a0_lo = sK_lo[kr0 * kHalf2Stride + c2];
            const uint32_t a1_lo = sK_lo[kr1 * kHalf2Stride + c2];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int qr = warp_n * 16 + nt * 8 + group;
                const uint32_t b_hi = sX_hi[qr * kHalf2Stride + c2];
                const uint32_t b_lo = sX_lo[qr * kHalf2Stride + c2];
                mma_3x_m16n8k8_f32(s[nt][0], s[nt][1], s[nt][2], s[nt][3],
                                   a0_hi, a1_hi, a0_lo, a1_lo, b_hi, b_lo);
            }
        }
        __syncthreads();

        // 3. Load dO tile -> compute dP^T = V dO^T (16 x 16 per warp)
        load_tile32_to_smem(dO, sX_hi, sX_lo, i_start, M, d, tid);
        __syncthreads();

        float dp[2][4] = {{0.0f}};
        for (int kt = 0; kt < k_tiles; ++kt) {
            const int c2 = kt * 4 + tid_in_grp;
            const int vr0 = warp_m * 16 + group;
            const int vr1 = vr0 + 8;
            const uint32_t a0_hi = sV_hi[vr0 * kHalf2Stride + c2];
            const uint32_t a1_hi = sV_hi[vr1 * kHalf2Stride + c2];
            const uint32_t a0_lo = sV_lo[vr0 * kHalf2Stride + c2];
            const uint32_t a1_lo = sV_lo[vr1 * kHalf2Stride + c2];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int dor = warp_n * 16 + nt * 8 + group;
                const uint32_t b_hi = sX_hi[dor * kHalf2Stride + c2];
                const uint32_t b_lo = sX_lo[dor * kHalf2Stride + c2];
                mma_3x_m16n8k8_f32(dp[nt][0], dp[nt][1], dp[nt][2], dp[nt][3],
                                   a0_hi, a1_hi, a0_lo, a1_lo, b_hi, b_lo);
            }
        }

        // 4. Compute P^T and store to sP_hi/lo (also keep P^T in s for dS^T)
        const int r0 = warp_m * 16 + group;
        const int r1 = r0 + 8;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int c0 = warp_n * 16 + nt * 8 + tid_in_grp * 2;
            const int c1 = c0 + 1;
            const bool v0 = (i_start + c0 < M);
            const bool v1 = (i_start + c1 < M);
            const float p00 = v0 ? __expf(s[nt][0] * scale - sL[c0]) : 0.0f;
            const float p01 = v1 ? __expf(s[nt][1] * scale - sL[c1]) : 0.0f;
            const float p10 = v0 ? __expf(s[nt][2] * scale - sL[c0]) : 0.0f;
            const float p11 = v1 ? __expf(s[nt][3] * scale - sL[c1]) : 0.0f;
            s[nt][0] = p00;
            s[nt][1] = p01;
            s[nt][2] = p10;
            s[nt][3] = p11;

            uint32_t hi0, lo0, hi1, lo1;
            split_f32_to_half2(p00, p01, hi0, lo0);
            split_f32_to_half2(p10, p11, hi1, lo1);
            const int c2 = c0 >> 1;
            sP_hi[r0 * kTile32Stride + c2] = hi0;
            sP_lo[r0 * kTile32Stride + c2] = lo0;
            sP_hi[r1 * kTile32Stride + c2] = hi1;
            sP_lo[r1 * kTile32Stride + c2] = lo1;
        }
        __syncthreads();

        // 5. dV += P^T @ dO (16 x 64 per warp)
        const int n_tiles = (d > warp_n * 64) ? min(8, (d - warp_n * 64 + 7) >> 3) : 0;
        for (int kt = 0; kt < 4; ++kt) {
            const int c2 = kt * 4 + tid_in_grp;
            const uint32_t a0_hi = sP_hi[r0 * kTile32Stride + c2];
            const uint32_t a1_hi = sP_hi[r1 * kTile32Stride + c2];
            const uint32_t a0_lo = sP_lo[r0 * kTile32Stride + c2];
            const uint32_t a1_lo = sP_lo[r1 * kTile32Stride + c2];
            const int k_row = kt * 8 + tid_in_grp * 2;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                if (nt < n_tiles) {
                    const int n_col = warp_n * 64 + nt * 8 + group;
                    const uint32_t b_hi = pack_col_half2(sX_hi_h, k_row, n_col);
                    const uint32_t b_lo = pack_col_half2(sX_lo_h, k_row, n_col);
                    mma_3x_m16n8k8_f32(dv[nt][0], dv[nt][1], dv[nt][2], dv[nt][3],
                                       a0_hi, a1_hi, a0_lo, a1_lo, b_hi, b_lo);
                }
            }
        }
        __syncthreads();

        // 6. Compute dS^T = P^T * (dP^T - D) * scale into sP_hi/lo, reload Q into sX_hi/lo
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int c0 = warp_n * 16 + nt * 8 + tid_in_grp * 2;
            const int c1 = c0 + 1;
            const float ds00 = s[nt][0] * (dp[nt][0] - sD[c0]) * scale;
            const float ds01 = s[nt][1] * (dp[nt][1] - sD[c1]) * scale;
            const float ds10 = s[nt][2] * (dp[nt][2] - sD[c0]) * scale;
            const float ds11 = s[nt][3] * (dp[nt][3] - sD[c1]) * scale;

            uint32_t hi0, lo0, hi1, lo1;
            split_f32_to_half2(ds00, ds01, hi0, lo0);
            split_f32_to_half2(ds10, ds11, hi1, lo1);
            const int c2 = c0 >> 1;
            sP_hi[r0 * kTile32Stride + c2] = hi0;
            sP_lo[r0 * kTile32Stride + c2] = lo0;
            sP_hi[r1 * kTile32Stride + c2] = hi1;
            sP_lo[r1 * kTile32Stride + c2] = lo1;
        }
        load_tile32_to_smem(Q, sX_hi, sX_lo, i_start, M, d, tid);
        __syncthreads();

        // 7. dK += dS^T @ Q (16 x 64 per warp)
        for (int kt = 0; kt < 4; ++kt) {
            const int c2 = kt * 4 + tid_in_grp;
            const uint32_t a0_hi = sP_hi[r0 * kTile32Stride + c2];
            const uint32_t a1_hi = sP_hi[r1 * kTile32Stride + c2];
            const uint32_t a0_lo = sP_lo[r0 * kTile32Stride + c2];
            const uint32_t a1_lo = sP_lo[r1 * kTile32Stride + c2];
            const int k_row = kt * 8 + tid_in_grp * 2;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                if (nt < n_tiles) {
                    const int n_col = warp_n * 64 + nt * 8 + group;
                    const uint32_t b_hi = pack_col_half2(sX_hi_h, k_row, n_col);
                    const uint32_t b_lo = pack_col_half2(sX_lo_h, k_row, n_col);
                    mma_3x_m16n8k8_f32(dk[nt][0], dk[nt][1], dk[nt][2], dk[nt][3],
                                       a0_hi, a1_hi, a0_lo, a1_lo, b_hi, b_lo);
                }
            }
        }
        __syncthreads();
    }

    // Store dK and dV
    const int gr0 = kv_start + warp_m * 16 + group;
    const int gr1 = gr0 + 8;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int gc0 = warp_n * 64 + nt * 8 + tid_in_grp * 2;
        const int gc1 = gc0 + 1;
        if (gr0 < N) {
            if (gc0 < d) {
                dK[static_cast<size_t>(gr0) * d + gc0] = dk[nt][0];
                dV[static_cast<size_t>(gr0) * d + gc0] = dv[nt][0];
            }
            if (gc1 < d) {
                dK[static_cast<size_t>(gr0) * d + gc1] = dk[nt][1];
                dV[static_cast<size_t>(gr0) * d + gc1] = dv[nt][1];
            }
        }
        if (gr1 < N) {
            if (gc0 < d) {
                dK[static_cast<size_t>(gr1) * d + gc0] = dk[nt][2];
                dV[static_cast<size_t>(gr1) * d + gc0] = dv[nt][2];
            }
            if (gc1 < d) {
                dK[static_cast<size_t>(gr1) * d + gc1] = dk[nt][3];
                dV[static_cast<size_t>(gr1) * d + gc1] = dv[nt][3];
            }
        }
    }
#else
    // Complete SIMT fallback for __CUDA_ARCH__ < 750
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int kv_base = blockIdx.x * 32 + warp_id * 8;

    for (int r = 0; r < 8; ++r) {
        const int j = kv_base + r;
        if (j >= N) break;
        const float* k_row = K + static_cast<size_t>(j) * d;
        const float* v_row = V + static_cast<size_t>(j) * d;
        float k_reg[4], v_reg[4], dk_reg[4] = {0.0f}, dv_reg[4] = {0.0f};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int col = lane + e * 32;
            k_reg[e] = (col < d) ? k_row[col] : 0.0f;
            v_reg[e] = (col < d) ? v_row[col] : 0.0f;
        }
        for (int i = 0; i < M; ++i) {
            const float* q_row = Q + static_cast<size_t>(i) * d;
            const float* do_row = dO + static_cast<size_t>(i) * d;
            float qk = 0.0f, dov = 0.0f;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int col = lane + e * 32;
                if (col < d) {
                    qk = fmaf(q_row[col], k_reg[e], qk);
                    dov = fmaf(do_row[col], v_reg[e], dov);
                }
            }
            float score = __shfl_sync(0xffffffff, warp_reduce_sum(qk), 0) * scale;
            float dp = __shfl_sync(0xffffffff, warp_reduce_sum(dov), 0);
            float p = expf(score - L[i]);
            float ds = p * (dp - D[i]) * scale;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int col = lane + e * 32;
                if (col < d) {
                    dv_reg[e] = fmaf(p, do_row[col], dv_reg[e]);
                    dk_reg[e] = fmaf(ds, q_row[col], dk_reg[e]);
                }
            }
        }
        float* dk_row = dK + static_cast<size_t>(j) * d;
        float* dv_row = dV + static_cast<size_t>(j) * d;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int col = lane + e * 32;
            if (col < d) {
                dk_row[col] = dk_reg[e];
                dv_row[col] = dv_reg[e];
            }
        }
    }
#endif
}

// ============================================================================
// Pass 3: Compute dQ (zero atomics, zero reload of K)
// Grid: ceil(M / 32), Block: 128 (2 x 2 warp grid: 16 Q rows x 64 d-cols per warp)
// ============================================================================
__global__ void __launch_bounds__(kThreads, 1)
bwd_dq_kernel(const float* __restrict__ Q,
              const float* __restrict__ K,
              const float* __restrict__ V,
              const float* __restrict__ dO,
              const float* __restrict__ L,
              const float* __restrict__ D,
              float* __restrict__ dQ,
              int M,
              int N,
              int d,
              float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    extern __shared__ uint32_t smem[];
    uint32_t* sQ_hi = smem;
    uint32_t* sQ_lo = sQ_hi + 32 * kHalf2Stride;
    uint32_t* sdO_hi = sQ_lo + 32 * kHalf2Stride;
    uint32_t* sdO_lo = sdO_hi + 32 * kHalf2Stride;
    uint32_t* sX_hi = sdO_lo + 32 * kHalf2Stride;
    uint32_t* sX_lo = sX_hi + 32 * kHalf2Stride;
    uint32_t* sdS_hi = sX_lo + 32 * kHalf2Stride;
    uint32_t* sdS_lo = sdS_hi + 32 * kTile32Stride;
    float* sL = reinterpret_cast<float*>(sdS_lo + 32 * kTile32Stride);
    float* sD = sL + 32;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int warp_m = warp_id >> 1;  // 0 or 1 (16 rows of Q/dO)
    const int warp_n = warp_id & 1;   // 0 or 1 (64 cols of dQ, or 16 rows of K/V)
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tid_in_grp = lane & 3;

    const int q_start = blockIdx.x * 32;
    const int k_tiles = (d + 7) >> 3;

    load_tile32_to_smem(Q, sQ_hi, sQ_lo, q_start, M, d, tid);
    load_tile32_to_smem(dO, sdO_hi, sdO_lo, q_start, M, d, tid);
    if (tid < 32) {
        const int gi = q_start + tid;
        sL[tid] = (gi < M) ? L[gi] : 0.0f;
        sD[tid] = (gi < M) ? D[gi] : 0.0f;
    }
    __syncthreads();

    float dq[8][4] = {{0.0f}};
    const uint16_t* sX_hi_h = reinterpret_cast<const uint16_t*>(sX_hi);
    const uint16_t* sX_lo_h = reinterpret_cast<const uint16_t*>(sX_lo);
    const int r0 = warp_m * 16 + group;
    const int r1 = r0 + 8;
    const float l_r0 = sL[r0];
    const float l_r1 = sL[r1];
    const float d_r0 = sD[r0];
    const float d_r1 = sD[r1];

    for (int j_start = 0; j_start < N; j_start += 32) {
        // 1. Load V tile -> compute dP = dO V^T (16 x 16 per warp)
        load_tile32_to_smem(V, sX_hi, sX_lo, j_start, N, d, tid);
        __syncthreads();

        float dp[2][4] = {{0.0f}};
        for (int kt = 0; kt < k_tiles; ++kt) {
            const int c2 = kt * 4 + tid_in_grp;
            const uint32_t a0_hi = sdO_hi[r0 * kHalf2Stride + c2];
            const uint32_t a1_hi = sdO_hi[r1 * kHalf2Stride + c2];
            const uint32_t a0_lo = sdO_lo[r0 * kHalf2Stride + c2];
            const uint32_t a1_lo = sdO_lo[r1 * kHalf2Stride + c2];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int vr = warp_n * 16 + nt * 8 + group;
                const uint32_t b_hi = sX_hi[vr * kHalf2Stride + c2];
                const uint32_t b_lo = sX_lo[vr * kHalf2Stride + c2];
                mma_3x_m16n8k8_f32(dp[nt][0], dp[nt][1], dp[nt][2], dp[nt][3],
                                   a0_hi, a1_hi, a0_lo, a1_lo, b_hi, b_lo);
            }
        }
        __syncthreads();

        // 2. Load K tile -> compute S = Q K^T (16 x 16 per warp)
        load_tile32_to_smem(K, sX_hi, sX_lo, j_start, N, d, tid);
        __syncthreads();

        float s[2][4] = {{0.0f}};
        for (int kt = 0; kt < k_tiles; ++kt) {
            const int c2 = kt * 4 + tid_in_grp;
            const uint32_t a0_hi = sQ_hi[r0 * kHalf2Stride + c2];
            const uint32_t a1_hi = sQ_hi[r1 * kHalf2Stride + c2];
            const uint32_t a0_lo = sQ_lo[r0 * kHalf2Stride + c2];
            const uint32_t a1_lo = sQ_lo[r1 * kHalf2Stride + c2];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int kr = warp_n * 16 + nt * 8 + group;
                const uint32_t b_hi = sX_hi[kr * kHalf2Stride + c2];
                const uint32_t b_lo = sX_lo[kr * kHalf2Stride + c2];
                mma_3x_m16n8k8_f32(s[nt][0], s[nt][1], s[nt][2], s[nt][3],
                                   a0_hi, a1_hi, a0_lo, a1_lo, b_hi, b_lo);
            }
        }

        // 3. Compute dS = P * (dP - D) * scale into sdS_hi/lo
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int c0 = warp_n * 16 + nt * 8 + tid_in_grp * 2;
            const int c1 = c0 + 1;
            const bool v0 = (j_start + c0 < N);
            const bool v1 = (j_start + c1 < N);
            const float p00 = v0 ? __expf(s[nt][0] * scale - l_r0) : 0.0f;
            const float p01 = v1 ? __expf(s[nt][1] * scale - l_r0) : 0.0f;
            const float p10 = v0 ? __expf(s[nt][2] * scale - l_r1) : 0.0f;
            const float p11 = v1 ? __expf(s[nt][3] * scale - l_r1) : 0.0f;

            const float ds00 = p00 * (dp[nt][0] - d_r0) * scale;
            const float ds01 = p01 * (dp[nt][1] - d_r0) * scale;
            const float ds10 = p10 * (dp[nt][2] - d_r1) * scale;
            const float ds11 = p11 * (dp[nt][3] - d_r1) * scale;

            uint32_t hi0, lo0, hi1, lo1;
            split_f32_to_half2(ds00, ds01, hi0, lo0);
            split_f32_to_half2(ds10, ds11, hi1, lo1);
            const int c2 = c0 >> 1;
            sdS_hi[r0 * kTile32Stride + c2] = hi0;
            sdS_lo[r0 * kTile32Stride + c2] = lo0;
            sdS_hi[r1 * kTile32Stride + c2] = hi1;
            sdS_lo[r1 * kTile32Stride + c2] = lo1;
        }
        __syncthreads();

        // 4. dQ += dS @ K (16 x 64 per warp; sX already holds K!)
        const int n_tiles = (d > warp_n * 64) ? min(8, (d - warp_n * 64 + 7) >> 3) : 0;
        for (int kt = 0; kt < 4; ++kt) {
            const int c2 = kt * 4 + tid_in_grp;
            const uint32_t a0_hi = sdS_hi[r0 * kTile32Stride + c2];
            const uint32_t a1_hi = sdS_hi[r1 * kTile32Stride + c2];
            const uint32_t a0_lo = sdS_lo[r0 * kTile32Stride + c2];
            const uint32_t a1_lo = sdS_lo[r1 * kTile32Stride + c2];
            const int k_row = kt * 8 + tid_in_grp * 2;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                if (nt < n_tiles) {
                    const int n_col = warp_n * 64 + nt * 8 + group;
                    const uint32_t b_hi = pack_col_half2(sX_hi_h, k_row, n_col);
                    const uint32_t b_lo = pack_col_half2(sX_lo_h, k_row, n_col);
                    mma_3x_m16n8k8_f32(dq[nt][0], dq[nt][1], dq[nt][2], dq[nt][3],
                                       a0_hi, a1_hi, a0_lo, a1_lo, b_hi, b_lo);
                }
            }
        }
        __syncthreads();
    }

    // Store dQ
    const int gr0 = q_start + warp_m * 16 + group;
    const int gr1 = gr0 + 8;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int gc0 = warp_n * 64 + nt * 8 + tid_in_grp * 2;
        const int gc1 = gc0 + 1;
        if (gr0 < M) {
            if (gc0 < d) dQ[static_cast<size_t>(gr0) * d + gc0] = dq[nt][0];
            if (gc1 < d) dQ[static_cast<size_t>(gr0) * d + gc1] = dq[nt][1];
        }
        if (gr1 < M) {
            if (gc0 < d) dQ[static_cast<size_t>(gr1) * d + gc0] = dq[nt][2];
            if (gc1 < d) dQ[static_cast<size_t>(gr1) * d + gc1] = dq[nt][3];
        }
    }
#else
    // Complete SIMT fallback for __CUDA_ARCH__ < 750
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int q_base = blockIdx.x * 32 + warp_id * 8;

    for (int r = 0; r < 8; ++r) {
        const int i = q_base + r;
        if (i >= M) break;
        const float* q_row = Q + static_cast<size_t>(i) * d;
        const float* do_row = dO + static_cast<size_t>(i) * d;
        const float l_i = L[i];
        const float d_i = D[i];
        float q_reg[4], do_reg[4], dq_reg[4] = {0.0f};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int col = lane + e * 32;
            q_reg[e] = (col < d) ? q_row[col] : 0.0f;
            do_reg[e] = (col < d) ? do_row[col] : 0.0f;
        }
        for (int j = 0; j < N; ++j) {
            const float* k_row = K + static_cast<size_t>(j) * d;
            const float* v_row = V + static_cast<size_t>(j) * d;
            float qk = 0.0f, dov = 0.0f;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int col = lane + e * 32;
                if (col < d) {
                    qk = fmaf(q_reg[e], k_row[col], qk);
                    dov = fmaf(do_reg[e], v_row[col], dov);
                }
            }
            float score = __shfl_sync(0xffffffff, warp_reduce_sum(qk), 0) * scale;
            float dp = __shfl_sync(0xffffffff, warp_reduce_sum(dov), 0);
            float p = expf(score - l_i);
            float ds = p * (dp - d_i) * scale;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int col = lane + e * 32;
                if (col < d) {
                    dq_reg[e] = fmaf(ds, k_row[col], dq_reg[e]);
                }
            }
        }
        float* dq_row = dQ + static_cast<size_t>(i) * d;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int col = lane + e * 32;
            if (col < d) dq_row[col] = dq_reg[e];
        }
    }
#endif
}

}  // namespace

// Q, K, V, dO, dQ, dK, dV are device pointers
extern "C" void solve(const float* Q, const float* K, const float* V, const float* dO, float* dQ,
                      float* dK, float* dV, int M, int N, int d) {
    if (M <= 0 || N <= 0 || d <= 0) return;

    float* L = nullptr;
    float* D = nullptr;
    cudaMalloc(&L, static_cast<size_t>(M) * sizeof(float));
    cudaMalloc(&D, static_cast<size_t>(M) * sizeof(float));

    const float scale = rsqrtf(static_cast<float>(d));
    const size_t smem_bytes =
        (6 * 32 * kHalf2Stride + 2 * 32 * kTile32Stride) * sizeof(uint32_t) +
        64 * sizeof(float);

    cudaFuncSetAttribute(bwd_dkdv_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(smem_bytes));
    cudaFuncSetAttribute(bwd_dq_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(smem_bytes));

    const int ld_blocks = (M + 63) / 64;
    const int dkdv_blocks = (N + 31) / 32;
    const int dq_blocks = (M + 31) / 32;

    bwd_ld_kernel<<<ld_blocks, kThreads>>>(Q, K, V, dO, L, D, M, N, d, scale);
    bwd_dkdv_kernel<<<dkdv_blocks, kThreads, smem_bytes>>>(Q, K, V, dO, L, D, dK, dV, M, N, d,
                                                           scale);
    bwd_dq_kernel<<<dq_blocks, kThreads, smem_bytes>>>(Q, K, V, dO, L, D, dQ, M, N, d, scale);

    cudaFree(L);
    cudaFree(D);
}
