#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {

constexpr int kWarp = 32;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / kWarp;  // 8 warps
constexpr int kMaxC = 1024;
constexpr int kMaxColTiles = 32;          // >= ceil(1024 / 32)
constexpr int kMaxSplitN = 24;            // <= 20 used at runtime
constexpr unsigned kFullMask = 0xffffffffu;

// Compact static .bss (~0.39 MiB << 16 MiB limit!)
__device__ double g_part_sd[kMaxSplitN][kMaxC];
__device__ double g_part_sd2[kMaxSplitN][kMaxC];
__device__ unsigned int g_col_retired[kMaxColTiles];
__device__ __align__(16) float g_mean_hi[kMaxC];
__device__ __align__(16) float g_mean_lo[kMaxC];
__device__ __align__(16) float g_scale[kMaxC];

__host__ __device__ __forceinline__ bool is_aligned_16b(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

// Active on BOTH default compute_52 PTX and sm_75; non-volatile so ptxas pipelines stores!
__device__ __forceinline__ void store_cs_f4(float4* ptr, float4 v) {
#ifdef __CUDA_ARCH__
    asm("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
        :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
        : "memory");
#else
    *ptr = v;
#endif
}

// ============================================================================
// 1. Single-Launch Fast Path for Small Tensors (`N * C <= 8192`)
// 1 block per channel `c` (`128` threads), shifted residuals + double reduction!
// ============================================================================
__global__ __launch_bounds__(128) void bn_small_single_launch_kernel(
    const float* __restrict__ input,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ output,
    int n,
    int c,
    double inv_n,
    float eps) {
    __shared__ double s_sd[4];
    __shared__ double s_sd2[4];
    __shared__ float s_mean_hi;
    __shared__ float s_mean_lo;
    __shared__ float s_scale_f;

    const int ch = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const float anchor = __ldg(&input[ch]);
    float sum_d = 0.0f;
    float sum_d2 = 0.0f;

    for (int r = tid; r < n; r += 128) {
        const float d = __ldg(&input[static_cast<size_t>(r) * c + ch]) - anchor;
        sum_d += d;
        sum_d2 = fmaf(d, d, sum_d2);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_d += __shfl_down_sync(kFullMask, sum_d, offset);
        sum_d2 += __shfl_down_sync(kFullMask, sum_d2, offset);
    }

    if (lane == 0) {
        s_sd[warp] = static_cast<double>(sum_d);
        s_sd2[warp] = static_cast<double>(sum_d2);
    }
    __syncthreads();

    if (tid == 0) {
        const double tot_sd = s_sd[0] + s_sd[1] + s_sd[2] + s_sd[3];
        const double tot_sd2 = s_sd2[0] + s_sd2[1] + s_sd2[2] + s_sd2[3];
        const double mean_d = tot_sd * inv_n;
        const double tmu = static_cast<double>(anchor) + mean_d;
        const double var = fmax(tot_sd2 * inv_n - mean_d * mean_d, 0.0);
        const double inv_std = rsqrt(var + static_cast<double>(eps));
        const float m_hi = static_cast<float>(tmu);
        s_mean_hi = m_hi;
        s_mean_lo = static_cast<float>(tmu - static_cast<double>(m_hi));
        s_scale_f = static_cast<float>(static_cast<double>(__ldg(&gamma[ch])) * inv_std);
    }
    __syncthreads();

    const float mean_hi = s_mean_hi;
    const float mean_lo = s_mean_lo;
    const float scale_f = s_scale_f;
    const float beta_f = __ldg(&beta[ch]);
    for (int r = tid; r < n; r += 128) {
        const size_t idx = static_cast<size_t>(r) * c + ch;
        output[idx] = fmaf((__ldg(&input[idx]) - mean_hi) - mean_lo, scale_f, beta_f);
    }
}

// ============================================================================
// 2a. Shared-Row-0-Anchor Split-N Coalesced `float4` Stats + Fused Finalize
// - Every warp and split block subtracts the IDENTICAL channel anchor `in4[col4]`,
//   turning cross-warp and cross-split aggregation into pure addition (ZERO
//   chan_merge divisions on Tesla T4's 1/32-rate FP64 pipe, 0 register spills!).
// ============================================================================
__global__ __launch_bounds__(kThreads) void bn_stats_vec4_splitn_kernel(
    const float* __restrict__ input,
    const float* __restrict__ gamma,
    int n,
    int c,
    double inv_n,
    float eps) {
    __shared__ float s_sd[kWarps][128];
    __shared__ float s_sd2[kWarps][128];
    __shared__ bool s_is_last;

    const int tid = threadIdx.x;
    const int tx = tid & 31;   // 0..31 float4s = 128 channels
    const int ty = tid >> 5;   // 0..7 warps
    const int bx = static_cast<int>(blockIdx.x);
    const int by = static_cast<int>(blockIdx.y);
    const int split_n = static_cast<int>(gridDim.y);

    const int c4 = c >> 2;
    const int col4 = bx * 32 + tx;
    const bool col_valid = (col4 < c4);

    const int rows_per_split = (n + split_n - 1) / split_n;
    const int r_begin = by * rows_per_split;
    const int r_end = (r_begin + rows_per_split < n) ? (r_begin + rows_per_split) : n;

    const float4* __restrict__ in4 = reinterpret_cast<const float4*>(input);
    const float4 anchor = col_valid ? __ldg(&in4[col4]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sum_d = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sum_d2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    if (col_valid) {
        int r = r_begin + ty;
        for (; r + 3 * kWarps < r_end; r += 4 * kWarps) {
            const float4 v0 = __ldg(&in4[static_cast<size_t>(r) * c4 + col4]);
            const float4 v1 = __ldg(&in4[static_cast<size_t>(r + kWarps) * c4 + col4]);
            const float4 v2 = __ldg(&in4[static_cast<size_t>(r + 2 * kWarps) * c4 + col4]);
            const float4 v3 = __ldg(&in4[static_cast<size_t>(r + 3 * kWarps) * c4 + col4]);

            const float d0x = v0.x - anchor.x, d0y = v0.y - anchor.y, d0z = v0.z - anchor.z, d0w = v0.w - anchor.w;
            const float d1x = v1.x - anchor.x, d1y = v1.y - anchor.y, d1z = v1.z - anchor.z, d1w = v1.w - anchor.w;
            const float d2x = v2.x - anchor.x, d2y = v2.y - anchor.y, d2z = v2.z - anchor.z, d2w = v2.w - anchor.w;
            const float d3x = v3.x - anchor.x, d3y = v3.y - anchor.y, d3z = v3.z - anchor.z, d3w = v3.w - anchor.w;

            sum_d.x += (d0x + d1x) + (d2x + d3x);
            sum_d.y += (d0y + d1y) + (d2y + d3y);
            sum_d.z += (d0z + d1z) + (d2z + d3z);
            sum_d.w += (d0w + d1w) + (d2w + d3w);

            sum_d2.x = fmaf(d3x, d3x, fmaf(d2x, d2x, fmaf(d1x, d1x, fmaf(d0x, d0x, sum_d2.x))));
            sum_d2.y = fmaf(d3y, d3y, fmaf(d2y, d2y, fmaf(d1y, d1y, fmaf(d0y, d0y, sum_d2.y))));
            sum_d2.z = fmaf(d3z, d3z, fmaf(d2z, d2z, fmaf(d1z, d1z, fmaf(d0z, d0z, sum_d2.z))));
            sum_d2.w = fmaf(d3w, d3w, fmaf(d2w, d2w, fmaf(d1w, d1w, fmaf(d0w, d0w, sum_d2.w))));
        }
        for (; r < r_end; r += kWarps) {
            const float4 v = __ldg(&in4[static_cast<size_t>(r) * c4 + col4]);
            const float dx = v.x - anchor.x, dy = v.y - anchor.y, dz = v.z - anchor.z, dw = v.w - anchor.w;
            sum_d.x += dx; sum_d.y += dy; sum_d.z += dz; sum_d.w += dw;
            sum_d2.x = fmaf(dx, dx, sum_d2.x);
            sum_d2.y = fmaf(dy, dy, sum_d2.y);
            sum_d2.z = fmaf(dz, dz, sum_d2.z);
            sum_d2.w = fmaf(dw, dw, sum_d2.w);
        }
    }

    *reinterpret_cast<float4*>(&s_sd[ty][tx * 4]) = sum_d;
    *reinterpret_cast<float4*>(&s_sd2[ty][tx * 4]) = sum_d2;
    __syncthreads();

    const int ch = bx * 128 + tid;
    if (tid < 128 && ch < c) {
        double b_sd = 0.0;
        double b_sd2 = 0.0;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            b_sd += static_cast<double>(s_sd[w][tid]);
            b_sd2 += static_cast<double>(s_sd2[w][tid]);
        }
        if (split_n == 1) {
            const double anc_d = static_cast<double>(__ldg(&input[ch]));
            const double mean_d = b_sd * inv_n;
            const double tot_mu = anc_d + mean_d;
            const double var = fmax(b_sd2 * inv_n - mean_d * mean_d, 0.0);
            const double inv_std = rsqrt(var + static_cast<double>(eps));
            const float m_hi = static_cast<float>(tot_mu);
            g_mean_hi[ch] = m_hi;
            g_mean_lo[ch] = static_cast<float>(tot_mu - static_cast<double>(m_hi));
            g_scale[ch] = static_cast<float>(static_cast<double>(__ldg(&gamma[ch])) * inv_std);
        } else {
            g_part_sd[by][ch] = b_sd;
            g_part_sd2[by][ch] = b_sd2;
        }
    }
    if (split_n == 1) {
        return;
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence();
        const unsigned prev = atomicAdd(&g_col_retired[bx], 1u);
        s_is_last = (prev + 1u == gridDim.y);
    }
    __syncthreads();
    if (!s_is_last) {
        return;
    }

    const int ch_local = tid & 127;
    const int half = tid >> 7;
    const int gch = bx * 128 + ch_local;
    double p_sd = 0.0, p_sd2 = 0.0;
    if (gch < c) {
        for (int s = half; s < split_n; s += 2) {
            p_sd += g_part_sd[s][gch];
            p_sd2 += g_part_sd2[s][gch];
        }
    }
    double* s_dbl_sd = reinterpret_cast<double*>(&s_sd[0][0]);
    double* s_dbl_sd2 = reinterpret_cast<double*>(&s_sd2[0][0]);
    if (half == 1) {
        s_dbl_sd[ch_local] = p_sd;
        s_dbl_sd2[ch_local] = p_sd2;
    }
    __syncthreads();

    if (half == 0 && gch < c) {
        const double tot_sd = p_sd + s_dbl_sd[ch_local];
        const double tot_sd2 = p_sd2 + s_dbl_sd2[ch_local];
        const double anc_d = static_cast<double>(__ldg(&input[gch]));
        const double mean_d = tot_sd * inv_n;
        const double tot_mu = anc_d + mean_d;
        const double var = fmax(tot_sd2 * inv_n - mean_d * mean_d, 0.0);
        const double inv_std = rsqrt(var + static_cast<double>(eps));
        const float m_hi = static_cast<float>(tot_mu);
        g_mean_hi[gch] = m_hi;
        g_mean_lo[gch] = static_cast<float>(tot_mu - static_cast<double>(m_hi));
        g_scale[gch] = static_cast<float>(static_cast<double>(__ldg(&gamma[gch])) * inv_std);
    }
    if (tid == 0) {
        g_col_retired[bx] = 0u;
    }
}

// ============================================================================
// 2b. LIFO L2-Reusing Register-Cached Apply Kernel for Official C == 512
// Traversing rows in reverse (`n - 1` down to `0`) hits the ~3.8 MB tail of
// `input` left resident in L2 cache by Pass 1 before touching DRAM!
// ============================================================================
__global__ __launch_bounds__(kThreads) void bn_apply_c512_vec4_kernel(
    const float* __restrict__ input,
    const float* __restrict__ beta,
    float* __restrict__ output,
    int n) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int global_warp = static_cast<int>(blockIdx.x) * kWarps + warp;
    const int total_warps = static_cast<int>(gridDim.x) * kWarps;

    const float4* __restrict__ mean_hi4 = reinterpret_cast<const float4*>(g_mean_hi);
    const float4* __restrict__ mean_lo4 = reinterpret_cast<const float4*>(g_mean_lo);
    const float4* __restrict__ scale4 = reinterpret_cast<const float4*>(g_scale);
    const float4* __restrict__ beta4 = reinterpret_cast<const float4*>(beta);
    const float4* __restrict__ in4 = reinterpret_cast<const float4*>(input);
    float4* __restrict__ out4 = reinterpret_cast<float4*>(output);

    float4 mh_reg[4], ml_reg[4], s_reg[4], b_reg[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int c4 = k * 32 + lane;
        mh_reg[k] = __ldg(&mean_hi4[c4]);
        ml_reg[k] = __ldg(&mean_lo4[c4]);
        s_reg[k] = __ldg(&scale4[c4]);
        b_reg[k] = __ldg(&beta4[c4]);
    }

    for (int r = n - 1 - global_warp; r >= 0; r -= total_warps) {
        const size_t row_base = (static_cast<size_t>(r) << 7) + lane;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float4 xv = __ldg(&in4[row_base + k * 32]);
            float4 yv;
            yv.x = fmaf((xv.x - mh_reg[k].x) - ml_reg[k].x, s_reg[k].x, b_reg[k].x);
            yv.y = fmaf((xv.y - mh_reg[k].y) - ml_reg[k].y, s_reg[k].y, b_reg[k].y);
            yv.z = fmaf((xv.z - mh_reg[k].z) - ml_reg[k].z, s_reg[k].z, b_reg[k].z);
            yv.w = fmaf((xv.w - mh_reg[k].w) - ml_reg[k].w, s_reg[k].w, b_reg[k].w);
            store_cs_f4(&out4[row_base + k * 32], yv);
        }
    }
}

// ============================================================================
// 2c. General `float4` Apply Kernel for Arbitrary `C % 4 == 0` (`4 <= C <= 1024`)
// ============================================================================
__global__ __launch_bounds__(kThreads) void bn_apply_general_vec4_kernel(
    const float* __restrict__ input,
    const float* __restrict__ beta,
    float* __restrict__ output,
    int n,
    int c4) {
    __shared__ float4 s_mean_hi4[256];
    __shared__ float4 s_mean_lo4[256];
    __shared__ float4 s_scale4[256];
    __shared__ float4 s_beta4[256];

    const int tid = threadIdx.x;
    if (tid < c4) {
        s_mean_hi4[tid] = reinterpret_cast<const float4*>(g_mean_hi)[tid];
        s_mean_lo4[tid] = reinterpret_cast<const float4*>(g_mean_lo)[tid];
        s_scale4[tid] = reinterpret_cast<const float4*>(g_scale)[tid];
        s_beta4[tid] = __ldg(&reinterpret_cast<const float4*>(beta)[tid]);
    }
    __syncthreads();

    const float4* __restrict__ in4 = reinterpret_cast<const float4*>(input);
    float4* __restrict__ out4 = reinterpret_cast<float4*>(output);

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int global_warp = static_cast<int>(blockIdx.x) * kWarps + warp;
    const int total_warps = static_cast<int>(gridDim.x) * kWarps;

    for (int r = n - 1 - global_warp; r >= 0; r -= total_warps) {
        const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(c4);
        for (int col4 = lane; col4 < c4; col4 += 32) {
            const float4 xv = __ldg(&in4[row_off + col4]);
            const float4 mhv = s_mean_hi4[col4];
            const float4 mlv = s_mean_lo4[col4];
            const float4 sv = s_scale4[col4];
            const float4 bv = s_beta4[col4];
            float4 yv;
            yv.x = fmaf((xv.x - mhv.x) - mlv.x, sv.x, bv.x);
            yv.y = fmaf((xv.y - mhv.y) - mlv.y, sv.y, bv.y);
            yv.z = fmaf((xv.z - mhv.z) - mlv.z, sv.z, bv.z);
            yv.w = fmaf((xv.w - mhv.w) - mlv.w, sv.w, bv.w);
            store_cs_f4(&out4[row_off + col4], yv);
        }
    }
}

// ============================================================================
// 3. General Coalesced 2D Scalar Split-N Path for Odd `C` or Misaligned Pointers
// ============================================================================
__global__ __launch_bounds__(kThreads) void bn_stats_scalar_splitn_kernel(
    const float* __restrict__ input,
    const float* __restrict__ gamma,
    int n,
    int c,
    double inv_n,
    float eps) {
    __shared__ float s_sd[kWarps][32];
    __shared__ float s_sd2[kWarps][32];
    __shared__ bool s_is_last;

    const int tid = threadIdx.x;
    const int tx = tid & 31;
    const int ty = tid >> 5;
    const int bx = static_cast<int>(blockIdx.x);
    const int by = static_cast<int>(blockIdx.y);
    const int split_n = static_cast<int>(gridDim.y);
    const int ch = bx * 32 + tx;

    const int rows_per_split = (n + split_n - 1) / split_n;
    const int r_begin = by * rows_per_split;
    const int r_end = (r_begin + rows_per_split < n) ? (r_begin + rows_per_split) : n;

    const float anchor = (ch < c) ? __ldg(&input[ch]) : 0.0f;
    float sum_d = 0.0f;
    float sum_d2 = 0.0f;

    if (ch < c) {
        for (int r = r_begin + ty; r < r_end; r += kWarps) {
            const float d = __ldg(&input[static_cast<size_t>(r) * c + ch]) - anchor;
            sum_d += d;
            sum_d2 = fmaf(d, d, sum_d2);
        }
    }
    s_sd[ty][tx] = sum_d;
    s_sd2[ty][tx] = sum_d2;
    __syncthreads();

    if (tid < 32 && ch < c) {
        double b_sd = 0.0;
        double b_sd2 = 0.0;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            b_sd += static_cast<double>(s_sd[w][tid]);
            b_sd2 += static_cast<double>(s_sd2[w][tid]);
        }
        if (split_n == 1) {
            const double anc_d = static_cast<double>(__ldg(&input[ch]));
            const double mean_d = b_sd * inv_n;
            const double bmu = anc_d + mean_d;
            const double var = fmax(b_sd2 * inv_n - mean_d * mean_d, 0.0);
            const double inv_std = rsqrt(var + static_cast<double>(eps));
            const float m_hi = static_cast<float>(bmu);
            g_mean_hi[ch] = m_hi;
            g_mean_lo[ch] = static_cast<float>(bmu - static_cast<double>(m_hi));
            g_scale[ch] = static_cast<float>(static_cast<double>(__ldg(&gamma[ch])) * inv_std);
        } else {
            g_part_sd[by][ch] = b_sd;
            g_part_sd2[by][ch] = b_sd2;
        }
    }
    if (split_n == 1) {
        return;
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence();
        const unsigned prev = atomicAdd(&g_col_retired[bx], 1u);
        s_is_last = (prev + 1u == gridDim.y);
    }
    __syncthreads();
    if (!s_is_last) {
        return;
    }

    if (tid < 32 && ch < c) {
        double tot_sd = 0.0;
        double tot_sd2 = 0.0;
        for (int s = 0; s < split_n; ++s) {
            tot_sd += g_part_sd[s][ch];
            tot_sd2 += g_part_sd2[s][ch];
        }
        const double anc_d = static_cast<double>(__ldg(&input[ch]));
        const double mean_d = tot_sd * inv_n;
        const double tot_mu = anc_d + mean_d;
        const double var = fmax(tot_sd2 * inv_n - mean_d * mean_d, 0.0);
        const double inv_std = rsqrt(var + static_cast<double>(eps));
        const float m_hi = static_cast<float>(tot_mu);
        g_mean_hi[ch] = m_hi;
        g_mean_lo[ch] = static_cast<float>(tot_mu - static_cast<double>(m_hi));
        g_scale[ch] = static_cast<float>(static_cast<double>(__ldg(&gamma[ch])) * inv_std);
    }
    if (tid == 0) {
        g_col_retired[bx] = 0u;
    }
}

__global__ __launch_bounds__(kThreads) void bn_apply_scalar_2d_kernel(
    const float* __restrict__ input,
    const float* __restrict__ beta,
    float* __restrict__ output,
    int n,
    int c) {
    __shared__ float s_mean_hi[kMaxC];
    __shared__ float s_mean_lo[kMaxC];
    __shared__ float s_scale[kMaxC];
    __shared__ float s_beta[kMaxC];

    const int tid = threadIdx.x;
    for (int j = tid; j < c; j += kThreads) {
        s_mean_hi[j] = g_mean_hi[j];
        s_mean_lo[j] = g_mean_lo[j];
        s_scale[j] = g_scale[j];
        s_beta[j] = __ldg(&beta[j]);
    }
    __syncthreads();

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int global_warp = static_cast<int>(blockIdx.x) * kWarps + warp;
    const int total_warps = static_cast<int>(gridDim.x) * kWarps;

    for (int r = n - 1 - global_warp; r >= 0; r -= total_warps) {
        const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(c);
        for (int j = lane; j < c; j += 32) {
            output[row_off + j] =
                fmaf((__ldg(&input[row_off + j]) - s_mean_hi[j]) - s_mean_lo[j], s_scale[j],
                     s_beta[j]);
        }
    }
}

}  // namespace

// input, gamma, beta, output are device pointers
extern "C" void solve(const float* input, const float* gamma, const float* beta, float* output,
                      int N, int C, float eps) {
    if (N <= 0 || C <= 0) {
        return;
    }

    const double inv_n = 1.0 / static_cast<double>(N);
    const size_t total = static_cast<size_t>(N) * static_cast<size_t>(C);
    if (total <= 8192u) {
        bn_small_single_launch_kernel<<<static_cast<unsigned>(C), 128>>>(
            input, gamma, beta, output, N, C, inv_n, eps);
        return;
    }

    if ((C & 3) == 0 && is_aligned_16b(input) && is_aligned_16b(beta) && is_aligned_16b(output)) {
        const int c4 = C >> 2;
        const int col_tiles = (c4 + 31) / 32;
        int split_n = (N + 127) / 128;
        const int max_s = (80 / col_tiles > 1) ? (80 / col_tiles) : 1;
        if (split_n > max_s) split_n = max_s;
        if (split_n > 20) split_n = 20;
        if (split_n < 1) split_n = 1;

        bn_stats_vec4_splitn_kernel<<<dim3(static_cast<unsigned>(col_tiles),
                                           static_cast<unsigned>(split_n)),
                                      kThreads>>>(input, gamma, N, C, inv_n, eps);

        int apply_blocks = (N + kWarps - 1) / kWarps;
        if (apply_blocks > 160) apply_blocks = 160;

        if (C == 512) {
            bn_apply_c512_vec4_kernel<<<static_cast<unsigned>(apply_blocks), kThreads>>>(
                input, beta, output, N);
        } else {
            bn_apply_general_vec4_kernel<<<static_cast<unsigned>(apply_blocks), kThreads>>>(
                input, beta, output, N, c4);
        }
        return;
    }

    const int col_tiles = (C + 31) / 32;
    int split_n = (N + 127) / 128;
    const int max_s = (80 / col_tiles > 1) ? (80 / col_tiles) : 1;
    if (split_n > max_s) split_n = max_s;
    if (split_n > 20) split_n = 20;
    if (split_n < 1) split_n = 1;

    bn_stats_scalar_splitn_kernel<<<dim3(static_cast<unsigned>(col_tiles),
                                         static_cast<unsigned>(split_n)),
                                    kThreads>>>(input, gamma, N, C, inv_n, eps);

    int apply_blocks = (N + kWarps - 1) / kWarps;
    if (apply_blocks > 160) apply_blocks = 160;
    bn_apply_scalar_2d_kernel<<<static_cast<unsigned>(apply_blocks), kThreads>>>(
        input, beta, output, N, C);
}
