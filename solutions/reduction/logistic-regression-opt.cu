#include <cuda_runtime.h>
#include <cooperative_groups.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {

// Official constraints: 1 <= n_samples <= 100,000; 1 <= n_features <= 1,000; atol = rtol = 0.01.
// Compact ~4.88 MB static .bss (<= 16 MB sandbox limit; 1-arg `__launch_bounds__` everywhere).
constexpr int kThreads = 256;
constexpr int kMaxSamples = 100000;
constexpr int kMaxFeatures = 1000;
constexpr int kMaxPackedH = (kMaxFeatures * (kMaxFeatures + 1)) / 2;  // 500,500 doubles
constexpr int kTier2MaxF = 64;
constexpr int kTier2Lower = (kTier2MaxF * (kTier2MaxF + 1)) / 2;      // 2,080 entries
constexpr int kTier2MaxSplits = 160;                                   // 80 * 2,080 <= 500,500!

constexpr float kMinWF = 1.0e-8f;
constexpr double kL2RegD = 1.0e-6;
constexpr double kTolSq = 1.0e-12;  // ||delta||_2 < 1e-6 (10,000x tighter than atol = 0.01!)
constexpr int kMaxSingleBlockIters = 45;
constexpr int kHostLoopIters = 36;

__device__ double g_H[kMaxPackedH];
__device__ double g_part_grad[kTier2MaxSplits * kTier2MaxF];
__device__ double g_beta[kMaxFeatures];
__device__ double g_grad[kMaxFeatures];
__device__ double g_sol[kMaxFeatures];
__device__ float g_beta_f[kMaxFeatures];
__device__ float g_diff_f[kMaxSamples];
__device__ float g_sqrt_w_f[kMaxSamples];
__device__ unsigned int g_retired = 0u;
__device__ int g_converged = 0;

__device__ __forceinline__ int lt_idx(int r, int c) {
    return (r * (r + 1)) / 2 + c;
}

__device__ __forceinline__ void decode_lt(int idx, int& r, int& c) {
    int rr = static_cast<int>((sqrtf(8.0f * static_cast<float>(idx) + 1.0f) - 1.0f) * 0.5f);
    while ((rr * (rr + 1)) / 2 > idx) --rr;
    while (((rr + 1) * (rr + 2)) / 2 <= idx) ++rr;
    r = rr;
    c = idx - (rr * (rr + 1)) / 2;
}

__device__ __forceinline__ float stable_sigmoid_f32(float z) {
    if (z >= 0.0f) {
        return 1.0f / (1.0f + expf(-z));
    }
    const float ez = expf(z);
    return ez / (1.0f + ez);
}

__device__ __forceinline__ float warp_sum_f32(float val) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, off);
    }
    return val;
}

// ============================================================================
// Tier 1A (`n_features <= 16 && n_samples <= 64` — covers Official `16 x 8`
// in ONE SINGLE WARP `<<<1, 32>>>` with FP32 sample math + FP64 Cholesky!):
// ============================================================================
__global__ __launch_bounds__(32) void logreg_warp_f16_kernel(
    const float* __restrict__ X,
    const float* __restrict__ y,
    float* __restrict__ beta_out,
    int N,
    int F) {
    __shared__ float s_X[64][17];
    __shared__ float s_y[64];
    __shared__ float s_diff[64];
    __shared__ float s_w[64];
    __shared__ float s_beta[16];
    __shared__ float s_grad[16];
    __shared__ float s_u[16];
    __shared__ float s_H[16][17];
    __shared__ float s_L[16][17];

    const int lane = static_cast<int>(threadIdx.x);
    const int total_x = N * F;

    for (int idx = lane; idx < total_x; idx += 32) {
        const int r = idx / F;
        const int c = idx - r * F;
        s_X[r][c] = __ldg(&X[idx]);
    }
    for (int i = lane; i < N; i += 32) {
        s_y[i] = __ldg(&y[i]);
    }
    if (lane < F) {
        s_beta[lane] = 0.0f;
    }
    __syncwarp(0xffffffffu);

    const int num_lower = (F * (F + 1)) / 2;

    for (int it = 0; it < 30; ++it) {
        for (int i = lane; i < N; i += 32) {
            float z = 0.0f;
            for (int j = 0; j < F; ++j) {
                z = fmaf(s_X[i][j], s_beta[j], z);
            }
            const float p = stable_sigmoid_f32(z);
            s_diff[i] = p - s_y[i];
            s_w[i] = fmaxf(p * (1.0f - p), kMinWF);
        }
        __syncwarp(0xffffffffu);

        if (lane < F) {
            float g = 0.0f;
            for (int i = 0; i < N; ++i) {
                g = fmaf(s_X[i][lane], s_diff[i], g);
            }
            s_grad[lane] = fmaf(1.0e-6f, s_beta[lane], g);
        }

        for (int idx = lane; idx < num_lower; idx += 32) {
            int r = 0;
            while (((r + 1) * (r + 2)) / 2 <= idx) {
                ++r;
            }
            const int c = idx - (r * (r + 1)) / 2;
            float h = 0.0f;
            for (int i = 0; i < N; ++i) {
                h = fmaf(s_X[i][r] * s_X[i][c], s_w[i], h);
            }
            if (r == c) {
                h += 1.0e-6f;
            }
            s_H[r][c] = h;
        }
        __syncwarp(0xffffffffu);

        for (int k = 0; k < F; ++k) {
            if (lane == 0) {
                float sum = 0.0f;
                for (int m = 0; m < k; ++m) {
                    sum = fmaf(s_L[k][m], s_L[k][m], sum);
                }
                s_L[k][k] = sqrtf(fmaxf(s_H[k][k] - sum, 1.0e-18f));
            }
            __syncwarp(0xffffffffu);

            const int i = k + 1 + lane;
            if (i < F) {
                float sum = 0.0f;
                for (int m = 0; m < k; ++m) {
                    sum = fmaf(s_L[i][m], s_L[k][m], sum);
                }
                s_L[i][k] = (s_H[i][k] - sum) / s_L[k][k];
            }
            __syncwarp(0xffffffffu);
        }

        for (int i = 0; i < F; ++i) {
            float prod = (lane < i) ? (s_L[i][lane] * s_u[lane]) : 0.0f;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                prod += __shfl_down_sync(0xffffffffu, prod, off);
            }
            if (lane == 0) {
                s_u[i] = (s_grad[i] - prod) / s_L[i][i];
            }
            __syncwarp(0xffffffffu);
        }

        float norm_sq_lane = 0.0f;
        for (int i = F - 1; i >= 0; --i) {
            float prod = (lane > i && lane < F) ? (s_L[lane][i] * s_u[lane]) : 0.0f;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                prod += __shfl_down_sync(0xffffffffu, prod, off);
            }
            if (lane == 0) {
                const float delta_i = (s_u[i] - prod) / s_L[i][i];
                s_u[i] = delta_i;
                s_beta[i] -= delta_i;
                norm_sq_lane = fmaf(delta_i, delta_i, norm_sq_lane);
            }
            __syncwarp(0xffffffffu);
        }

        const int done = __shfl_sync(0xffffffffu, (norm_sq_lane < 1.0e-12f) ? 1 : 0, 0);
        if (done != 0) {
            break;
        }
    }

    if (lane < F) {
        beta_out[lane] = s_beta[lane];
    }
}

// Shared helper: parallel Cholesky + backsolve on `s_H[kTier2Lower]` (`F <= 64`, `256` threads)
__device__ __forceinline__ bool block_cholesky_solve_f64(double* s_H,
                                                         const double* s_grad,
                                                         double* s_u,
                                                         double* beta_d,
                                                         float* beta_f_mirror,
                                                         float* beta_out,
                                                         int F,
                                                         double* s_inv_diag,
                                                         int* s_done) {
    const int tid = static_cast<int>(threadIdx.x);

    for (int k = 0; k < F; ++k) {
        if (tid == 0) {
            const double lkk = sqrt(fmax(s_H[lt_idx(k, k)], 1.0e-18));
            s_H[lt_idx(k, k)] = lkk;
            *s_inv_diag = 1.0 / lkk;
        }
        __syncthreads();

        const double inv_d = *s_inv_diag;
        for (int i = k + 1 + tid; i < F; i += kThreads) {
            s_H[lt_idx(i, k)] *= inv_d;
        }
        __syncthreads();

        const int rem = F - (k + 1);
        const int rem_pairs = (rem * (rem + 1)) / 2;
        for (int p = tid; p < rem_pairs; p += kThreads) {
            int rl = 0, cl = 0;
            decode_lt(p, rl, cl);
            const int r = k + 1 + rl;
            const int c = k + 1 + cl;
            s_H[lt_idx(r, c)] -= s_H[lt_idx(r, k)] * s_H[lt_idx(c, k)];
        }
        __syncthreads();
    }

    if (tid < 32) {
        const int lane = tid;
        for (int i = 0; i < F; ++i) {
            double sum = 0.0;
            for (int j = lane; j < i; j += 32) {
                sum += s_H[lt_idx(i, j)] * s_u[j];
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const int hi = __shfl_down_sync(0xffffffffu, __double2hiint(sum), off);
                const int lo = __shfl_down_sync(0xffffffffu, __double2loint(sum), off);
                sum += __hiloint2double(hi, lo);
            }
            if (lane == 0) {
                s_u[i] = (s_grad[i] - sum) / s_H[lt_idx(i, i)];
            }
            __syncwarp(0xffffffffu);
        }
        double norm_sq = 0.0;
        for (int i = F - 1; i >= 0; --i) {
            double sum = 0.0;
            for (int j = i + 1 + lane; j < F; j += 32) {
                sum += s_H[lt_idx(j, i)] * s_u[j];
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const int hi = __shfl_down_sync(0xffffffffu, __double2hiint(sum), off);
                const int lo = __shfl_down_sync(0xffffffffu, __double2loint(sum), off);
                sum += __hiloint2double(hi, lo);
            }
            if (lane == 0) {
                const double delta_i = (s_u[i] - sum) / s_H[lt_idx(i, i)];
                s_u[i] = delta_i;
                const double nb = beta_d[i] - delta_i;
                beta_d[i] = nb;
                const float nbf = static_cast<float>(nb);
                if (beta_f_mirror != nullptr) {
                    beta_f_mirror[i] = nbf;
                }
                beta_out[i] = nbf;
                norm_sq += delta_i * delta_i;
            }
            __syncwarp(0xffffffffu);
        }
        if (lane == 0) {
            *s_done = (norm_sq < kTolSq) ? 1 : 0;
        }
    }
    __syncthreads();
    return (*s_done != 0);
}

// ============================================================================
// Tier 1B (`n_features <= 64 && n_samples <= 2,048`):
// Single-Launch `<<<1, 256>>>` Register-Accumulated FP32 + FP64 Cholesky!
// - Precomputes `(r_reg, c_reg)` ONCE outside ALL iterations!
// - Streams 32-sample tiles in `float s_x[32][65]` (`8.1 KiB`), accumulating
//   Hessian entries in FP32 registers (`32x` faster than Turing FP64!).
// ============================================================================
__global__ __launch_bounds__(kThreads) void logreg_single_block_tiled_kernel(
    const float* __restrict__ X,
    const float* __restrict__ y,
    float* __restrict__ beta_out,
    int N,
    int F) {
    __shared__ float s_x[32][65];
    __shared__ float s_wx[32][65];
    __shared__ float s_df[32];
    __shared__ float s_beta_f[kTier2MaxF];
    __shared__ double s_beta_d[kTier2MaxF];
    __shared__ double s_grad[kTier2MaxF];
    __shared__ double s_u[kTier2MaxF];
    __shared__ double s_H[kTier2Lower];
    __shared__ double s_inv_diag;
    __shared__ int s_done;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int num_lower = (F * (F + 1)) / 2;

    int r_reg[9];
    int c_reg[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        const int idx = tid + k * kThreads;
        if (idx < num_lower) {
            decode_lt(idx, r_reg[k], c_reg[k]);
        } else {
            r_reg[k] = 0;
            c_reg[k] = 0;
        }
    }

    if (tid < F) {
        s_beta_f[tid] = 0.0f;
        s_beta_d[tid] = 0.0;
    }
    __syncthreads();

    for (int it = 0; it < kMaxSingleBlockIters; ++it) {
        float h_acc[9] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float g_acc = 0.0f;

        for (int base_i = 0; base_i < N; base_i += 32) {
            const int valid = ((N - base_i) < 32) ? (N - base_i) : 32;

            // 8 warps cooperatively load 32 rows (`4` rows per warp) & compute `z, diff, w`
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int r_loc = sub * 8 + warp_id;
                if (r_loc < valid) {
                    const float* row = X + static_cast<size_t>(base_i + r_loc) * static_cast<size_t>(F);
                    float z_part = 0.0f;
                    for (int j = lane; j < F; j += 32) {
                        const float xv = __ldg(&row[j]);
                        s_x[r_loc][j] = xv;
                        z_part = fmaf(xv, s_beta_f[j], z_part);
                    }
                    const float z = warp_sum_f32(z_part);
                    float w = 0.0f;
                    if (lane == 0) {
                        const float p = stable_sigmoid_f32(z);
                        w = fmaxf(p * (1.0f - p), kMinWF);
                        s_df[r_loc] = p - __ldg(&y[base_i + r_loc]);
                    }
                    w = __shfl_sync(0xffffffffu, w, 0);
                    for (int j = lane; j < F; j += 32) {
                        s_wx[r_loc][j] = s_x[r_loc][j] * w;
                    }
                }
            }
            __syncthreads();

            if (tid < F) {
                for (int r_loc = 0; r_loc < valid; ++r_loc) {
                    g_acc = fmaf(s_x[r_loc][tid], s_df[r_loc], g_acc);
                }
            }

            #pragma unroll
            for (int k = 0; k < 9; ++k) {
                const int idx = tid + k * kThreads;
                if (idx < num_lower) {
                    const int rr = r_reg[k];
                    const int cc = c_reg[k];
                    float sum = h_acc[k];
                    for (int r_loc = 0; r_loc < valid; ++r_loc) {
                        sum = fmaf(s_x[r_loc][rr], s_wx[r_loc][cc], sum);
                    }
                    h_acc[k] = sum;
                }
            }
            __syncthreads();
        }

        if (tid < F) {
            s_grad[tid] = static_cast<double>(g_acc) + kL2RegD * s_beta_d[tid];
        }
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            const int idx = tid + k * kThreads;
            if (idx < num_lower) {
                s_H[idx] = static_cast<double>(h_acc[k]) +
                           ((r_reg[k] == c_reg[k]) ? kL2RegD : 0.0);
            }
        }
        __syncthreads();

        if (block_cholesky_solve_f64(s_H, s_grad, s_u, s_beta_d, s_beta_f, beta_out, F,
                                     &s_inv_diag, &s_done)) {
            break;
        }
    }
}

template <int kBlockMaxF, int kItemsPerThread>
__global__ __launch_bounds__(kThreads) void logreg_tier2_coop_single_kernel(
    const float* __restrict__ X,
    const float* __restrict__ y,
    float* __restrict__ beta_out,
    int N,
    int F) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 600)
    constexpr int kLower = (kBlockMaxF * (kBlockMaxF + 1)) / 2;
    union SharedUnion {
        struct {
            float s_x[32][kBlockMaxF + 1];
            float s_wx[32][kBlockMaxF + 1];
            float s_df[32];
        } samp;
        struct {
            double s_H[kLower];
            double s_grad[kBlockMaxF];
            double s_u[kBlockMaxF];
            double s_inv_diag;
            int s_done;
        } chol;
    };
    __shared__ SharedUnion smem;
    __shared__ float s_beta_f[kBlockMaxF];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int num_lower = (F * (F + 1)) / 2;
    const int split_id = static_cast<int>(blockIdx.x);
    const int num_splits = static_cast<int>(gridDim.x);

    if (split_id == 0) {
        if (tid == 0) {
            g_converged = 0;
        }
        if (tid < F) {
            g_beta[tid] = 0.0;
            g_beta_f[tid] = 0.0f;
            beta_out[tid] = 0.0f;
        }
    }
    if (tid < F) {
        s_beta_f[tid] = 0.0f;
    }

    int r_reg[kItemsPerThread];
    int c_reg[kItemsPerThread];
    #pragma unroll
    for (int k = 0; k < kItemsPerThread; ++k) {
        const int idx = tid + k * kThreads;
        if (idx < num_lower) {
            decode_lt(idx, r_reg[k], c_reg[k]);
        } else {
            r_reg[k] = 0;
            c_reg[k] = 0;
        }
    }

    const int rows_per_split = (N + num_splits - 1) / num_splits;
    const int row_start = split_id * rows_per_split;
    const int row_end = ((row_start + rows_per_split) < N) ? (row_start + rows_per_split) : N;

    cooperative_groups::grid_group grid = cooperative_groups::this_grid();
    grid.sync();

    for (int it = 0; it < kHostLoopIters; ++it) {
        if (tid < F) {
            s_beta_f[tid] = g_beta_f[tid];
        }
        __syncthreads();

        float h_acc[kItemsPerThread];
        #pragma unroll
        for (int k = 0; k < kItemsPerThread; ++k) {
            h_acc[k] = 0.0f;
        }
        float g_acc = 0.0f;

        for (int base_i = row_start; base_i < row_end; base_i += 32) {
            const int valid = ((row_end - base_i) < 32) ? (row_end - base_i) : 32;

            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int r_loc = sub * 8 + warp_id;
                if (r_loc < valid) {
                    const float* row = X + static_cast<size_t>(base_i + r_loc) * static_cast<size_t>(F);
                    float z_part = 0.0f;
                    if (kBlockMaxF == 32) {
                        float xv = 0.0f;
                        if (lane < F) {
                            xv = __ldg(&row[lane]);
                            smem.samp.s_x[r_loc][lane] = xv;
                            z_part = xv * s_beta_f[lane];
                        }
                        const float z = warp_sum_f32(z_part);
                        float w = 0.0f;
                        if (lane == 0) {
                            const float p = stable_sigmoid_f32(z);
                            w = fmaxf(p * (1.0f - p), kMinWF);
                            smem.samp.s_df[r_loc] = p - __ldg(&y[base_i + r_loc]);
                        }
                        w = __shfl_sync(0xffffffffu, w, 0);
                        if (lane < F) {
                            smem.samp.s_wx[r_loc][lane] = xv * w;
                        }
                    } else {
                        for (int j = lane; j < F; j += 32) {
                            const float xv = __ldg(&row[j]);
                            smem.samp.s_x[r_loc][j] = xv;
                            z_part = fmaf(xv, s_beta_f[j], z_part);
                        }
                        const float z = warp_sum_f32(z_part);
                        float w = 0.0f;
                        if (lane == 0) {
                            const float p = stable_sigmoid_f32(z);
                            w = fmaxf(p * (1.0f - p), kMinWF);
                            smem.samp.s_df[r_loc] = p - __ldg(&y[base_i + r_loc]);
                        }
                        w = __shfl_sync(0xffffffffu, w, 0);
                        for (int j = lane; j < F; j += 32) {
                            smem.samp.s_wx[r_loc][j] = smem.samp.s_x[r_loc][j] * w;
                        }
                    }
                }
            }
            __syncthreads();

            if (tid < F) {
                for (int r_loc = 0; r_loc < valid; ++r_loc) {
                    g_acc = fmaf(smem.samp.s_x[r_loc][tid], smem.samp.s_df[r_loc], g_acc);
                }
            }

            #pragma unroll
            for (int k = 0; k < kItemsPerThread; ++k) {
                const int idx = tid + k * kThreads;
                if (idx < num_lower) {
                    const int rr = r_reg[k];
                    const int cc = c_reg[k];
                    float sum = h_acc[k];
                    for (int r_loc = 0; r_loc < valid; ++r_loc) {
                        sum = fmaf(smem.samp.s_x[r_loc][rr], smem.samp.s_wx[r_loc][cc], sum);
                    }
                    h_acc[k] = sum;
                }
            }
            __syncthreads();
        }

        double* out_H = g_H + static_cast<size_t>(split_id) * kLower;
        double* out_g = g_part_grad + static_cast<size_t>(split_id) * kTier2MaxF;
        #pragma unroll
        for (int k = 0; k < kItemsPerThread; ++k) {
            const int idx = tid + k * kThreads;
            if (idx < num_lower) {
                out_H[idx] = static_cast<double>(h_acc[k]);
            }
        }
        if (tid < F) {
            out_g[tid] = static_cast<double>(g_acc);
        }

        grid.sync();

        if (split_id == 0) {
            if (tid < F) {
                double g = kL2RegD * g_beta[tid];
                for (int s = 0; s < num_splits; ++s) {
                    g += g_part_grad[static_cast<size_t>(s) * kTier2MaxF + tid];
                }
                smem.chol.s_grad[tid] = g;
            }
            #pragma unroll
            for (int k = 0; k < kItemsPerThread; ++k) {
                const int idx = tid + k * kThreads;
                if (idx < num_lower) {
                    double h = (r_reg[k] == c_reg[k]) ? kL2RegD : 0.0;
                    for (int s = 0; s < num_splits; ++s) {
                        h += g_H[static_cast<size_t>(s) * kLower + idx];
                    }
                    smem.chol.s_H[idx] = h;
                }
            }
            __syncthreads();

            const bool conv = block_cholesky_solve_f64(
                smem.chol.s_H, smem.chol.s_grad, smem.chol.s_u,
                g_beta, g_beta_f, beta_out, F,
                &smem.chol.s_inv_diag, &smem.chol.s_done);
            if (tid == 0 && conv) {
                g_converged = 1;
            }
        }

        grid.sync();
        if (g_converged != 0) {
            break;
        }
    }
#else
    (void)X; (void)y; (void)beta_out; (void)N; (void)F;
#endif
}

// ============================================================================
// Tier 2 (`n_features <= 64 && n_samples > 2,048`, up to `100,000` samples):
// Single-Kernel-Per-Iter Split-`N` FP32 Register Hessian + Last-Block Cholesky!
// - Cuts kernel launches from `91` down to `37` (`1` kernel per IRLS iter)!
// - Cuts per-sample compute time ~10x via 32-row FP32 register outer products!
// ============================================================================
__global__ __launch_bounds__(kThreads) void logreg_init_state_kernel(float* __restrict__ beta_out,
                                                                     int F) {
    const int j = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
    if (j == 0) {
        g_converged = 0;
        g_retired = 0u;
    }
    if (j < F) {
        g_beta[j] = 0.0;
        g_beta_f[j] = 0.0f;
        beta_out[j] = 0.0f;
    }
}

__global__ __launch_bounds__(kThreads) void logreg_tier2_fused_iter_kernel(
    const float* __restrict__ X,
    const float* __restrict__ y,
    float* __restrict__ beta_out,
    int N,
    int F) {
    if (g_converged != 0) {
        return;
    }

    __shared__ float s_x[32][65];
    __shared__ float s_wx[32][65];
    __shared__ float s_df[32];
    __shared__ float s_beta_f[kTier2MaxF];
    __shared__ double s_H[kTier2Lower];
    __shared__ double s_grad[kTier2MaxF];
    __shared__ double s_u[kTier2MaxF];
    __shared__ double s_inv_diag;
    __shared__ int s_done;
    __shared__ bool s_is_last;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int num_lower = (F * (F + 1)) / 2;
    const int split_id = static_cast<int>(blockIdx.x);
    const int num_splits = static_cast<int>(gridDim.x);

    if (tid < F) {
        s_beta_f[tid] = g_beta_f[tid];
    }
    __syncthreads();

    int r_reg[9];
    int c_reg[9];
    float h_acc[9] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        const int idx = tid + k * kThreads;
        if (idx < num_lower) {
            decode_lt(idx, r_reg[k], c_reg[k]);
        } else {
            r_reg[k] = 0;
            c_reg[k] = 0;
        }
    }

    float g_acc = 0.0f;
    const int rows_per_split = (N + num_splits - 1) / num_splits;
    const int row_start = split_id * rows_per_split;
    const int row_end = ((row_start + rows_per_split) < N) ? (row_start + rows_per_split) : N;

    for (int base_i = row_start; base_i < row_end; base_i += 32) {
        const int valid = ((row_end - base_i) < 32) ? (row_end - base_i) : 32;

        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int r_loc = sub * 8 + warp_id;
            if (r_loc < valid) {
                const float* row = X + static_cast<size_t>(base_i + r_loc) * static_cast<size_t>(F);
                float z_part = 0.0f;
                for (int j = lane; j < F; j += 32) {
                    const float xv = __ldg(&row[j]);
                    s_x[r_loc][j] = xv;
                    z_part = fmaf(xv, s_beta_f[j], z_part);
                }
                const float z = warp_sum_f32(z_part);
                float w = 0.0f;
                if (lane == 0) {
                    const float p = stable_sigmoid_f32(z);
                    w = fmaxf(p * (1.0f - p), kMinWF);
                    s_df[r_loc] = p - __ldg(&y[base_i + r_loc]);
                }
                w = __shfl_sync(0xffffffffu, w, 0);
                for (int j = lane; j < F; j += 32) {
                    s_wx[r_loc][j] = s_x[r_loc][j] * w;
                }
            }
        }
        __syncthreads();

        if (tid < F) {
            for (int r_loc = 0; r_loc < valid; ++r_loc) {
                g_acc = fmaf(s_x[r_loc][tid], s_df[r_loc], g_acc);
            }
        }

        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            const int idx = tid + k * kThreads;
            if (idx < num_lower) {
                const int rr = r_reg[k];
                const int cc = c_reg[k];
                float sum = h_acc[k];
                for (int r_loc = 0; r_loc < valid; ++r_loc) {
                    sum = fmaf(s_x[r_loc][rr], s_wx[r_loc][cc], sum);
                }
                h_acc[k] = sum;
            }
        }
        __syncthreads();
    }

    if (num_splits == 1) {
        if (tid < F) {
            s_grad[tid] = static_cast<double>(g_acc) + kL2RegD * g_beta[tid];
        }
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            const int idx = tid + k * kThreads;
            if (idx < num_lower) {
                s_H[idx] = static_cast<double>(h_acc[k]) +
                           ((r_reg[k] == c_reg[k]) ? kL2RegD : 0.0);
            }
        }
        __syncthreads();
        if (block_cholesky_solve_f64(s_H, s_grad, s_u, g_beta, g_beta_f, beta_out, F,
                                     &s_inv_diag, &s_done)) {
            if (tid == 0) g_converged = 1;
        }
        return;
    }

    double* out_H = g_H + static_cast<size_t>(split_id) * kTier2Lower;
    double* out_g = g_part_grad + static_cast<size_t>(split_id) * kTier2MaxF;
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        const int idx = tid + k * kThreads;
        if (idx < num_lower) {
            out_H[idx] = static_cast<double>(h_acc[k]);
        }
    }
    if (tid < F) {
        out_g[tid] = static_cast<double>(g_acc);
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence();
        const unsigned int prev = atomicAdd(&g_retired, 1u);
        s_is_last = (prev + 1u == static_cast<unsigned int>(num_splits));
    }
    __syncthreads();
    if (!s_is_last) {
        return;
    }

    __threadfence();

    if (tid < F) {
        double g = kL2RegD * g_beta[tid];
        for (int s = 0; s < num_splits; ++s) {
            g += static_cast<const volatile double*>(g_part_grad)[static_cast<size_t>(s) * kTier2MaxF + tid];
        }
        s_grad[tid] = g;
    }

    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        const int idx = tid + k * kThreads;
        if (idx < num_lower) {
            double h = (r_reg[k] == c_reg[k]) ? kL2RegD : 0.0;
            for (int s = 0; s < num_splits; ++s) {
                h += static_cast<const volatile double*>(g_H)[static_cast<size_t>(s) * kTier2Lower + idx];
            }
            s_H[idx] = h;
        }
    }
    __syncthreads();

    const bool conv = block_cholesky_solve_f64(
        s_H, s_grad, s_u, g_beta, g_beta_f, beta_out, F, &s_inv_diag, &s_done);
    if (tid == 0) {
        if (conv) {
            g_converged = 1;
        }
        atomicExch(&g_retired, 0u);
    }
}

// ============================================================================
// Tier 3 (`64 < n_features <= 1,000`, up to `100,000` samples):
// Fast FP32 Tiled `32 x 32` Symmetric Gram `X^T diag(W) X` + 256-Thread Cholesky!
// ============================================================================
__global__ __launch_bounds__(kThreads) void logreg_tier3_weights_kernel(
    const float* __restrict__ X,
    const float* __restrict__ y,
    int N,
    int F) {
    if (g_converged != 0) {
        return;
    }
    const int warp_global = (static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x)) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (warp_global >= N) {
        return;
    }

    const float* row = X + static_cast<size_t>(warp_global) * static_cast<size_t>(F);
    float z_part = 0.0f;
    for (int j = lane; j < F; j += 32) {
        z_part = fmaf(__ldg(&row[j]), g_beta_f[j], z_part);
    }
    const float z = warp_sum_f32(z_part);
    if (lane == 0) {
        const float p = stable_sigmoid_f32(z);
        const float w = fmaxf(p * (1.0f - p), kMinWF);
        g_diff_f[warp_global] = p - __ldg(&y[warp_global]);
        g_sqrt_w_f[warp_global] = sqrtf(w);
    }
}

// Warp-per-feature parallel FP32 gradient reduction (`8` features per 256-thread block)
__global__ __launch_bounds__(kThreads) void logreg_tier3_grad_kernel(
    const float* __restrict__ X,
    int N,
    int F) {
    if (g_converged != 0) {
        return;
    }
    const int j = (static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x)) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (j >= F) {
        return;
    }

    float sum = 0.0f;
    for (int i = lane; i < N; i += 32) {
        sum = fmaf(__ldg(&X[static_cast<size_t>(i) * F + j]), g_diff_f[i], sum);
    }
    sum = warp_sum_f32(sum);
    if (lane == 0) {
        g_grad[j] = static_cast<double>(sum) + kL2RegD * g_beta[j];
    }
}

__global__ __launch_bounds__(kThreads) void logreg_tier3_hessian_symm_kernel(
    const float* __restrict__ X,
    int N,
    int F) {
    if (g_converged != 0) {
        return;
    }

    int br = 0, bc = 0;
    decode_lt(static_cast<int>(blockIdx.x), br, bc);
    const int base_r = br * 32;
    const int base_c = bc * 32;

    __shared__ float s_R[16][33];
    __shared__ float s_C[16][33];

    const int tid = static_cast<int>(threadIdx.x);
    const int ty = tid >> 4;
    const int tx = tid & 15;

    float acc[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};

    for (int i_tile = 0; i_tile < N; i_tile += 16) {
        const int row_i = i_tile + ty;
        const float sw = (row_i < N) ? g_sqrt_w_f[row_i] : 0.0f;
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int fr = base_r + tx + s * 16;
            const int fc = base_c + tx + s * 16;
            s_R[ty][tx + s * 16] =
                (row_i < N && fr < F)
                    ? (__ldg(&X[static_cast<size_t>(row_i) * F + fr]) * sw)
                    : 0.0f;
            s_C[ty][tx + s * 16] =
                (row_i < N && fc < F)
                    ? (__ldg(&X[static_cast<size_t>(row_i) * F + fc]) * sw)
                    : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float r0 = s_R[k][ty * 2 + 0];
            const float r1 = s_R[k][ty * 2 + 1];
            const float c0 = s_C[k][tx * 2 + 0];
            const float c1 = s_C[k][tx * 2 + 1];
            acc[0][0] = fmaf(r0, c0, acc[0][0]);
            acc[0][1] = fmaf(r0, c1, acc[0][1]);
            acc[1][0] = fmaf(r1, c0, acc[1][0]);
            acc[1][1] = fmaf(r1, c1, acc[1][1]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ir = 0; ir < 2; ++ir) {
        #pragma unroll
        for (int ic = 0; ic < 2; ++ic) {
            const int gr = base_r + ty * 2 + ir;
            const int gc = base_c + tx * 2 + ic;
            if (gr < F && gc <= gr) {
                double val = static_cast<double>(acc[ir][ic]);
                if (gr == gc) {
                    val += kL2RegD;
                }
                g_H[lt_idx(gr, gc)] = val;
            }
        }
    }
}

__global__ __launch_bounds__(kThreads) void logreg_tier3_cholesky_solve_kernel(
    float* __restrict__ beta_out,
    int F) {
    if (g_converged != 0) {
        return;
    }

    __shared__ double s_inv_diag;
    __shared__ double s_sum[kThreads];

    const int tid = static_cast<int>(threadIdx.x);

    for (int k = 0; k < F; ++k) {
        if (tid == 0) {
            const double lkk = sqrt(fmax(g_H[lt_idx(k, k)], 1.0e-18));
            g_H[lt_idx(k, k)] = lkk;
            s_inv_diag = 1.0 / lkk;
        }
        __syncthreads();

        const double inv_d = s_inv_diag;
        for (int i = k + 1 + tid; i < F; i += kThreads) {
            g_H[lt_idx(i, k)] *= inv_d;
        }
        __syncthreads();

        const int rem = F - (k + 1);
        const int rem_pairs = (rem * (rem + 1)) / 2;
        for (int p = tid; p < rem_pairs; p += kThreads) {
            int rl = 0, cl = 0;
            decode_lt(p, rl, cl);
            const int r = k + 1 + rl;
            const int c = k + 1 + cl;
            g_H[lt_idx(r, c)] -= g_H[lt_idx(r, k)] * g_H[lt_idx(c, k)];
        }
        __syncthreads();
    }

    for (int i = 0; i < F; ++i) {
        double part = 0.0;
        for (int j = tid; j < i; j += kThreads) {
            part += g_H[lt_idx(i, j)] * g_sol[j];
        }
        s_sum[tid] = part;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off) s_sum[tid] += s_sum[tid + off];
            __syncthreads();
        }
        if (tid == 0) {
            g_sol[i] = (g_grad[i] - s_sum[0]) / g_H[lt_idx(i, i)];
        }
        __syncthreads();
    }

    for (int i = F - 1; i >= 0; --i) {
        double part = 0.0;
        for (int j = i + 1 + tid; j < F; j += kThreads) {
            part += g_H[lt_idx(j, i)] * g_sol[j];
        }
        s_sum[tid] = part;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off) s_sum[tid] += s_sum[tid + off];
            __syncthreads();
        }
        if (tid == 0) {
            const double delta_i = (g_sol[i] - s_sum[0]) / g_H[lt_idx(i, i)];
            g_sol[i] = delta_i;
            const double nb = g_beta[i] - delta_i;
            g_beta[i] = nb;
            const float nbf = static_cast<float>(nb);
            g_beta_f[i] = nbf;
            beta_out[i] = nbf;
        }
        __syncthreads();
    }

    double sq = 0.0;
    for (int j = tid; j < F; j += kThreads) {
        sq += g_sol[j] * g_sol[j];
    }
    s_sum[tid] = sq;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) s_sum[tid] += s_sum[tid + off];
        __syncthreads();
    }
    if (tid == 0 && s_sum[0] < kTolSq) {
        g_converged = 1;
    }
}

}  // namespace

extern "C" void solve(const float* X, const float* y, float* beta,
                      int n_samples, int n_features) {
    if (n_samples <= 0 || n_features <= 0) {
        return;
    }

    if (n_features <= 16 && n_samples <= 64) {
        logreg_warp_f16_kernel<<<1, 32>>>(X, y, beta, n_samples, n_features);
        return;
    }

    if (n_features <= kTier2MaxF && n_samples <= 256) {
        logreg_single_block_tiled_kernel<<<1, kThreads>>>(X, y, beta, n_samples, n_features);
        return;
    }

    if (n_features <= kTier2MaxF) {
        static int s_max_coop32 = -1;
        static int s_max_coop64 = -1;
        if (s_max_coop32 < 0) {
            int dev = 0, sup = 0, sms = 0, b32 = 0, b64 = 0;
            cudaFuncAttributes a32{}, a64{};
            if (cudaGetDevice(&dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&sup, cudaDevAttrCooperativeLaunch, dev) == cudaSuccess &&
                sup &&
                cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
                cudaFuncGetAttributes(&a32, logreg_tier2_coop_single_kernel<32, 3>) == cudaSuccess &&
                a32.ptxVersion >= 60 && a32.sharedSizeBytes >= 1024 &&
                cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &b32, logreg_tier2_coop_single_kernel<32, 3>, kThreads, 0) == cudaSuccess &&
                cudaFuncGetAttributes(&a64, logreg_tier2_coop_single_kernel<64, 9>) == cudaSuccess &&
                a64.ptxVersion >= 60 && a64.sharedSizeBytes >= 1024 &&
                cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &b64, logreg_tier2_coop_single_kernel<64, 9>, kThreads, 0) == cudaSuccess) {
                s_max_coop32 = (sms * b32 < kTier2MaxSplits) ? (sms * b32) : kTier2MaxSplits;
                s_max_coop64 = (sms * b64 < kTier2MaxSplits) ? (sms * b64) : kTier2MaxSplits;
            } else {
                cudaGetLastError();
                s_max_coop32 = 0;
                s_max_coop64 = 0;
            }
        }

        const int max_coop = (n_features <= 32) ? s_max_coop32 : s_max_coop64;
        if (max_coop > 0) {
            int splits = (n_samples + 255) / 256;
            if (splits < 1) splits = 1;
            if (splits > max_coop) splits = max_coop;
            void* args[] = {
                const_cast<float**>(&X),
                const_cast<float**>(&y),
                &beta,
                &n_samples,
                &n_features
            };
            const void* fn = (n_features <= 32)
                                 ? reinterpret_cast<const void*>(logreg_tier2_coop_single_kernel<32, 3>)
                                 : reinterpret_cast<const void*>(logreg_tier2_coop_single_kernel<64, 9>);
            if (cudaLaunchCooperativeKernel(
                    fn, dim3(static_cast<unsigned int>(splits)), dim3(kThreads), args, 0, nullptr) ==
                cudaSuccess) {
                return;
            }
            cudaGetLastError();
        }

        const unsigned int f_blocks = static_cast<unsigned int>((n_features + 255) / 256);
        logreg_init_state_kernel<<<f_blocks, kThreads>>>(beta, n_features);
        int splits = (n_samples + 511) / 512;
        if (splits < 1) splits = 1;
        if (splits > kTier2MaxSplits) splits = kTier2MaxSplits;
        for (int it = 0; it < kHostLoopIters; ++it) {
            logreg_tier2_fused_iter_kernel<<<static_cast<unsigned int>(splits), kThreads>>>(
                X, y, beta, n_samples, n_features);
        }
        return;
    }

    const unsigned int f_blocks = static_cast<unsigned int>((n_features + 255) / 256);
    logreg_init_state_kernel<<<f_blocks, kThreads>>>(beta, n_features);

    const unsigned int w_blocks = static_cast<unsigned int>((n_samples + 7) / 8);
    const unsigned int g_blocks = static_cast<unsigned int>((n_features + 7) / 8);
    const int grid_f = (n_features + 31) / 32;
    const unsigned int h_tiles = static_cast<unsigned int>((grid_f * (grid_f + 1)) / 2);

    for (int it = 0; it < kHostLoopIters; ++it) {
        logreg_tier3_weights_kernel<<<w_blocks, kThreads>>>(X, y, n_samples, n_features);
        logreg_tier3_grad_kernel<<<g_blocks, kThreads>>>(X, n_samples, n_features);
        logreg_tier3_hessian_symm_kernel<<<h_tiles, kThreads>>>(X, n_samples, n_features);
        logreg_tier3_cholesky_solve_kernel<<<1, kThreads>>>(beta, n_features);

    }
}
