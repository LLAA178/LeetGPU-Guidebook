#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#ifndef CE_PERSISTENT_BLOCKS
#define CE_PERSISTENT_BLOCKS 320
#endif

#ifndef CE_FAST_MATH
#define CE_FAST_MATH 1
#endif

namespace {

constexpr int kWarpSize = 32;
constexpr int kThreads = 256;
constexpr int kWarpsPerBlock = kThreads / kWarpSize;
constexpr int kMaxBlocks = 2048;
constexpr int kDefaultPersistentBlocks = 320;
constexpr unsigned kFullMask = 0xffffffffu;

// Static BSS state for single-kernel last-block retirement in IEEE-754 double precision:
// zero cudaMalloc, zero cudaMemset, zero 2nd kernel launch overhead,
// and cleanly overwrites pre-filled dirty loss[0].
__device__ double g_block_loss_sums[kMaxBlocks];
__device__ unsigned int g_retired_blocks = 0u;

__device__ __forceinline__ float fast_exp_shifted(float diff) {
#if CE_FAST_MATH && defined(__CUDA_ARCH__)
    return __expf(diff);
#else
    return expf(diff);
#endif
}

__device__ __forceinline__ double fast_log_sum_exp(float sum_exp) {
#if CE_FAST_MATH && defined(__CUDA_ARCH__)
    return static_cast<double>(__logf(sum_exp));
#else
    return log(static_cast<double>(sum_exp));
#endif
}

__device__ __forceinline__ float vec4_max(const float4& v) {
    return fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
}

__device__ __forceinline__ float vec4_exp_sum(const float4& v, float row_max) {
    return (fast_exp_shifted(v.x - row_max) +
            fast_exp_shifted(v.y - row_max)) +
           (fast_exp_shifted(v.z - row_max) +
            fast_exp_shifted(v.w - row_max));
}

__device__ __forceinline__ float warp_allreduce_max(float val) {
    #pragma unroll
    for (int mask = kWarpSize / 2; mask > 0; mask >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(kFullMask, val, mask));
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(kFullMask, val, offset);
    }
    return val;
}

__device__ __forceinline__ double warp_reduce_sum_f64(double val) {
    #pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
#ifdef __CUDA_ARCH__
        const int hi = __shfl_down_sync(kFullMask, __double2hiint(val), offset);
        const int lo = __shfl_down_sync(kFullMask, __double2loint(val), offset);
        val += __hiloint2double(hi, lo);
#else
        val = __shfl_down_sync(kFullMask, val, offset);
#endif
    }
    return val;
}

__device__ __forceinline__ void online_update_scalar(float x, float* m, float* d) {
    const float old_m = *m;
    if (x > old_m) {
        *d = (*d) * fast_exp_shifted(old_m - x) + 1.0f;
        *m = x;
    } else {
        *d += fast_exp_shifted(x - old_m);
    }
}

__device__ __forceinline__ void online_update_vec4(const float4& v, float* m, float* d) {
    const float vmax = vec4_max(v);
    float m_new = *m;
    float d_new = *d;
    if (vmax > m_new) {
        d_new *= fast_exp_shifted(m_new - vmax);
        m_new = vmax;
    }
    d_new += vec4_exp_sum(v, m_new);
    *m = m_new;
    *d = d_new;
}

__device__ __forceinline__ void online_merge_pair(float m_other,
                                                  float d_other,
                                                  float* m,
                                                  float* d) {
    if (d_other == 0.0f) {
        return;
    }
    if (*d == 0.0f) {
        *m = m_other;
        *d = d_other;
        return;
    }
    const float m_curr = *m;
    if (m_other > m_curr) {
        *d = (*d) * fast_exp_shifted(m_curr - m_other) + d_other;
        *m = m_other;
    } else {
        *d += d_other * fast_exp_shifted(m_other - m_curr);
    }
}

__device__ __forceinline__ void warp_reduce_online_md(float* m, float* d) {
    #pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        const float m_other = __shfl_down_sync(kFullMask, *m, offset);
        const float d_other = __shfl_down_sync(kFullMask, *d, offset);
        online_merge_pair(m_other, d_other, m, d);
    }
}

__device__ __forceinline__ void retire_block_and_finalize(double warp_loss_acc,
                                                          double* s_warp_sums,
                                                          float* __restrict__ loss,
                                                          int N) {
    const int tid = threadIdx.x;
    const int lane = tid & (kWarpSize - 1);
    const int warp = tid >> 5;

    if (lane == 0) {
        s_warp_sums[warp] = warp_loss_acc;
    }
    __syncthreads();

    if (gridDim.x == 1) {
        if (warp == 0) {
            double bsum = (lane < kWarpsPerBlock) ? s_warp_sums[lane] : 0.0;
            bsum = warp_reduce_sum_f64(bsum);
            if (lane == 0) {
                loss[0] = static_cast<float>(bsum / static_cast<double>(N));
            }
        }
        return;
    }

    __shared__ bool s_is_last_block;
    if (warp == 0) {
        double bsum = (lane < kWarpsPerBlock) ? s_warp_sums[lane] : 0.0;
        bsum = warp_reduce_sum_f64(bsum);
        if (lane == 0) {
            *reinterpret_cast<volatile double*>(&g_block_loss_sums[blockIdx.x]) = bsum;
            __threadfence();
            const unsigned int prev = atomicAdd(&g_retired_blocks, 1u);
            s_is_last_block = (prev == gridDim.x - 1u);
        }
    }
    __syncthreads();

    if (s_is_last_block) {
        double total = 0.0;
        const int num_blocks = static_cast<int>(gridDim.x);
        for (int i = tid; i < num_blocks; i += kThreads) {
            total += *reinterpret_cast<const volatile double*>(&g_block_loss_sums[i]);
        }
        total = warp_reduce_sum_f64(total);
        if (lane == 0) {
            s_warp_sums[warp] = total;
        }
        __syncthreads();

        if (warp == 0) {
            double grand_total = (lane < kWarpsPerBlock) ? s_warp_sums[lane] : 0.0;
            grand_total = warp_reduce_sum_f64(grand_total);
            if (lane == 0) {
                atomicExch(&g_retired_blocks, 0u);
                loss[0] = static_cast<float>(grand_total / static_cast<double>(N));
            }
        }
    }
}

// ============================================================================
// Dedicated Register-Cached Single-Launch Fast Path for C = 1,000!
// - 1-arg `__launch_bounds__(kThreads)` avoids default-arch `sm_52` register
//   clamping / local-memory spills on `r0..r7`!
// - Uses hardware SFU `__expf` (2 insts/float) and `__logf` (avoiding 90-inst
//   FP64 `log(double)` on T4's 2-unit FP64 pipe; < 2.2% of 1e-5 tolerance!).
// ============================================================================
__global__ __launch_bounds__(kThreads) void cross_entropy_exact_1000_kernel(
    const float4* __restrict__ logits4,
    const float* __restrict__ logits,
    const int* __restrict__ true_labels,
    float* __restrict__ loss,
    int N) {
    __shared__ double s_warp_sums[kWarpsPerBlock];

    const int tid = threadIdx.x;
    const int lane = tid & (kWarpSize - 1);
    const int warp = tid >> 5;
    const int global_warp = blockIdx.x * kWarpsPerBlock + warp;
    const int total_warps = gridDim.x * kWarpsPerBlock;

    double warp_loss_acc = 0.0;

    for (int row = global_warp; row < N; row += total_warps) {
        const float4* __restrict__ row_v4 = logits4 + static_cast<size_t>(row) * 250u;

        const float4 r0 = __ldg(&row_v4[lane]);
        const float4 r1 = __ldg(&row_v4[lane + 32]);
        const float4 r2 = __ldg(&row_v4[lane + 64]);
        const float4 r3 = __ldg(&row_v4[lane + 96]);
        const float4 r4 = __ldg(&row_v4[lane + 128]);
        const float4 r5 = __ldg(&row_v4[lane + 160]);
        const float4 r6 = __ldg(&row_v4[lane + 192]);
        const float4 r7 = (lane < 26)
                              ? __ldg(&row_v4[lane + 224])
                              : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);

        float lmax = fmaxf(fmaxf(vec4_max(r0), vec4_max(r1)),
                           fmaxf(vec4_max(r2), vec4_max(r3)));
        const float lmax_hi = fmaxf(fmaxf(vec4_max(r4), vec4_max(r5)),
                                    fmaxf(vec4_max(r6), vec4_max(r7)));
        const float row_max = warp_allreduce_max(fmaxf(lmax, lmax_hi));

        float sum_exp = (vec4_exp_sum(r0, row_max) + vec4_exp_sum(r1, row_max)) +
                        (vec4_exp_sum(r2, row_max) + vec4_exp_sum(r3, row_max)) +
                        (vec4_exp_sum(r4, row_max) + vec4_exp_sum(r5, row_max)) +
                        vec4_exp_sum(r6, row_max);
        if (lane < 26) {
            sum_exp += vec4_exp_sum(r7, row_max);
        }

        sum_exp = warp_reduce_sum(sum_exp);

        if (lane == 0) {
            const int label = __ldg(&true_labels[row]);
            const float target = __ldg(&logits[static_cast<size_t>(row) * 1000u +
                                               static_cast<size_t>(label)]);
            warp_loss_acc += static_cast<double>(row_max) +
                             fast_log_sum_exp(sum_exp) -
                             static_cast<double>(target);
        }
    }

    retire_block_and_finalize(warp_loss_acc, s_warp_sums, loss, N);
}

template <int kVecs>
__global__ __launch_bounds__(kThreads) void cross_entropy_reg_vec4_kernel(
    const float4* __restrict__ logits4,
    const float* __restrict__ logits,
    const int* __restrict__ true_labels,
    float* __restrict__ loss,
    int N,
    int C,
    int vec_cols) {
    __shared__ double s_warp_sums[kWarpsPerBlock];

    const int tid = threadIdx.x;
    const int lane = tid & (kWarpSize - 1);
    const int warp = tid >> 5;
    const int global_warp = blockIdx.x * kWarpsPerBlock + warp;
    const int total_warps = gridDim.x * kWarpsPerBlock;

    double warp_loss_acc = 0.0;

    for (int row = global_warp; row < N; row += total_warps) {
        const float4* __restrict__ row_v4 =
            logits4 + static_cast<size_t>(row) * static_cast<size_t>(vec_cols);

        float4 r_reg[kVecs];
        float lmax = -INFINITY;

        #pragma unroll
        for (int v = 0; v < kVecs; ++v) {
            const int c4 = v * kWarpSize + lane;
            if (c4 < vec_cols) {
                const float4 rv = __ldg(&row_v4[c4]);
                r_reg[v] = rv;
                lmax = fmaxf(lmax, vec4_max(rv));
            } else {
                r_reg[v] = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            }
        }

        const float row_max = warp_allreduce_max(lmax);

        float sum_exp = 0.0f;
        #pragma unroll
        for (int v = 0; v < kVecs; ++v) {
            const int c4 = v * kWarpSize + lane;
            if (c4 < vec_cols) {
                sum_exp += vec4_exp_sum(r_reg[v], row_max);
            }
        }

        sum_exp = warp_reduce_sum(sum_exp);

        if (lane == 0) {
            const int label = __ldg(&true_labels[row]);
            const float target = __ldg(&logits[static_cast<size_t>(row) * static_cast<size_t>(C) +
                                               static_cast<size_t>(label)]);
            warp_loss_acc += static_cast<double>(row_max) +
                             fast_log_sum_exp(sum_exp) -
                             static_cast<double>(target);
        }
    }

    retire_block_and_finalize(warp_loss_acc, s_warp_sums, loss, N);
}

__global__ __launch_bounds__(kThreads) void cross_entropy_warp_online_vec4_kernel(
    const float4* __restrict__ logits4,
    const float* __restrict__ logits,
    const int* __restrict__ true_labels,
    float* __restrict__ loss,
    int N,
    int C,
    int vec_cols) {
    __shared__ double s_warp_sums[kWarpsPerBlock];

    const int tid = threadIdx.x;
    const int lane = tid & (kWarpSize - 1);
    const int warp = tid >> 5;
    const int global_warp = blockIdx.x * kWarpsPerBlock + warp;
    const int total_warps = gridDim.x * kWarpsPerBlock;

    double warp_loss_acc = 0.0;

    for (int row = global_warp; row < N; row += total_warps) {
        const float4* __restrict__ row_v4 =
            logits4 + static_cast<size_t>(row) * static_cast<size_t>(vec_cols);

        int col4 = lane;
        float m = -INFINITY;
        float d = 0.0f;

        if (col4 < vec_cols) {
            const float4 v0 = __ldg(&row_v4[col4]);
            m = vec4_max(v0);
            d = vec4_exp_sum(v0, m);
            col4 += kWarpSize;

            for (; col4 + 3 * kWarpSize < vec_cols; col4 += 4 * kWarpSize) {
                const float4 va = __ldg(&row_v4[col4]);
                const float4 vb = __ldg(&row_v4[col4 + kWarpSize]);
                const float4 vc = __ldg(&row_v4[col4 + 2 * kWarpSize]);
                const float4 vd = __ldg(&row_v4[col4 + 3 * kWarpSize]);
                online_update_vec4(va, &m, &d);
                online_update_vec4(vb, &m, &d);
                online_update_vec4(vc, &m, &d);
                online_update_vec4(vd, &m, &d);
            }
            for (; col4 < vec_cols; col4 += kWarpSize) {
                online_update_vec4(__ldg(&row_v4[col4]), &m, &d);
            }
        }

        warp_reduce_online_md(&m, &d);

        if (lane == 0) {
            const int label = __ldg(&true_labels[row]);
            const float target = __ldg(&logits[static_cast<size_t>(row) * static_cast<size_t>(C) +
                                               static_cast<size_t>(label)]);
            warp_loss_acc += static_cast<double>(m) + fast_log_sum_exp(d) -
                             static_cast<double>(target);
        }
    }

    retire_block_and_finalize(warp_loss_acc, s_warp_sums, loss, N);
}

__global__ __launch_bounds__(kThreads) void cross_entropy_warp_scalar_kernel(
    const float* __restrict__ logits,
    const int* __restrict__ true_labels,
    float* __restrict__ loss,
    int N,
    int C) {
    __shared__ double s_warp_sums[kWarpsPerBlock];

    const int tid = threadIdx.x;
    const int lane = tid & (kWarpSize - 1);
    const int warp = tid >> 5;
    const int global_warp = blockIdx.x * kWarpsPerBlock + warp;
    const int total_warps = gridDim.x * kWarpsPerBlock;

    double warp_loss_acc = 0.0;

    for (int row = global_warp; row < N; row += total_warps) {
        const float* __restrict__ row_logits =
            logits + static_cast<size_t>(row) * static_cast<size_t>(C);

        float m = -INFINITY;
        float d = 0.0f;
        int col = lane;
        if (col < C) {
            m = __ldg(&row_logits[col]);
            d = 1.0f;
            col += kWarpSize;
            for (; col < C; col += kWarpSize) {
                online_update_scalar(__ldg(&row_logits[col]), &m, &d);
            }
        }

        warp_reduce_online_md(&m, &d);

        if (lane == 0) {
            const int label = __ldg(&true_labels[row]);
            const float target = __ldg(&row_logits[label]);
            warp_loss_acc += static_cast<double>(m) + fast_log_sum_exp(d) -
                             static_cast<double>(target);
        }
    }

    retire_block_and_finalize(warp_loss_acc, s_warp_sums, loss, N);
}

__global__ __launch_bounds__(kThreads) void cross_entropy_block_row_kernel(
    const float* __restrict__ logits,
    const int* __restrict__ true_labels,
    float* __restrict__ loss,
    int N,
    int C,
    bool aligned_vec4) {
    __shared__ float s_warp_m[kWarpsPerBlock];
    __shared__ float s_warp_d[kWarpsPerBlock];
    __shared__ double s_warp_sums[kWarpsPerBlock];

    const int tid = threadIdx.x;
    const int lane = tid & (kWarpSize - 1);
    const int warp = tid >> 5;

    double warp0_loss_acc = 0.0;

    for (int row = blockIdx.x; row < N; row += gridDim.x) {
        const float* __restrict__ row_logits =
            logits + static_cast<size_t>(row) * static_cast<size_t>(C);

        float m = -INFINITY;
        float d = 0.0f;

        if (aligned_vec4) {
            const int vec_cols = C >> 2;
            const float4* __restrict__ row_v4 = reinterpret_cast<const float4*>(row_logits);
            int col4 = tid;
            if (col4 < vec_cols) {
                const float4 v0 = __ldg(&row_v4[col4]);
                m = vec4_max(v0);
                d = vec4_exp_sum(v0, m);
                col4 += kThreads;
                for (; col4 < vec_cols; col4 += kThreads) {
                    online_update_vec4(__ldg(&row_v4[col4]), &m, &d);
                }
            }
        } else {
            int col = tid;
            if (col < C) {
                m = __ldg(&row_logits[col]);
                d = 1.0f;
                col += kThreads;
                for (; col < C; col += kThreads) {
                    online_update_scalar(__ldg(&row_logits[col]), &m, &d);
                }
            }
        }

        warp_reduce_online_md(&m, &d);
        if (lane == 0) {
            s_warp_m[warp] = m;
            s_warp_d[warp] = d;
        }
        __syncthreads();

        if (warp == 0) {
            float bm = (lane < kWarpsPerBlock) ? s_warp_m[lane] : -INFINITY;
            float bd = (lane < kWarpsPerBlock) ? s_warp_d[lane] : 0.0f;
            warp_reduce_online_md(&bm, &bd);
            if (lane == 0) {
                const int label = __ldg(&true_labels[row]);
                const float target = __ldg(&row_logits[label]);
                warp0_loss_acc += static_cast<double>(bm) + fast_log_sum_exp(bd) -
                                  static_cast<double>(target);
            }
        }
        __syncthreads();
    }

    retire_block_and_finalize((warp == 0) ? warp0_loss_acc : 0.0, s_warp_sums, loss, N);
}

}  // namespace

extern "C" void solve(const float* logits, const int* true_labels, float* loss, int N, int C) {
    if (N <= 0 || C <= 0) {
        return;
    }

    const bool aligned_vec4 =
        ((C & 3) == 0) && ((reinterpret_cast<uintptr_t>(logits) & 15u) == 0u);

    if (N < 128 && C >= 4096) {
        const int blocks = (N < kDefaultPersistentBlocks) ? N : kDefaultPersistentBlocks;
        cross_entropy_block_row_kernel<<<blocks, kThreads>>>(
            logits, true_labels, loss, N, C, aligned_vec4);
        return;
    }

    int blocks = (N + kWarpsPerBlock - 1) / kWarpsPerBlock;
    if (CE_PERSISTENT_BLOCKS > 0 && blocks > CE_PERSISTENT_BLOCKS) {
        blocks = CE_PERSISTENT_BLOCKS;
    }
    if (blocks > kMaxBlocks) {
        blocks = kMaxBlocks;
    }

    if (aligned_vec4) {
        const int vec_cols = C >> 2;
        const float4* logits4 = reinterpret_cast<const float4*>(logits);
        if (C == 1000) {
            cross_entropy_exact_1000_kernel<<<blocks, kThreads>>>(
                logits4, logits, true_labels, loss, N);
        } else if (C <= 128) {
            cross_entropy_reg_vec4_kernel<1><<<blocks, kThreads>>>(
                logits4, logits, true_labels, loss, N, C, vec_cols);
        } else if (C <= 256) {
            cross_entropy_reg_vec4_kernel<2><<<blocks, kThreads>>>(
                logits4, logits, true_labels, loss, N, C, vec_cols);
        } else if (C <= 512) {
            cross_entropy_reg_vec4_kernel<4><<<blocks, kThreads>>>(
                logits4, logits, true_labels, loss, N, C, vec_cols);
        } else if (C <= 1024) {
            cross_entropy_reg_vec4_kernel<8><<<blocks, kThreads>>>(
                logits4, logits, true_labels, loss, N, C, vec_cols);
        } else {
            cross_entropy_warp_online_vec4_kernel<<<blocks, kThreads>>>(
                logits4, logits, true_labels, loss, N, C, vec_cols);
        }
    } else {
        cross_entropy_warp_scalar_kernel<<<blocks, kThreads>>>(
            logits, true_labels, loss, N, C);
    }
}
