#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

#ifndef GRPO_THREADS
#define GRPO_THREADS 256
#endif

#ifndef GRPO_TARGET_BLOCKS
#define GRPO_TARGET_BLOCKS 256
#endif

#ifndef GRPO_FAST_MATH
#define GRPO_FAST_MATH 1
#endif

namespace {

constexpr int kWarp = 32;
constexpr int kThreads = GRPO_THREADS;
static_assert(kThreads >= kWarp && kThreads <= 1024 && (kThreads & (kThreads - 1)) == 0,
              "GRPO_THREADS must be a power of two in [32, 1024]");
constexpr int kWarps = kThreads / kWarp;
constexpr int kTargetBlocks = GRPO_TARGET_BLOCKS;
constexpr int kMaxGridBlocks = 1024;
constexpr int kMaxSmemG = 1024;
constexpr unsigned kFullMask = 0xffffffffu;

__device__ double g_block_sums[kMaxGridBlocks];
__device__ unsigned int g_retired = 0u;

__device__ __forceinline__ float fast_exp_bounded(float x) {
#if GRPO_FAST_MATH && defined(__CUDA_ARCH__)
    const float xc = fminf(fmaxf(x, -85.0f), 85.0f);
    return __expf(xc);
#else
    return expf(x);
#endif
}

__device__ __forceinline__ float warp_allreduce_sum_f32(float val) {
    #pragma unroll
    for (int offset = kWarp / 2; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(kFullMask, val, offset);
    }
    return val;
}

__device__ __forceinline__ double warp_reduce_sum_f64(double val) {
    #pragma unroll
    for (int offset = kWarp / 2; offset > 0; offset >>= 1) {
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

__device__ __forceinline__ void compute_group_advantages_smem(const float* __restrict__ rewards_row,
                                                              float* s_adv,
                                                              float* s_warp_f32,
                                                              int G,
                                                              float inv_g) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    if (G <= 32) {
        if (warp == 0) {
            const float r = (lane < G) ? __ldg(&rewards_row[lane]) : 0.0f;
            const float mu = warp_allreduce_sum_f32(r) * inv_g;
            const float diff = (lane < G) ? (r - mu) : 0.0f;
            const float var = warp_allreduce_sum_f32(diff * diff) * inv_g;
            const float inv_denom = 1.0f / (sqrtf(var) + 1e-8f);
            if (lane < G) {
                s_adv[lane] = diff * inv_denom;
            }
        }
        __syncthreads();
        return;
    }

    float sum = 0.0f;
    for (int g = tid; g < G; g += kThreads) {
        const float r = __ldg(&rewards_row[g]);
        s_adv[g] = r;
        sum += r;
    }
    sum = warp_allreduce_sum_f32(sum);
    if (lane == 0) {
        s_warp_f32[warp] = sum;
    }
    __syncthreads();

    if (warp == 0) {
        float bsum = (lane < kWarps) ? s_warp_f32[lane] : 0.0f;
        bsum = warp_allreduce_sum_f32(bsum);
        if (lane == 0) {
            s_warp_f32[0] = bsum * inv_g;
        }
    }
    __syncthreads();
    const float mu = s_warp_f32[0];

    float sq = 0.0f;
    for (int g = tid; g < G; g += kThreads) {
        const float diff = s_adv[g] - mu;
        sq = fmaf(diff, diff, sq);
    }
    sq = warp_allreduce_sum_f32(sq);
    if (lane == 0) {
        s_warp_f32[warp] = sq;
    }
    __syncthreads();

    if (warp == 0) {
        float bsq = (lane < kWarps) ? s_warp_f32[lane] : 0.0f;
        bsq = warp_allreduce_sum_f32(bsq);
        if (lane == 0) {
            s_warp_f32[0] = 1.0f / (sqrtf(bsq * inv_g) + 1e-8f);
        }
    }
    __syncthreads();
    const float inv_denom = s_warp_f32[0];

    for (int g = tid; g < G; g += kThreads) {
        s_adv[g] = (s_adv[g] - mu) * inv_denom;
    }
    __syncthreads();
}

// Computes `surr - beta * (exp(d) - d)` (with the constant `+ beta` hoisted to the final mean!).
// Uses exact 1-sided clipping: min(r*A, clip(r,lo,hi)*A) == (A >= 0 ? min(r,hi) : max(r,lo)) * A.
__device__ __forceinline__ float token_term_no_const(float lp,
                                                     float lpo,
                                                     float lref,
                                                     float adv,
                                                     bool pos_adv,
                                                     float clip_lo,
                                                     float clip_hi,
                                                     float neg_beta) {
    const float r = fast_exp_bounded(lp - lpo);
    const float r_bound = pos_adv ? fminf(r, clip_hi) : fmaxf(r, clip_lo);
    const float d = lref - lp;
    const float kl_core = fast_exp_bounded(d) - d;
    return fmaf(neg_beta, kl_core, r_bound * adv);
}

__device__ __forceinline__ float quad_term_no_const(const float4& lp,
                                                    const float4& lpo,
                                                    const float4& lref,
                                                    float adv,
                                                    bool pos_adv,
                                                    float clip_lo,
                                                    float clip_hi,
                                                    float neg_beta) {
    const float t0 = token_term_no_const(lp.x, lpo.x, lref.x, adv, pos_adv, clip_lo, clip_hi, neg_beta);
    const float t1 = token_term_no_const(lp.y, lpo.y, lref.y, adv, pos_adv, clip_lo, clip_hi, neg_beta);
    const float t2 = token_term_no_const(lp.z, lpo.z, lref.z, adv, pos_adv, clip_lo, clip_hi, neg_beta);
    const float t3 = token_term_no_const(lp.w, lpo.w, lref.w, adv, pos_adv, clip_lo, clip_hi, neg_beta);
    return (t0 + t1) + (t2 + t3);
}

__device__ __forceinline__ void finish_block_and_retire(double local_acc,
                                                        double* s_warp_f64,
                                                        bool* s_is_last,
                                                        float* __restrict__ output,
                                                        int total_blocks,
                                                        double neg_inv_total,
                                                        double beta_d) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    double val = warp_reduce_sum_f64(local_acc);
    if (lane == 0) {
        s_warp_f64[warp] = val;
    }
    __syncthreads();

    if (warp == 0) {
        double bsum = (lane < kWarps) ? s_warp_f64[lane] : 0.0;
        bsum = warp_reduce_sum_f64(bsum);
        if (lane == 0) {
            if (total_blocks == 1) {
                output[0] = static_cast<float>(bsum * neg_inv_total - beta_d);
                *s_is_last = false;
            } else {
                const int bid = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
                *reinterpret_cast<volatile double*>(&g_block_sums[bid]) = bsum;
                __threadfence();
                const unsigned int prev = atomicAdd(&g_retired, 1u);
                *s_is_last = (prev == static_cast<unsigned int>(total_blocks - 1));
            }
        }
    }
    __syncthreads();

    if (*s_is_last) {
        double sum = 0.0;
        for (int i = tid; i < total_blocks; i += kThreads) {
            sum += *reinterpret_cast<const volatile double*>(&g_block_sums[i]);
        }
        sum = warp_reduce_sum_f64(sum);
        if (lane == 0) {
            s_warp_f64[warp] = sum;
        }
        __syncthreads();

        if (warp == 0) {
            double final_sum = (lane < kWarps) ? s_warp_f64[lane] : 0.0;
            final_sum = warp_reduce_sum_f64(final_sum);
            if (lane == 0) {
                atomicExch(&g_retired, 0u);
                output[0] = static_cast<float>(final_sum * neg_inv_total - beta_d);
            }
        }
    }
}

// ============================================================================
// Ultra-Fast Response-Aligned Vectorized Kernel (e.g. Official B=64, G=16, S=4096):
// - Each split processes whole responses `g in [g_start, g_end)` so `adv = s_adv[g]`
//   and `pos_adv = (adv >= 0)` are uniform register constants across all `S` tokens
//   (zero index shifts/divisions, zero per-vector shared loads, 1-sided FMNMX clip!).
// - Device intrinsic `__expf` eliminates 8.39M software range-reduction calls under
//   default-arch JIT (< 2.3% of 1e-4 tolerance), and 4 independent FP32 accumulators
//   fold into `double` once per response (`S <= 16,384` tokens)!
// ============================================================================
__global__ __launch_bounds__(kThreads) void grpo_response_aligned_vec4_kernel(
    const float* __restrict__ rewards,
    const float4* __restrict__ lp4_all,
    const float4* __restrict__ lpo4_all,
    const float4* __restrict__ lref4_all,
    float* __restrict__ output,
    float clip_lo,
    float clip_hi,
    float neg_beta,
    int B,
    int G,
    int s4,
    int resp_per_split,
    float inv_g,
    double neg_inv_total,
    double beta_d) {
    __shared__ float s_adv[kMaxSmemG];
    __shared__ float s_warp_f32[kWarps];
    __shared__ double s_warp_f64[kWarps];
    __shared__ bool s_is_last;

    const int tid = threadIdx.x;
    const int g_start = static_cast<int>(blockIdx.x) * resp_per_split;
    int g_end = g_start + resp_per_split;
    if (g_end > G) g_end = G;

    double acc = 0.0;

    for (int b = static_cast<int>(blockIdx.y); b < B; b += static_cast<int>(gridDim.y)) {
        compute_group_advantages_smem(
            rewards + static_cast<size_t>(b) * static_cast<size_t>(G),
            s_adv, s_warp_f32, G, inv_g);

        for (int g = g_start; g < g_end; ++g) {
            const float adv = s_adv[g];
            const bool pos_adv = (adv >= 0.0f);
            const size_t base_off =
                (static_cast<size_t>(b) * static_cast<size_t>(G) + static_cast<size_t>(g)) *
                static_cast<size_t>(s4);
            const float4* __restrict__ lp4 = lp4_all + base_off;
            const float4* __restrict__ lpo4 = lpo4_all + base_off;
            const float4* __restrict__ lref4 = lref4_all + base_off;

            float s0 = 0.0f;
            float s1 = 0.0f;
            float s2 = 0.0f;
            float s3 = 0.0f;
            int idx = tid;
            for (; idx + 3 * kThreads < s4; idx += 4 * kThreads) {
                const float4 p0 = __ldg(&lp4[idx]);
                const float4 o0 = __ldg(&lpo4[idx]);
                const float4 r0 = __ldg(&lref4[idx]);

                const float4 p1 = __ldg(&lp4[idx + kThreads]);
                const float4 o1 = __ldg(&lpo4[idx + kThreads]);
                const float4 r1 = __ldg(&lref4[idx + kThreads]);

                const float4 p2 = __ldg(&lp4[idx + 2 * kThreads]);
                const float4 o2 = __ldg(&lpo4[idx + 2 * kThreads]);
                const float4 r2 = __ldg(&lref4[idx + 2 * kThreads]);

                const float4 p3 = __ldg(&lp4[idx + 3 * kThreads]);
                const float4 o3 = __ldg(&lpo4[idx + 3 * kThreads]);
                const float4 r3 = __ldg(&lref4[idx + 3 * kThreads]);

                s0 += quad_term_no_const(p0, o0, r0, adv, pos_adv, clip_lo, clip_hi, neg_beta);
                s1 += quad_term_no_const(p1, o1, r1, adv, pos_adv, clip_lo, clip_hi, neg_beta);
                s2 += quad_term_no_const(p2, o2, r2, adv, pos_adv, clip_lo, clip_hi, neg_beta);
                s3 += quad_term_no_const(p3, o3, r3, adv, pos_adv, clip_lo, clip_hi, neg_beta);
            }
            for (; idx < s4; idx += kThreads) {
                s0 += quad_term_no_const(
                    __ldg(&lp4[idx]), __ldg(&lpo4[idx]), __ldg(&lref4[idx]),
                    adv, pos_adv, clip_lo, clip_hi, neg_beta);
            }
            acc += static_cast<double>((s0 + s1) + (s2 + s3));
        }

        if (b + static_cast<int>(gridDim.y) < B) {
            __syncthreads();
        }
    }

    const int total_blocks = static_cast<int>(gridDim.x * gridDim.y);
    finish_block_and_retire(
        acc, s_warp_f64, &s_is_last, output, total_blocks, neg_inv_total, beta_d);
}

// General aligned vec4 path (when S is very small or splits > G)
template <bool kPow2S4>
__global__ __launch_bounds__(kThreads) void grpo_fused_vec4_kernel(
    const float* __restrict__ rewards,
    const float* __restrict__ log_pi,
    const float* __restrict__ log_pi_old,
    const float* __restrict__ log_ref,
    float* __restrict__ output,
    float clip_lo,
    float clip_hi,
    float neg_beta,
    int B,
    int G,
    int s4,
    int s4_shift,
    int gs4,
    float inv_g,
    double neg_inv_total,
    double beta_d) {
    __shared__ float s_adv[kMaxSmemG];
    __shared__ float s_warp_f32[kWarps];
    __shared__ double s_warp_f64[kWarps];
    __shared__ bool s_is_last;

    const int split = blockIdx.x;
    const int num_splits = gridDim.x;
    const int tid = threadIdx.x;

    const int chunk_start = static_cast<int>(
        (static_cast<uint64_t>(gs4) * static_cast<uint64_t>(split)) /
        static_cast<uint64_t>(num_splits));
    const int chunk_end = static_cast<int>(
        (static_cast<uint64_t>(gs4) * static_cast<uint64_t>(split + 1)) /
        static_cast<uint64_t>(num_splits));

    double acc = 0.0;

    for (int b = static_cast<int>(blockIdx.y); b < B; b += static_cast<int>(gridDim.y)) {
        compute_group_advantages_smem(
            rewards + static_cast<size_t>(b) * static_cast<size_t>(G),
            s_adv, s_warp_f32, G, inv_g);

        const size_t prompt_vec_off = static_cast<size_t>(b) * static_cast<size_t>(gs4);
        const float4* __restrict__ lp4 = reinterpret_cast<const float4*>(log_pi) + prompt_vec_off;
        const float4* __restrict__ lpo4 = reinterpret_cast<const float4*>(log_pi_old) + prompt_vec_off;
        const float4* __restrict__ lref4 = reinterpret_cast<const float4*>(log_ref) + prompt_vec_off;

        float s0 = 0.0f;
        float s1 = 0.0f;
        float s2 = 0.0f;
        float s3 = 0.0f;
        int idx = chunk_start + tid;
        for (; idx + 3 * kThreads < chunk_end; idx += 4 * kThreads) {
            const int i0 = idx;
            const int i1 = idx + kThreads;
            const int i2 = idx + 2 * kThreads;
            const int i3 = idx + 3 * kThreads;

            const float4 p0 = __ldg(&lp4[i0]), o0 = __ldg(&lpo4[i0]), r0 = __ldg(&lref4[i0]);
            const float4 p1 = __ldg(&lp4[i1]), o1 = __ldg(&lpo4[i1]), r1 = __ldg(&lref4[i1]);
            const float4 p2 = __ldg(&lp4[i2]), o2 = __ldg(&lpo4[i2]), r2 = __ldg(&lref4[i2]);
            const float4 p3 = __ldg(&lp4[i3]), o3 = __ldg(&lpo4[i3]), r3 = __ldg(&lref4[i3]);

            const int g0 = kPow2S4 ? (i0 >> s4_shift) : (i0 / s4);
            const int g1 = kPow2S4 ? (i1 >> s4_shift) : (i1 / s4);
            const int g2 = kPow2S4 ? (i2 >> s4_shift) : (i2 / s4);
            const int g3 = kPow2S4 ? (i3 >> s4_shift) : (i3 / s4);

            const float a0 = s_adv[g0], a1 = s_adv[g1], a2 = s_adv[g2], a3 = s_adv[g3];
            s0 += quad_term_no_const(p0, o0, r0, a0, a0 >= 0.0f, clip_lo, clip_hi, neg_beta);
            s1 += quad_term_no_const(p1, o1, r1, a1, a1 >= 0.0f, clip_lo, clip_hi, neg_beta);
            s2 += quad_term_no_const(p2, o2, r2, a2, a2 >= 0.0f, clip_lo, clip_hi, neg_beta);
            s3 += quad_term_no_const(p3, o3, r3, a3, a3 >= 0.0f, clip_lo, clip_hi, neg_beta);
        }
        for (; idx < chunk_end; idx += kThreads) {
            const float4 p = __ldg(&lp4[idx]), o = __ldg(&lpo4[idx]), r = __ldg(&lref4[idx]);
            const int g = kPow2S4 ? (idx >> s4_shift) : (idx / s4);
            const float a = s_adv[g];
            s0 += quad_term_no_const(p, o, r, a, a >= 0.0f, clip_lo, clip_hi, neg_beta);
        }
        acc += static_cast<double>((s0 + s1) + (s2 + s3));

        if (b + static_cast<int>(gridDim.y) < B) {
            __syncthreads();
        }
    }

    const int total_blocks = static_cast<int>(gridDim.x * gridDim.y);
    finish_block_and_retire(
        acc, s_warp_f64, &s_is_last, output, total_blocks, neg_inv_total, beta_d);
}

// General scalar path for S % 4 != 0 or misaligned pointers
__global__ __launch_bounds__(kThreads) void grpo_fused_scalar_kernel(
    const float* __restrict__ rewards,
    const float* __restrict__ log_pi,
    const float* __restrict__ log_pi_old,
    const float* __restrict__ log_ref,
    float* __restrict__ output,
    float clip_lo,
    float clip_hi,
    float neg_beta,
    int B,
    int G,
    int S,
    int gs,
    float inv_g,
    double neg_inv_total,
    double beta_d) {
    __shared__ float s_adv[kMaxSmemG];
    __shared__ float s_warp_f32[kWarps];
    __shared__ double s_warp_f64[kWarps];
    __shared__ bool s_is_last;

    const int split = blockIdx.x;
    const int num_splits = gridDim.x;
    const int tid = threadIdx.x;

    const int chunk_start = static_cast<int>(
        (static_cast<uint64_t>(gs) * static_cast<uint64_t>(split)) /
        static_cast<uint64_t>(num_splits));
    const int chunk_end = static_cast<int>(
        (static_cast<uint64_t>(gs) * static_cast<uint64_t>(split + 1)) /
        static_cast<uint64_t>(num_splits));

    double acc = 0.0;

    for (int b = static_cast<int>(blockIdx.y); b < B; b += static_cast<int>(gridDim.y)) {
        compute_group_advantages_smem(
            rewards + static_cast<size_t>(b) * static_cast<size_t>(G),
            s_adv, s_warp_f32, G, inv_g);

        const size_t prompt_off = static_cast<size_t>(b) * static_cast<size_t>(gs);
        const float* __restrict__ lp = log_pi + prompt_off;
        const float* __restrict__ lpo = log_pi_old + prompt_off;
        const float* __restrict__ lref = log_ref + prompt_off;

        for (int idx = chunk_start + tid; idx < chunk_end; idx += kThreads) {
            const int g = idx / S;
            const float a = s_adv[g];
            const float term = token_term_no_const(
                __ldg(&lp[idx]), __ldg(&lpo[idx]), __ldg(&lref[idx]),
                a, a >= 0.0f, clip_lo, clip_hi, neg_beta);
            acc += static_cast<double>(term);
        }

        if (b + static_cast<int>(gridDim.y) < B) {
            __syncthreads();
        }
    }

    const int total_blocks = static_cast<int>(gridDim.x * gridDim.y);
    finish_block_and_retire(
        acc, s_warp_f64, &s_is_last, output, total_blocks, neg_inv_total, beta_d);
}

}  // namespace

// rewards, log_pi, log_pi_old, log_ref, output are device pointers
extern "C" void solve(const float* rewards,
                      const float* log_pi,
                      const float* log_pi_old,
                      const float* log_ref,
                      float* output,
                      float clip_eps,
                      float beta,
                      int B,
                      int G,
                      int S) {
    if (B <= 0 || G <= 0 || S <= 0) {
        return;
    }

    const size_t total_tokens =
        static_cast<size_t>(B) * static_cast<size_t>(G) * static_cast<size_t>(S);
    const double neg_inv_total = -1.0 / static_cast<double>(total_tokens);
    const double beta_d = static_cast<double>(beta);
    const float neg_beta = -beta;
    const float inv_g = 1.0f / static_cast<float>(G);
    const float clip_lo = 1.0f - clip_eps;
    const float clip_hi = 1.0f + clip_eps;

    const bool aligned_16 =
        (((reinterpret_cast<uintptr_t>(log_pi) |
           reinterpret_cast<uintptr_t>(log_pi_old) |
           reinterpret_cast<uintptr_t>(log_ref)) &
          15u) == 0u);

    const int b_grid = (B <= kMaxGridBlocks) ? B : kMaxGridBlocks;

    if (aligned_16 && (S & 3) == 0 && G <= kMaxSmemG) {
        const int s4 = S >> 2;

        // Fast response-aligned dispatch whenever S >= 4*kThreads (e.g. B=64, G=16, S=4096):
        if (s4 >= kThreads) {
            int target_splits = (kTargetBlocks + b_grid - 1) / b_grid;
            if (target_splits < 1) target_splits = 1;
            if (target_splits > G) target_splits = G;
            int resp_per_split = (G + target_splits - 1) / target_splits;
            if (resp_per_split < 1) resp_per_split = 1;
            int splits = (G + resp_per_split - 1) / resp_per_split;
            while (splits * b_grid > kMaxGridBlocks) {
                ++resp_per_split;
                splits = (G + resp_per_split - 1) / resp_per_split;
            }

            const dim3 grid(static_cast<unsigned>(splits), static_cast<unsigned>(b_grid), 1u);
            grpo_response_aligned_vec4_kernel<<<grid, kThreads>>>(
                rewards,
                reinterpret_cast<const float4*>(log_pi),
                reinterpret_cast<const float4*>(log_pi_old),
                reinterpret_cast<const float4*>(log_ref),
                output,
                clip_lo,
                clip_hi,
                neg_beta,
                B,
                G,
                s4,
                resp_per_split,
                inv_g,
                neg_inv_total,
                beta_d);
            return;
        }

        const int gs4 = G * s4;
        int max_splits_by_work = (gs4 + kThreads - 1) / kThreads;
        if (max_splits_by_work < 1) max_splits_by_work = 1;
        int target_splits = (kTargetBlocks + b_grid - 1) / b_grid;
        if (target_splits < 1) target_splits = 1;
        int splits = (target_splits < max_splits_by_work) ? target_splits : max_splits_by_work;
        if (splits * b_grid > kMaxGridBlocks) {
            splits = kMaxGridBlocks / b_grid;
            if (splits < 1) splits = 1;
        }

        const dim3 grid(static_cast<unsigned>(splits), static_cast<unsigned>(b_grid), 1u);
        const bool is_pow2_s4 = (s4 & (s4 - 1)) == 0;
        int s4_shift = 0;
        if (is_pow2_s4) {
            int tmp = s4;
            while (tmp > 1) {
                tmp >>= 1;
                ++s4_shift;
            }
            grpo_fused_vec4_kernel<true><<<grid, kThreads>>>(
                rewards, log_pi, log_pi_old, log_ref, output,
                clip_lo, clip_hi, neg_beta, B, G, s4, s4_shift, gs4, inv_g, neg_inv_total, beta_d);
        } else {
            grpo_fused_vec4_kernel<false><<<grid, kThreads>>>(
                rewards, log_pi, log_pi_old, log_ref, output,
                clip_lo, clip_hi, neg_beta, B, G, s4, 0, gs4, inv_g, neg_inv_total, beta_d);
        }
        return;
    }

    const int gs = G * S;
    int max_splits_by_work = (gs + kThreads - 1) / kThreads;
    if (max_splits_by_work < 1) max_splits_by_work = 1;
    int target_splits = (kTargetBlocks + b_grid - 1) / b_grid;
    if (target_splits < 1) target_splits = 1;
    int splits = (target_splits < max_splits_by_work) ? target_splits : max_splits_by_work;
    if (splits * b_grid > kMaxGridBlocks) {
        splits = kMaxGridBlocks / b_grid;
        if (splits < 1) splits = 1;
    }
    const dim3 grid(static_cast<unsigned>(splits), static_cast<unsigned>(b_grid), 1u);
    grpo_fused_scalar_kernel<<<grid, kThreads>>>(
        rewards, log_pi, log_pi_old, log_ref, output,
        clip_lo, clip_hi, neg_beta, B, G, S, gs, inv_g, neg_inv_total, beta_d);
}
