#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {

// GN_MODE = 1 (default): Single-launch Hybrid Register (128 KiB) + Shared-Memory (32 KiB)
//                        + LIFO L1/L2 (<= 96 KiB) 1-CTA-per-group kernel for `group_elems <= 65,536`
//                        and `num_groups >= 160` (cuts DRAM traffic from 2R+1W = 201.3 MB to
//                        1R+1W = 134.2 MB on the official `8 x 512 x 64 x 64, G = 32` benchmark!).
// GN_MODE = 2:           Wave-balanced 2-kernel Split-Group (`GN_SPLITS = 5` -> 1,280 blocks =
//                        exact 32 blocks/SM on 40-SM T4) with `st.global.cs.v4.f32` + single `fmaf`.
#ifndef GN_MODE
#define GN_MODE 1
#endif

#ifndef GN_SPLITS
#define GN_SPLITS 5
#endif

#ifndef GN_THREADS
#define GN_THREADS 256
#endif

static_assert(GN_MODE == 1 || GN_MODE == 2, "GN_MODE must be 1 or 2");
static_assert(GN_SPLITS >= 1 && GN_SPLITS <= 32, "GN_SPLITS must be in [1, 32]");
static_assert(GN_THREADS == 128 || GN_THREADS == 256 || GN_THREADS == 512,
              "GN_THREADS must be 128, 256, or 512");

constexpr int kWarp = 32;
constexpr unsigned kFullMask = 0xffffffffu;
constexpr int kMaxChannels = 1024;
constexpr int kMaxSplitGroups = 4096;

// Static BSS partial buffer for Split-Group path (`num_groups < 160` or `group_elems > 65,536` or `GN_MODE == 2`)
__device__ double g_group_sum[kMaxSplitGroups * 32];
__device__ double g_group_sq[kMaxSplitGroups * 32];

__device__ __forceinline__ void store_cs_v4(float4* ptr, float4 val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(ptr), "f"(val.x), "f"(val.y), "f"(val.z), "f"(val.w)
                 : "memory");
#else
    *ptr = val;
#endif
}

__device__ __forceinline__ void store_cs_f32(float* ptr, float val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.global.cs.f32 [%0], %1;" : : "l"(ptr), "f"(val) : "memory");
#else
    *ptr = val;
#endif
}

__device__ __forceinline__ void warp_reduce_sum_sq_d(double& sum_d, double& sq_d) {
    #pragma unroll
    for (int offset = kWarp / 2; offset > 0; offset >>= 1) {
        const int s_hi = __shfl_down_sync(kFullMask, __double2hiint(sum_d), offset);
        const int s_lo = __shfl_down_sync(kFullMask, __double2loint(sum_d), offset);
        sum_d += __hiloint2double(s_hi, s_lo);

        const int q_hi = __shfl_down_sync(kFullMask, __double2hiint(sq_d), offset);
        const int q_lo = __shfl_down_sync(kFullMask, __double2loint(sq_d), offset);
        sq_d += __hiloint2double(q_hi, q_lo);
    }
}

template <int kThreads>
__device__ __forceinline__ void block_reduce_sum_sq_d(
    double sum_d,
    double sq_d,
    double* s_sum,
    double* s_sq,
    double& out_sum_d,
    double& out_sq_d) {
    constexpr int kWarps = kThreads / kWarp;
    const int lane = static_cast<int>(threadIdx.x) & (kWarp - 1);
    const int warp = static_cast<int>(threadIdx.x) >> 5;

    warp_reduce_sum_sq_d(sum_d, sq_d);
    if (lane == 0) {
        s_sum[warp] = sum_d;
        s_sq[warp] = sq_d;
    }
    __syncthreads();

    if (warp == 0) {
        double b_sum = (lane < kWarps) ? s_sum[lane] : 0.0;
        double b_sq = (lane < kWarps) ? s_sq[lane] : 0.0;
        warp_reduce_sum_sq_d(b_sum, b_sq);
        out_sum_d = b_sum;
        out_sq_d = b_sq;
    }
}

// ============================================================================
// Tier 1 (`group_elems <= 4,096`): True 1-pass shared-memory `float4` kernel
//   - Zero inner-loop FP64 instructions (4-way centered FP32 folded once to FP64).
//   - Hoists `s_scale[c] = gamma[c] * rstd` and `s_bias[c] = beta[c] - mean * s_scale[c]`
//     so every output element executes a SINGLE `fmaf(v, sc, bi)` + `st.global.cs.v4.f32`.
// ============================================================================
template <int kThreads>
__global__ __launch_bounds__(kThreads) void group_norm_small_1pass_vec4_kernel(
    const float4* __restrict__ X4,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float4* __restrict__ Y4,
    int C_per_group,
    int HW4,
    int G,
    int group_vecs,
    float eps) {
    constexpr int kWarps = kThreads / kWarp;
    __shared__ float4 s_x4[1024];
    __shared__ double s_sum[kWarps];
    __shared__ double s_sq[kWarps];
    __shared__ float s_scale[kMaxChannels];
    __shared__ float s_bias[kMaxChannels];

    const int ng = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int g = ng % G;
    const int c_base = g * C_per_group;
    const size_t base_vec = static_cast<size_t>(ng) * static_cast<size_t>(group_vecs);

    const float ref = __ldg(reinterpret_cast<const float*>(X4 + base_vec));
    float ds0 = 0.0f, ds1 = 0.0f, ds2 = 0.0f, ds3 = 0.0f;
    float dq0 = 0.0f, dq1 = 0.0f, dq2 = 0.0f, dq3 = 0.0f;

    for (int i = tid; i < group_vecs; i += kThreads) {
        const float4 v = __ldg(&X4[base_vec + i]);
        s_x4[i] = v;
        const float dx = v.x - ref;
        const float dy = v.y - ref;
        const float dz = v.z - ref;
        const float dw = v.w - ref;
        ds0 += dx; ds1 += dy; ds2 += dz; ds3 += dw;
        dq0 = fmaf(dx, dx, dq0);
        dq1 = fmaf(dy, dy, dq1);
        dq2 = fmaf(dz, dz, dq2);
        dq3 = fmaf(dw, dw, dq3);
    }

    const double dsum_d = static_cast<double>((ds0 + ds1) + (ds2 + ds3));
    const double dsq_d = static_cast<double>((dq0 + dq1) + (dq2 + dq3));

    double total_dsum_d = 0.0;
    double total_dsq_d = 0.0;
    block_reduce_sum_sq_d<kThreads>(dsum_d, dsq_d, s_sum, s_sq, total_dsum_d, total_dsq_d);

    if (tid == 0) {
        const double inv_n = 1.0 / static_cast<double>(group_vecs * 4);
        const double shift_mean = total_dsum_d * inv_n;
        double var_d = total_dsq_d * inv_n - shift_mean * shift_mean;
        if (var_d < 0.0) var_d = 0.0;
        s_sum[0] = static_cast<double>(ref) + shift_mean;
        s_sq[0] = static_cast<double>(rsqrtf(static_cast<float>(var_d) + eps));
    }
    __syncthreads();

    const double mean_d = s_sum[0];
    const double rstd_d = s_sq[0];
    const float mean_f = static_cast<float>(mean_d);
    const bool fuse_bias = (fabsf(mean_f) * static_cast<float>(rstd_d) <= 4.0f);

    for (int c_sub = tid; c_sub < C_per_group; c_sub += kThreads) {
        const double sc_d = static_cast<double>(__ldg(&gamma[c_base + c_sub])) * rstd_d;
        const double bt_d = static_cast<double>(__ldg(&beta[c_base + c_sub]));
        s_scale[c_sub] = static_cast<float>(sc_d);
        s_bias[c_sub] = static_cast<float>(
            fuse_bias ? (bt_d - static_cast<double>(mean_f) * sc_d) : bt_d);
    }
    __syncthreads();

    const bool pow2_hw4 = (HW4 & (HW4 - 1)) == 0;
    const int hw4_shift = pow2_hw4 ? (__ffs(HW4) - 1) : 0;
    const float sub_mean = fuse_bias ? 0.0f : mean_f;

    for (int i = tid; i < group_vecs; i += kThreads) {
        const int c_sub = pow2_hw4 ? (i >> hw4_shift) : (i / HW4);
        const float sc = s_scale[c_sub];
        const float bi = s_bias[c_sub];
        const float4 v = s_x4[i];
        store_cs_v4(&Y4[base_vec + i],
                    make_float4(fmaf(v.x - sub_mean, sc, bi),
                                fmaf(v.y - sub_mean, sc, bi),
                                fmaf(v.z - sub_mean, sc, bi),
                                fmaf(v.w - sub_mean, sc, bi)));
    }
}

// ============================================================================
// Tier 2 (`4,096 < group_elems <= 65,536 && num_groups >= 160` — Official Perf
// Shape `N = 8, C = 512, H = 64, W = 64, G = 32` -> `256` groups x `256 KiB`!):
//   - Single-launch 1-CTA-per-group (`512` threads, `40.25 KiB` smem -> 1 block/SM):
//       * Tier R: `16` `float4`s/thread = `8,192` `float4`s (`128 KiB`) in registers!
//       * Tier S: `4`  `float4`s/thread = `2,048` `float4`s (`32 KiB`) in shared memory!
//       * Tier L2: remaining `<= 6,144` `float4`s (`<= 96 KiB`/SM -> `3.75 MiB <= 4 MiB` T4 L2)
//         read LAST before reduction and re-read FIRST after reduction (LIFO L1/L2 hit!),
//         cutting GDDR6 DRAM traffic from `2R + 1W = 201.3 MB` down to `1R + 1W = 134.2 MB`!
//   - Zero inner-loop FP64 ops + hoisted `b_c = beta[c] - mean * a_c` (1 `fmaf`/elem) +
//     `st.global.cs.v4.f32` cache-streaming stores so `Y` never evicts `X` from L1/L2!
// ============================================================================
template <bool kPow2HW4>
__global__ __launch_bounds__(512) void group_norm_hybrid_64k_vec4_kernel(
    const float4* __restrict__ X4,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float4* __restrict__ Y4,
    int C_per_group,
    int HW4,
    int hw4_shift,
    int G,
    int group_vecs,
    float eps) {
    constexpr int kHybridThreads = 512;
    constexpr int kWarps = kHybridThreads / kWarp;
    constexpr int kRegVecs = 16;                                // 8,192 float4s = 128 KiB
    constexpr int kRegSpan = kRegVecs * kHybridThreads;         // 8,192
    constexpr int kSmemSpan = 2048;                             // 2,048 float4s = 32 KiB
    constexpr int kOnChipSpan = kRegSpan + kSmemSpan;           // 10,240 float4s = 160 KiB

    __shared__ float4 s_x4[kSmemSpan];
    __shared__ double s_sum[kWarps];
    __shared__ double s_sq[kWarps];
    __shared__ float s_scale[kMaxChannels];
    __shared__ float s_bias[kMaxChannels];

    const int ng = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int c_base = (ng % G) * C_per_group;
    const size_t base_vec = static_cast<size_t>(ng) * static_cast<size_t>(group_vecs);

    float4 v_reg[kRegVecs];
    const float ref = __ldg(reinterpret_cast<const float*>(X4 + base_vec));
    float ds0 = 0.0f, ds1 = 0.0f, ds2 = 0.0f, ds3 = 0.0f;
    float dq0 = 0.0f, dq1 = 0.0f, dq2 = 0.0f, dq3 = 0.0f;

    // 1. Load Tier R (`0 .. 8,191`) into registers
    if (group_vecs >= kRegSpan) {
        #pragma unroll
        for (int r = 0; r < kRegVecs; ++r) {
            v_reg[r] = __ldg(&X4[base_vec + r * kHybridThreads + tid]);
        }
        #pragma unroll
        for (int r = 0; r < kRegVecs; ++r) {
            const float dx = v_reg[r].x - ref;
            const float dy = v_reg[r].y - ref;
            const float dz = v_reg[r].z - ref;
            const float dw = v_reg[r].w - ref;
            ds0 += dx; ds1 += dy; ds2 += dz; ds3 += dw;
            dq0 = fmaf(dx, dx, dq0);
            dq1 = fmaf(dy, dy, dq1);
            dq2 = fmaf(dz, dz, dq2);
            dq3 = fmaf(dw, dw, dq3);
        }
    } else {
        #pragma unroll
        for (int r = 0; r < kRegVecs; ++r) {
            const int i = r * kHybridThreads + tid;
            if (i < group_vecs) {
                const float4 v = __ldg(&X4[base_vec + i]);
                v_reg[r] = v;
                const float dx = v.x - ref;
                const float dy = v.y - ref;
                const float dz = v.z - ref;
                const float dw = v.w - ref;
                ds0 += dx; ds1 += dy; ds2 += dz; ds3 += dw;
                dq0 = fmaf(dx, dx, dq0);
                dq1 = fmaf(dy, dy, dq1);
                dq2 = fmaf(dz, dz, dq2);
                dq3 = fmaf(dw, dw, dq3);
            } else {
                v_reg[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
    }

    // 2. Load Tier S (`8,192 .. 10,239`) into shared memory
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int s_idx = s * kHybridThreads + tid;
        const int i = kRegSpan + s_idx;
        if (i < group_vecs) {
            const float4 v = __ldg(&X4[base_vec + i]);
            s_x4[s_idx] = v;
            const float dx = v.x - ref;
            const float dy = v.y - ref;
            const float dz = v.z - ref;
            const float dw = v.w - ref;
            ds0 += dx; ds1 += dy; ds2 += dz; ds3 += dw;
            dq0 = fmaf(dx, dx, dq0);
            dq1 = fmaf(dy, dy, dq1);
            dq2 = fmaf(dz, dz, dq2);
            dq3 = fmaf(dw, dw, dq3);
        }
    }

    // 3. Stream Tier L2 (`10,240 .. group_vecs - 1`) LAST so it stays hot in L1/L2!
    for (int i = kOnChipSpan + tid; i < group_vecs; i += kHybridThreads) {
        const float4 v = __ldg(&X4[base_vec + i]);
        const float dx = v.x - ref;
        const float dy = v.y - ref;
        const float dz = v.z - ref;
        const float dw = v.w - ref;
        ds0 += dx; ds1 += dy; ds2 += dz; ds3 += dw;
        dq0 = fmaf(dx, dx, dq0);
        dq1 = fmaf(dy, dy, dq1);
        dq2 = fmaf(dz, dz, dq2);
        dq3 = fmaf(dw, dw, dq3);
    }

    // 4. Translation-invariant FP64 fold (`Var(X) = Var(X - ref)`, zero `ref^2` cancellation!)
    const double dsum_d = static_cast<double>((ds0 + ds1) + (ds2 + ds3));
    const double dsq_d = static_cast<double>((dq0 + dq1) + (dq2 + dq3));

    double total_dsum_d = 0.0;
    double total_dsq_d = 0.0;
    block_reduce_sum_sq_d<kHybridThreads>(dsum_d, dsq_d, s_sum, s_sq, total_dsum_d, total_dsq_d);

    if (tid == 0) {
        const double inv_n = 1.0 / static_cast<double>(group_vecs * 4);
        const double shift_mean = total_dsum_d * inv_n;
        double var_d = total_dsq_d * inv_n - shift_mean * shift_mean;
        if (var_d < 0.0) var_d = 0.0;
        s_sum[0] = static_cast<double>(ref) + shift_mean;
        s_sq[0] = static_cast<double>(rsqrtf(static_cast<float>(var_d) + eps));
    }
    __syncthreads();

    const double mean_d = s_sum[0];
    const double rstd_d = s_sq[0];
    const float mean_f = static_cast<float>(mean_d);
    const bool fuse_bias = (fabsf(mean_f) * static_cast<float>(rstd_d) <= 4.0f);

    for (int c_sub = tid; c_sub < C_per_group; c_sub += kHybridThreads) {
        const double sc_d = static_cast<double>(__ldg(&gamma[c_base + c_sub])) * rstd_d;
        const double bt_d = static_cast<double>(__ldg(&beta[c_base + c_sub]));
        s_scale[c_sub] = static_cast<float>(sc_d);
        s_bias[c_sub] = static_cast<float>(
            fuse_bias ? (bt_d - static_cast<double>(mean_f) * sc_d) : bt_d);
    }
    __syncthreads();

    // 5. LIFO Writeback: consume Tier L2 FIRST while hot in L1/L2, then Tier R, then Tier S!
    if (fuse_bias) {
        for (int i = kOnChipSpan + tid; i < group_vecs; i += kHybridThreads) {
            const float4 v = __ldg(&X4[base_vec + i]);
            const int c_sub = kPow2HW4 ? (i >> hw4_shift) : (i / HW4);
            const float sc = s_scale[c_sub];
            const float bi = s_bias[c_sub];
            store_cs_v4(&Y4[base_vec + i],
                        make_float4(fmaf(v.x, sc, bi), fmaf(v.y, sc, bi),
                                    fmaf(v.z, sc, bi), fmaf(v.w, sc, bi)));
        }

        if (group_vecs >= kRegSpan) {
            #pragma unroll
            for (int r = 0; r < kRegVecs; ++r) {
                const int i = r * kHybridThreads + tid;
                const int c_sub = kPow2HW4 ? (i >> hw4_shift) : (i / HW4);
                const float sc = s_scale[c_sub];
                const float bi = s_bias[c_sub];
                store_cs_v4(&Y4[base_vec + i],
                            make_float4(fmaf(v_reg[r].x, sc, bi), fmaf(v_reg[r].y, sc, bi),
                                        fmaf(v_reg[r].z, sc, bi), fmaf(v_reg[r].w, sc, bi)));
            }
        } else {
            #pragma unroll
            for (int r = 0; r < kRegVecs; ++r) {
                const int i = r * kHybridThreads + tid;
                if (i < group_vecs) {
                    const int c_sub = kPow2HW4 ? (i >> hw4_shift) : (i / HW4);
                    const float sc = s_scale[c_sub];
                    const float bi = s_bias[c_sub];
                    store_cs_v4(&Y4[base_vec + i],
                                make_float4(fmaf(v_reg[r].x, sc, bi), fmaf(v_reg[r].y, sc, bi),
                                            fmaf(v_reg[r].z, sc, bi), fmaf(v_reg[r].w, sc, bi)));
                }
            }
        }

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int s_idx = s * kHybridThreads + tid;
            const int i = kRegSpan + s_idx;
            if (i < group_vecs) {
                const float4 v = s_x4[s_idx];
                const int c_sub = kPow2HW4 ? (i >> hw4_shift) : (i / HW4);
                const float sc = s_scale[c_sub];
                const float bi = s_bias[c_sub];
                store_cs_v4(&Y4[base_vec + i],
                            make_float4(fmaf(v.x, sc, bi), fmaf(v.y, sc, bi),
                                        fmaf(v.z, sc, bi), fmaf(v.w, sc, bi)));
            }
        }
    } else {
        for (int i = kOnChipSpan + tid; i < group_vecs; i += kHybridThreads) {
            const float4 v = __ldg(&X4[base_vec + i]);
            const int c_sub = kPow2HW4 ? (i >> hw4_shift) : (i / HW4);
            const float sc = s_scale[c_sub];
            const float bi = s_bias[c_sub];
            store_cs_v4(&Y4[base_vec + i],
                        make_float4(fmaf(v.x - mean_f, sc, bi), fmaf(v.y - mean_f, sc, bi),
                                    fmaf(v.z - mean_f, sc, bi), fmaf(v.w - mean_f, sc, bi)));
        }

        #pragma unroll
        for (int r = 0; r < kRegVecs; ++r) {
            const int i = r * kHybridThreads + tid;
            if (i < group_vecs) {
                const int c_sub = kPow2HW4 ? (i >> hw4_shift) : (i / HW4);
                const float sc = s_scale[c_sub];
                const float bi = s_bias[c_sub];
                store_cs_v4(&Y4[base_vec + i],
                            make_float4(fmaf(v_reg[r].x - mean_f, sc, bi), fmaf(v_reg[r].y - mean_f, sc, bi),
                                        fmaf(v_reg[r].z - mean_f, sc, bi), fmaf(v_reg[r].w - mean_f, sc, bi)));
            }
        }

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int s_idx = s * kHybridThreads + tid;
            const int i = kRegSpan + s_idx;
            if (i < group_vecs) {
                const float4 v = s_x4[s_idx];
                const int c_sub = kPow2HW4 ? (i >> hw4_shift) : (i / HW4);
                const float sc = s_scale[c_sub];
                const float bi = s_bias[c_sub];
                store_cs_v4(&Y4[base_vec + i],
                            make_float4(fmaf(v.x - mean_f, sc, bi), fmaf(v.y - mean_f, sc, bi),
                                        fmaf(v.z - mean_f, sc, bi), fmaf(v.w - mean_f, sc, bi)));
            }
        }
    }
}

// ============================================================================
// Tier 3 (Huge groups `group_elems > 65,536`, few groups `num_groups < 160` such
// as `G = 1` LayerNorm-like, or `GN_MODE == 2`):
//   Wave-balanced Split-Group `float4` 2-kernel path with pure-FP32 inner loop,
//   hoisted `b_c = beta[c] - mean * a_c` (1 `fmaf`), and `st.global.cs.v4.f32`.
// ============================================================================
template <int kThreads, int kSplits>
__global__ __launch_bounds__(kThreads) void group_norm_stats_split_vec4_kernel(
    const float4* __restrict__ X4,
    int group_vecs) {
    constexpr int kWarps = kThreads / kWarp;
    __shared__ double s_sum[kWarps];
    __shared__ double s_sq[kWarps];

    const int split_id = static_cast<int>(blockIdx.x);
    const int ng = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);

    const int vecs_per_split = (group_vecs + kSplits - 1) / kSplits;
    const int start_vec = split_id * vecs_per_split;
    int end_vec = start_vec + vecs_per_split;
    if (end_vec > group_vecs) end_vec = group_vecs;

    const size_t base_vec = static_cast<size_t>(ng) * static_cast<size_t>(group_vecs);
    const float ref = __ldg(reinterpret_cast<const float*>(X4 + base_vec));

    double dsum_acc_d = 0.0;
    double dsq_acc_d = 0.0;

    int idx = start_vec + tid;
    const int stride = kThreads;

    // Fold 16 float4s (`64` floats!) centered around group-uniform `ref` before 1 FP64 update!
    const int unroll16_end = end_vec - 15 * stride;
    for (; idx < unroll16_end; idx += 16 * stride) {
        float ds0 = 0.0f, ds1 = 0.0f, ds2 = 0.0f, ds3 = 0.0f;
        float dq0 = 0.0f, dq1 = 0.0f, dq2 = 0.0f, dq3 = 0.0f;

        #pragma unroll
        for (int u = 0; u < 16; ++u) {
            const float4 vu = __ldg(&X4[base_vec + idx + u * stride]);
            const float dx = vu.x - ref;
            const float dy = vu.y - ref;
            const float dz = vu.z - ref;
            const float dw = vu.w - ref;
            ds0 += dx; ds1 += dy; ds2 += dz; ds3 += dw;
            dq0 = fmaf(dx, dx, dq0);
            dq1 = fmaf(dy, dy, dq1);
            dq2 = fmaf(dz, dz, dq2);
            dq3 = fmaf(dw, dw, dq3);
        }

        dsum_acc_d += static_cast<double>((ds0 + ds1) + (ds2 + ds3));
        dsq_acc_d += static_cast<double>((dq0 + dq1) + (dq2 + dq3));
    }

    if (idx < end_vec) {
        float ds0 = 0.0f, ds1 = 0.0f, ds2 = 0.0f, ds3 = 0.0f;
        float dq0 = 0.0f, dq1 = 0.0f, dq2 = 0.0f, dq3 = 0.0f;

        for (; idx < end_vec; idx += stride) {
            const float4 v = __ldg(&X4[base_vec + idx]);
            const float dx = v.x - ref;
            const float dy = v.y - ref;
            const float dz = v.z - ref;
            const float dw = v.w - ref;
            ds0 += dx; ds1 += dy; ds2 += dz; ds3 += dw;
            dq0 = fmaf(dx, dx, dq0);
            dq1 = fmaf(dy, dy, dq1);
            dq2 = fmaf(dz, dz, dq2);
            dq3 = fmaf(dw, dw, dq3);
        }
        dsum_acc_d += static_cast<double>((ds0 + ds1) + (ds2 + ds3));
        dsq_acc_d += static_cast<double>((dq0 + dq1) + (dq2 + dq3));
    }

    double block_sum_d = 0.0;
    double block_sq_d = 0.0;
    block_reduce_sum_sq_d<kThreads>(dsum_acc_d, dsq_acc_d, s_sum, s_sq, block_sum_d, block_sq_d);

    if (tid == 0) {
        const int slot = ng * kSplits + split_id;
        g_group_sum[slot] = block_sum_d;
        g_group_sq[slot] = block_sq_d;
    }
}

template <int kThreads, int kSplits, bool kPow2HW4>
__global__ __launch_bounds__(kThreads) void group_norm_apply_split_vec4_kernel(
    const float4* __restrict__ X4,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float4* __restrict__ Y4,
    int C_per_group,
    int HW4,
    int hw4_shift,
    int G,
    int group_vecs,
    float eps) {
    __shared__ double s_mean_rstd[2];
    __shared__ float s_scale[kMaxChannels];
    __shared__ float s_bias[kMaxChannels];

    const int split_id = static_cast<int>(blockIdx.x);
    const int ng = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const size_t base_vec = static_cast<size_t>(ng) * static_cast<size_t>(group_vecs);

    if (tid < kWarp) {
        double p_dsum = (tid < kSplits) ? g_group_sum[ng * kSplits + tid] : 0.0;
        double p_dsq = (tid < kSplits) ? g_group_sq[ng * kSplits + tid] : 0.0;
        warp_reduce_sum_sq_d(p_dsum, p_dsq);
        if (tid == 0) {
            const double ref_d = static_cast<double>(__ldg(reinterpret_cast<const float*>(X4 + base_vec)));
            const double inv_n = 1.0 / static_cast<double>(group_vecs * 4);
            const double shift_mean = p_dsum * inv_n;
            double var_d = p_dsq * inv_n - shift_mean * shift_mean;
            if (var_d < 0.0) var_d = 0.0;
            s_mean_rstd[0] = ref_d + shift_mean;
            s_mean_rstd[1] = static_cast<double>(rsqrtf(static_cast<float>(var_d) + eps));
        }
    }
    __syncthreads();

    const double mean_d = s_mean_rstd[0];
    const double rstd_d = s_mean_rstd[1];
    const float mean_f = static_cast<float>(mean_d);
    const bool fuse_bias = (fabsf(mean_f) * static_cast<float>(rstd_d) <= 4.0f);
    const int c_base = (ng % G) * C_per_group;

    for (int c_sub = tid; c_sub < C_per_group; c_sub += kThreads) {
        const double sc_d = static_cast<double>(__ldg(&gamma[c_base + c_sub])) * rstd_d;
        const double bt_d = static_cast<double>(__ldg(&beta[c_base + c_sub]));
        s_scale[c_sub] = static_cast<float>(sc_d);
        s_bias[c_sub] = static_cast<float>(
            fuse_bias ? (bt_d - static_cast<double>(mean_f) * sc_d) : bt_d);
    }
    __syncthreads();

    const int vecs_per_split = (group_vecs + kSplits - 1) / kSplits;
    const int start_vec = split_id * vecs_per_split;
    int end_vec = start_vec + vecs_per_split;
    if (end_vec > group_vecs) end_vec = group_vecs;

    int idx = start_vec + tid;
    const int stride = kThreads;
    const int unroll4_end = end_vec - 3 * stride;
    if (fuse_bias) {
        for (; idx < unroll4_end; idx += 4 * stride) {
            const int i0 = idx;
            const int i1 = idx + stride;
            const int i2 = idx + 2 * stride;
            const int i3 = idx + 3 * stride;

            const float4 v0 = __ldg(&X4[base_vec + i0]);
            const float4 v1 = __ldg(&X4[base_vec + i1]);
            const float4 v2 = __ldg(&X4[base_vec + i2]);
            const float4 v3 = __ldg(&X4[base_vec + i3]);

            const int c0 = kPow2HW4 ? (i0 >> hw4_shift) : (i0 / HW4);
            const int c1 = kPow2HW4 ? (i1 >> hw4_shift) : (i1 / HW4);
            const int c2 = kPow2HW4 ? (i2 >> hw4_shift) : (i2 / HW4);
            const int c3 = kPow2HW4 ? (i3 >> hw4_shift) : (i3 / HW4);

            const float sc0 = s_scale[c0], bi0 = s_bias[c0];
            const float sc1 = s_scale[c1], bi1 = s_bias[c1];
            const float sc2 = s_scale[c2], bi2 = s_bias[c2];
            const float sc3 = s_scale[c3], bi3 = s_bias[c3];

            store_cs_v4(&Y4[base_vec + i0],
                        make_float4(fmaf(v0.x, sc0, bi0), fmaf(v0.y, sc0, bi0),
                                    fmaf(v0.z, sc0, bi0), fmaf(v0.w, sc0, bi0)));
            store_cs_v4(&Y4[base_vec + i1],
                        make_float4(fmaf(v1.x, sc1, bi1), fmaf(v1.y, sc1, bi1),
                                    fmaf(v1.z, sc1, bi1), fmaf(v1.w, sc1, bi1)));
            store_cs_v4(&Y4[base_vec + i2],
                        make_float4(fmaf(v2.x, sc2, bi2), fmaf(v2.y, sc2, bi2),
                                    fmaf(v2.z, sc2, bi2), fmaf(v2.w, sc2, bi2)));
            store_cs_v4(&Y4[base_vec + i3],
                        make_float4(fmaf(v3.x, sc3, bi3), fmaf(v3.y, sc3, bi3),
                                    fmaf(v3.z, sc3, bi3), fmaf(v3.w, sc3, bi3)));
        }

        for (; idx < end_vec; idx += stride) {
            const int c_sub = kPow2HW4 ? (idx >> hw4_shift) : (idx / HW4);
            const float sc = s_scale[c_sub];
            const float bi = s_bias[c_sub];
            const float4 v = __ldg(&X4[base_vec + idx]);
            store_cs_v4(&Y4[base_vec + idx],
                        make_float4(fmaf(v.x, sc, bi), fmaf(v.y, sc, bi),
                                    fmaf(v.z, sc, bi), fmaf(v.w, sc, bi)));
        }
    } else {
        for (; idx < end_vec; idx += stride) {
            const int c_sub = kPow2HW4 ? (idx >> hw4_shift) : (idx / HW4);
            const float sc = s_scale[c_sub];
            const float bi = s_bias[c_sub];
            const float4 v = __ldg(&X4[base_vec + idx]);
            store_cs_v4(&Y4[base_vec + idx],
                        make_float4(fmaf(v.x - mean_f, sc, bi), fmaf(v.y - mean_f, sc, bi),
                                    fmaf(v.z - mean_f, sc, bi), fmaf(v.w - mean_f, sc, bi)));
        }
    }
}

// General fallback supporting arbitrary `HW` (`HW % 4 != 0`, `HW = 1`) and misaligned pointers.
template <int kThreads>
__global__ __launch_bounds__(kThreads) void group_norm_general_kernel(
    const float* __restrict__ X,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ Y,
    int C_per_group,
    int HW,
    int G,
    int group_elems,
    float eps) {
    constexpr int kWarps = kThreads / kWarp;
    __shared__ float s_buf[4096];
    __shared__ double s_sum[kWarps];
    __shared__ double s_sq[kWarps];
    __shared__ float s_scale[kMaxChannels];
    __shared__ float s_bias[kMaxChannels];

    const int ng = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int g = ng % G;
    const int c_base = g * C_per_group;

    const size_t base_offset = static_cast<size_t>(ng) * static_cast<size_t>(group_elems);
    const float* __restrict__ x_grp = X + base_offset;
    float* __restrict__ y_grp = Y + base_offset;

    const bool cache_in_smem = (group_elems <= 4096);
    double sum_d = 0.0;
    double sq_d = 0.0;

    if (cache_in_smem) {
        for (int idx = tid; idx < group_elems; idx += kThreads) {
            const float v = __ldg(&x_grp[idx]);
            s_buf[idx] = v;
            const double vd = static_cast<double>(v);
            sum_d += vd;
            sq_d += vd * vd;
        }
    } else {
        for (int idx = tid; idx < group_elems; idx += kThreads) {
            const float v = __ldg(&x_grp[idx]);
            const double vd = static_cast<double>(v);
            sum_d += vd;
            sq_d += vd * vd;
        }
    }

    double total_sum_d = 0.0;
    double total_sq_d = 0.0;
    block_reduce_sum_sq_d<kThreads>(sum_d, sq_d, s_sum, s_sq, total_sum_d, total_sq_d);

    if (tid == 0) {
        const double inv_n = 1.0 / static_cast<double>(group_elems);
        const double mean_d = total_sum_d * inv_n;
        double var_d = total_sq_d * inv_n - mean_d * mean_d;
        if (var_d < 0.0) var_d = 0.0;
        s_sum[0] = mean_d;
        s_sq[0] = static_cast<double>(rsqrtf(static_cast<float>(var_d) + eps));
    }
    __syncthreads();

    const double mean_d = s_sum[0];
    const double rstd_d = s_sq[0];

    if (C_per_group <= kMaxChannels) {
        const float mean_f = static_cast<float>(mean_d);
        const bool fuse_bias = (fabsf(mean_f) * static_cast<float>(rstd_d) <= 4.0f);
        for (int c_sub = tid; c_sub < C_per_group; c_sub += kThreads) {
            const double sc_d = static_cast<double>(__ldg(&gamma[c_base + c_sub])) * rstd_d;
            const double bt_d = static_cast<double>(__ldg(&beta[c_base + c_sub]));
            s_scale[c_sub] = static_cast<float>(sc_d);
            s_bias[c_sub] = static_cast<float>(
                fuse_bias ? (bt_d - static_cast<double>(mean_f) * sc_d) : bt_d);
        }
        __syncthreads();

        const float sub_mean = fuse_bias ? 0.0f : mean_f;
        if (cache_in_smem) {
            for (int idx = tid; idx < group_elems; idx += kThreads) {
                const int c_sub = idx / HW;
                store_cs_f32(&y_grp[idx], fmaf(s_buf[idx] - sub_mean, s_scale[c_sub], s_bias[c_sub]));
            }
        } else {
            for (int idx = tid; idx < group_elems; idx += kThreads) {
                const int c_sub = idx / HW;
                store_cs_f32(&y_grp[idx], fmaf(__ldg(&x_grp[idx]) - sub_mean, s_scale[c_sub], s_bias[c_sub]));
            }
        }
    } else {
        const float mean = static_cast<float>(mean_d);
        const float rstd = static_cast<float>(rstd_d);
        for (int idx = tid; idx < group_elems; idx += kThreads) {
            const int c = c_base + (idx / HW);
            const float gm = __ldg(&gamma[c]);
            const float bt = __ldg(&beta[c]);
            const float v = cache_in_smem ? s_buf[idx] : __ldg(&x_grp[idx]);
            store_cs_f32(&y_grp[idx], fmaf((v - mean) * rstd, gm, bt));
        }
    }
}

inline bool is_aligned_16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

inline int host_ctz_pos(int x) {
    int s = 0;
    while ((x & 1) == 0) {
        x >>= 1;
        ++s;
    }
    return s;
}

}  // namespace

// X, gamma, beta, Y are device pointers
extern "C" void solve(const float* X, const float* gamma, const float* beta, float* Y, int N, int C,
                      int H, int W, int G, float eps) {
    if (N <= 0 || C <= 0 || H <= 0 || W <= 0 || G <= 0) {
        return;
    }

    const int num_groups = N * G;
    const int C_per_group = C / G;
    const int HW = H * W;
    const int group_elems = C_per_group * HW;

    const bool vec4_ok = ((HW & 3) == 0) &&
                         (C_per_group <= kMaxChannels) &&
                         is_aligned_16(X) &&
                         is_aligned_16(Y);

    if (vec4_ok) {
        const float4* X4 = reinterpret_cast<const float4*>(X);
        float4* Y4 = reinterpret_cast<float4*>(Y);
        const int HW4 = HW >> 2;
        const int group_vecs = group_elems >> 2;
        const bool pow2_hw4 = (HW4 & (HW4 - 1)) == 0;
        const int shift = pow2_hw4 ? host_ctz_pos(HW4) : 0;

        if (group_elems <= 4096) {
            group_norm_small_1pass_vec4_kernel<GN_THREADS>
                <<<static_cast<unsigned int>(num_groups), GN_THREADS>>>(
                    X4, gamma, beta, Y4, C_per_group, HW4, G, group_vecs, eps);
            return;
        }

        if (GN_MODE == 1 && group_elems <= 65536 && num_groups >= 160) {
            if (pow2_hw4) {
                group_norm_hybrid_64k_vec4_kernel<true>
                    <<<static_cast<unsigned int>(num_groups), 512>>>(
                        X4, gamma, beta, Y4, C_per_group, HW4, shift, G, group_vecs, eps);
            } else {
                group_norm_hybrid_64k_vec4_kernel<false>
                    <<<static_cast<unsigned int>(num_groups), 512>>>(
                        X4, gamma, beta, Y4, C_per_group, HW4, 0, G, group_vecs, eps);
            }
            return;
        }

        if (num_groups <= kMaxSplitGroups) {
            const dim3 grid(static_cast<unsigned int>(GN_SPLITS),
                            static_cast<unsigned int>(num_groups));
            group_norm_stats_split_vec4_kernel<GN_THREADS, GN_SPLITS><<<grid, GN_THREADS>>>(
                X4, group_vecs);
            if (pow2_hw4) {
                group_norm_apply_split_vec4_kernel<GN_THREADS, GN_SPLITS, true>
                    <<<grid, GN_THREADS>>>(
                        X4, gamma, beta, Y4, C_per_group, HW4, shift, G, group_vecs, eps);
            } else {
                group_norm_apply_split_vec4_kernel<GN_THREADS, GN_SPLITS, false>
                    <<<grid, GN_THREADS>>>(
                        X4, gamma, beta, Y4, C_per_group, HW4, 0, G, group_vecs, eps);
            }
            return;
        }
    }

    group_norm_general_kernel<GN_THREADS><<<static_cast<unsigned int>(num_groups), GN_THREADS>>>(
        X, gamma, beta, Y, C_per_group, HW, G, group_elems, eps);
}
