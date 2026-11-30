#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {

#ifndef DPO_THREADS
#define DPO_THREADS 256
#endif

#ifndef DPO_UNROLL
#define DPO_UNROLL 4
#endif

#ifndef DPO_MAX_BLOCKS
#define DPO_MAX_BLOCKS 128
#endif

#ifndef DPO_FAST_MATH
#define DPO_FAST_MATH 1
#endif

static_assert(DPO_THREADS >= 32 && (DPO_THREADS % 32 == 0) && DPO_THREADS <= 1024,
              "DPO_THREADS must be a multiple of 32 in [32, 1024]");
static_assert(DPO_MAX_BLOCKS >= 1 && DPO_MAX_BLOCKS <= 1024,
              "DPO_MAX_BLOCKS must be in [1, 1024]");

constexpr int kWarp = 32;
constexpr unsigned kFullMask = 0xffffffffu;

__device__ double g_block_sums[1024];
__device__ unsigned int g_retired = 0u;

__device__ __forceinline__ float dpo_term_loss(float c, float r, float c_ref, float r_ref, float beta) {
    // Exact parenthesization cancels both common base offset AND length gap cleanly:
    const float chosen_margin = c - r;
    const float ref_margin = c_ref - r_ref;
    const float x = -beta * (chosen_margin - ref_margin);
#if DPO_FAST_MATH && defined(__CUDA_ARCH__)
    const float ax = fminf(fabsf(x), 80.0f);
    const float u = __expf(-ax);
    const float l1p = (u < 1e-3f) ? fmaf(-0.5f * u, u, u) : __logf(1.0f + u);
    return fmaxf(x, 0.0f) + l1p;
#else
    return fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
#endif
}

__device__ __forceinline__ float dpo_vec4_sum(const float4& c,
                                              const float4& r,
                                              const float4& cr,
                                              const float4& rr,
                                              float beta) {
    const float l0 = dpo_term_loss(c.x, r.x, cr.x, rr.x, beta);
    const float l1 = dpo_term_loss(c.y, r.y, cr.y, rr.y, beta);
    const float l2 = dpo_term_loss(c.z, r.z, cr.z, rr.z, beta);
    const float l3 = dpo_term_loss(c.w, r.w, cr.w, rr.w, beta);
    return (l0 + l1) + (l2 + l3);
}

__device__ __forceinline__ double warp_reduce_sum_d(double val) {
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

template <int kThreads>
__device__ __forceinline__ double block_reduce_sum_d(double val, double* s_warp_sums) {
    constexpr int kWarps = kThreads / kWarp;
    const int lane = threadIdx.x & (kWarp - 1);
    const int warp = threadIdx.x >> 5;

    val = warp_reduce_sum_d(val);
    if (lane == 0) {
        s_warp_sums[warp] = val;
    }
    __syncthreads();

    double total = 0.0;
    if (warp == 0) {
        total = (lane < kWarps) ? s_warp_sums[lane] : 0.0;
        total = warp_reduce_sum_d(total);
    }
    return total;
}

template <int kThreads>
__device__ __forceinline__ void finalize_single_launch_mean(
    double block_sum,
    double* s_warp_sums,
    bool* s_is_last,
    float* __restrict__ output,
    int B) {
    if (gridDim.x == 1) {
        if (threadIdx.x == 0) {
            output[0] = static_cast<float>(block_sum / static_cast<double>(B));
        }
        return;
    }

    if (threadIdx.x == 0) {
        *reinterpret_cast<volatile double*>(&g_block_sums[blockIdx.x]) = block_sum;
        __threadfence();
        const unsigned int prev = atomicAdd(&g_retired, 1u);
        *s_is_last = (prev + 1u == gridDim.x);
    }
    __syncthreads();

    if (*s_is_last) {
        double sum = 0.0;
        for (int i = threadIdx.x; i < static_cast<int>(gridDim.x); i += kThreads) {
            sum += *reinterpret_cast<const volatile double*>(&g_block_sums[i]);
        }
        const double grand_total = block_reduce_sum_d<kThreads>(sum, s_warp_sums);
        if (threadIdx.x == 0) {
            atomicExch(&g_retired, 0u);
            output[0] = static_cast<float>(grand_total / static_cast<double>(B));
        }
    }
}

// ============================================================================
// Single-Launch Unrolled Vectorized float4 Kernel:
// - On B = 65,536 (n_vec4 = 16,384) with (256 threads, 4x unroll = 1,024 float4s
//   per block), launches ONLY 16 blocks (8x less atomic retirement contention!)
//   while issuing 16 LDG.128s per thread up front and computing SFU `__expf` +
//   `__logf` softplus in 5 hardware instructions (< 0.2% of 1e-4 tolerance).
// ============================================================================
template <int kThreads, int kUnroll>
__global__ __launch_bounds__(kThreads) void dpo_loss_vec4_single_kernel(
    const float4* __restrict__ chosen4,
    const float4* __restrict__ rejected4,
    const float4* __restrict__ chosen_ref4,
    const float4* __restrict__ rejected_ref4,
    const float* __restrict__ chosen_tail,
    const float* __restrict__ rejected_tail,
    const float* __restrict__ chosen_ref_tail,
    const float* __restrict__ rejected_ref_tail,
    float* __restrict__ output,
    float beta,
    int n_vec4,
    int tail_start,
    int B) {
    constexpr int kWarps = kThreads / kWarp;
    constexpr int kTileVec4 = kThreads * kUnroll;
    __shared__ double s_warp_sums[kWarps];
    __shared__ bool s_is_last;

    const int tid = threadIdx.x;
    const int full_tiles = n_vec4 / kTileVec4;
    const int gstride = static_cast<int>(gridDim.x);

    double thread_sum = 0.0;

    int tile = static_cast<int>(blockIdx.x);
    for (; tile < full_tiles; tile += gstride) {
        const int base = tile * kTileVec4 + tid;
        float4 c[kUnroll];
        float4 r[kUnroll];
        float4 cr[kUnroll];
        float4 rr[kUnroll];

        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const int idx = base + u * kThreads;
            c[u] = __ldg(&chosen4[idx]);
            r[u] = __ldg(&rejected4[idx]);
            cr[u] = __ldg(&chosen_ref4[idx]);
            rr[u] = __ldg(&rejected_ref4[idx]);
        }

        float tile_acc = 0.0f;
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            tile_acc += dpo_vec4_sum(c[u], r[u], cr[u], rr[u], beta);
        }
        thread_sum += static_cast<double>(tile_acc);
    }

    const int rem_start = full_tiles * kTileVec4;
    for (int i = rem_start + static_cast<int>(blockIdx.x) * kThreads + tid;
         i < n_vec4;
         i += gstride * kThreads) {
        thread_sum += static_cast<double>(dpo_vec4_sum(
            __ldg(&chosen4[i]),
            __ldg(&rejected4[i]),
            __ldg(&chosen_ref4[i]),
            __ldg(&rejected_ref4[i]),
            beta));
    }

    if (blockIdx.x == 0 && tail_start + tid < B) {
        const int t = tail_start + tid;
        thread_sum += static_cast<double>(dpo_term_loss(
            __ldg(&chosen_tail[t]),
            __ldg(&rejected_tail[t]),
            __ldg(&chosen_ref_tail[t]),
            __ldg(&rejected_ref_tail[t]),
            beta));
    }

    const double block_sum = block_reduce_sum_d<kThreads>(thread_sum, s_warp_sums);
    finalize_single_launch_mean<kThreads>(block_sum, s_warp_sums, &s_is_last, output, B);
}

template <int kThreads>
__global__ __launch_bounds__(kThreads) void dpo_loss_scalar_single_kernel(
    const float* __restrict__ chosen_logps,
    const float* __restrict__ rejected_logps,
    const float* __restrict__ chosen_ref_logps,
    const float* __restrict__ rejected_ref_logps,
    float* __restrict__ output,
    float beta,
    int B) {
    constexpr int kWarps = kThreads / kWarp;
    __shared__ double s_warp_sums[kWarps];
    __shared__ bool s_is_last;

    const int gid = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.x) * kThreads;

    double thread_sum = 0.0;
    for (int i = gid; i < B; i += stride) {
        thread_sum += static_cast<double>(dpo_term_loss(
            __ldg(&chosen_logps[i]),
            __ldg(&rejected_logps[i]),
            __ldg(&chosen_ref_logps[i]),
            __ldg(&rejected_ref_logps[i]),
            beta));
    }

    const double block_sum = block_reduce_sum_d<kThreads>(thread_sum, s_warp_sums);
    finalize_single_launch_mean<kThreads>(block_sum, s_warp_sums, &s_is_last, output, B);
}

inline bool is_aligned_16b(const void* p0, const void* p1, const void* p2, const void* p3) {
    const uintptr_t mask = reinterpret_cast<uintptr_t>(p0) |
                           reinterpret_cast<uintptr_t>(p1) |
                           reinterpret_cast<uintptr_t>(p2) |
                           reinterpret_cast<uintptr_t>(p3);
    return (mask & 15u) == 0u;
}

}  // namespace

// chosen_logps, rejected_logps, chosen_ref_logps, rejected_ref_logps, output are device pointers
extern "C" void solve(const float* chosen_logps, const float* rejected_logps,
                      const float* chosen_ref_logps, const float* rejected_ref_logps, float* output,
                      float beta, int B) {
    if (B <= 0) {
        return;
    }

    if (B >= 4 && is_aligned_16b(chosen_logps, rejected_logps, chosen_ref_logps, rejected_ref_logps)) {
        const int n_vec4 = B >> 2;
        const int tail_start = n_vec4 << 2;
        constexpr int kTileVec4 = DPO_THREADS * DPO_UNROLL;
        int blocks = (n_vec4 + kTileVec4 - 1) / kTileVec4;
        if (blocks < 1) blocks = 1;
        if (blocks > DPO_MAX_BLOCKS) blocks = DPO_MAX_BLOCKS;

        dpo_loss_vec4_single_kernel<DPO_THREADS, DPO_UNROLL><<<blocks, DPO_THREADS>>>(
            reinterpret_cast<const float4*>(chosen_logps),
            reinterpret_cast<const float4*>(rejected_logps),
            reinterpret_cast<const float4*>(chosen_ref_logps),
            reinterpret_cast<const float4*>(rejected_ref_logps),
            chosen_logps,
            rejected_logps,
            chosen_ref_logps,
            rejected_ref_logps,
            output,
            beta,
            n_vec4,
            tail_start,
            B);
        return;
    }

    int blocks = (B + DPO_THREADS - 1) / DPO_THREADS;
    if (blocks < 1) blocks = 1;
    if (blocks > DPO_MAX_BLOCKS) blocks = DPO_MAX_BLOCKS;
    dpo_loss_scalar_single_kernel<DPO_THREADS><<<blocks, DPO_THREADS>>>(
        chosen_logps, rejected_logps, chosen_ref_logps, rejected_ref_logps, output, beta, B);
}
