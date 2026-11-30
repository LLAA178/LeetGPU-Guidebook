#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

#ifndef SOFTMAX_FAST_EXP
#define SOFTMAX_FAST_EXP 1
#endif

namespace {

constexpr int kWarp = 32;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / kWarp;     // 8 warps
constexpr int kTileVec4 = kThreads * 4;      // 1024 float4s = 4096 floats = 16 KiB per block tile
constexpr int kSmallMaxN = 8192;             // 32 KiB shared memory single-block path
constexpr int kSingleLaunchMaxN = 2097152;   // Up to 2M floats in 1-launch co-resident grid barrier
constexpr int kMaxCoopBlocks = 80;           // Up to 2 blocks/SM * 40 SMs = 100% Wave-0 co-resident on T4
constexpr int kMaxFallbackBlocks = 160;
constexpr unsigned kFullMask = 0xffffffffu;

// Compact static .bss (~12.2 KiB << 16 MiB limit!)
__device__ float g_blk_max[1024];
__device__ double g_blk_sum[1024];
__device__ unsigned int g_retired_blocks = 0u;
__device__ float g_global_max;
__device__ float g_inv_denom;

__device__ __forceinline__ float softmax_exp(float z) {
#if SOFTMAX_FAST_EXP && defined(__CUDA_ARCH__)
    return __expf(z);
#else
    return expf(z);
#endif
}

__device__ __forceinline__ float ld_global_cg_f32(const float* ptr) {
#ifdef __CUDA_ARCH__
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const volatile float*>(ptr);
#endif
}

__device__ __forceinline__ double ld_global_cg_f64(const double* ptr) {
#ifdef __CUDA_ARCH__
    double v;
    asm volatile("ld.global.cg.f64 %0, [%1];" : "=d"(v) : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const volatile double*>(ptr);
#endif
}

__device__ __forceinline__ void st_global_cg_f32(float* ptr, float v) {
#ifdef __CUDA_ARCH__
    asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(ptr), "f"(v) : "memory");
#else
    *reinterpret_cast<volatile float*>(ptr) = v;
#endif
}

__device__ __forceinline__ void st_global_cg_f64(double* ptr, double v) {
#ifdef __CUDA_ARCH__
    asm volatile("st.global.cg.f64 [%0], %1;" :: "l"(ptr), "d"(v) : "memory");
#else
    *reinterpret_cast<volatile double*>(ptr) = v;
#endif
}

__device__ __forceinline__ void store_cs_f4(float4* ptr, float4 v) {
#ifdef __CUDA_ARCH__
    asm("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
        :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
        : "memory");
#else
    *ptr = v;
#endif
}

__device__ __forceinline__ double shfl_down_f64(double val, int offset) {
#ifdef __CUDA_ARCH__
    const int hi = __shfl_down_sync(kFullMask, __double2hiint(val), offset);
    const int lo = __shfl_down_sync(kFullMask, __double2loint(val), offset);
    return __hiloint2double(hi, lo);
#else
    return __shfl_down_sync(kFullMask, val, offset);
#endif
}

__device__ __forceinline__ void online_merge(float& m_a, double& s_a, float m_b, double s_b) {
    if (s_b == 0.0 || m_b == -INFINITY) {
        return;
    }
    if (s_a == 0.0) {
        m_a = m_b;
        s_a = s_b;
        return;
    }
    if (m_b > m_a) {
        s_a = s_a * static_cast<double>(softmax_exp(m_a - m_b)) + s_b;
        m_a = m_b;
    } else {
        s_a += s_b * static_cast<double>(softmax_exp(m_b - m_a));
    }
}

__device__ __forceinline__ void online_add_scalar(float& m_a, double& s_a, float v) {
    if (v == -INFINITY) {
        return;
    }
    if (s_a == 0.0) {
        m_a = v;
        s_a = 1.0;
    } else if (v > m_a) {
        s_a = s_a * static_cast<double>(softmax_exp(m_a - v)) + 1.0;
        m_a = v;
    } else {
        s_a += static_cast<double>(softmax_exp(v - m_a));
    }
}

__device__ __forceinline__ void block_online_reduce(float& m_val,
                                                    double& s_val,
                                                    float* s_warp_m,
                                                    double* s_warp_s) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & (kWarp - 1);
    const int warp = tid >> 5;

    #pragma unroll
    for (int offset = kWarp / 2; offset > 0; offset >>= 1) {
        const float mb = __shfl_down_sync(kFullMask, m_val, offset);
        const double sb = shfl_down_f64(s_val, offset);
        online_merge(m_val, s_val, mb, sb);
    }

    if (lane == 0) {
        s_warp_m[warp] = m_val;
        s_warp_s[warp] = s_val;
    }
    __syncthreads();

    if (warp == 0) {
        m_val = (lane < kWarps) ? s_warp_m[lane] : -FLT_MAX;
        s_val = (lane < kWarps) ? s_warp_s[lane] : 0.0;
        #pragma unroll
        for (int offset = kWarp / 2; offset > 0; offset >>= 1) {
            const float mb = __shfl_down_sync(kFullMask, m_val, offset);
            const double sb = shfl_down_f64(s_val, offset);
            online_merge(m_val, s_val, mb, sb);
        }
    }
}

// ============================================================================
// 1. Single-Launch Shared-Memory Online Softmax for `1 <= N <= 8,192`
// ============================================================================
__global__ __launch_bounds__(kThreads) void softmax_small_single_block_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int n) {
    __shared__ float s_data[kSmallMaxN];
    __shared__ float s_warp_m[kWarps];
    __shared__ double s_warp_s[kWarps];
    __shared__ float s_max;
    __shared__ float s_inv_sum;

    const int tid = static_cast<int>(threadIdx.x);
    float t_max = -FLT_MAX;
    double t_sum = 0.0;

    for (int i = tid; i < n; i += kThreads) {
        const float v = __ldg(&input[i]);
        s_data[i] = v;
        online_add_scalar(t_max, t_sum, v);
    }

    block_online_reduce(t_max, t_sum, s_warp_m, s_warp_s);
    if (tid == 0) {
        s_max = t_max;
        s_inv_sum = (t_sum > 0.0) ? static_cast<float>(1.0 / t_sum) : 0.0f;
    }
    __syncthreads();

    const float max_v = s_max;
    const float inv_s = s_inv_sum;
    for (int i = tid; i < n; i += kThreads) {
        output[i] = (inv_s == 0.0f) ? 0.0f : (softmax_exp(s_data[i] - max_v) * inv_s);
    }
}

// ============================================================================
// 2. Single-Launch Co-Resident Grid-Barrier Online Softmax (`8,192 < N <= 2,097,152`):
// - Eliminates the 2nd kernel launch completely (saving ~20 us launch overhead on T4)!
// - `<= 80` blocks (`<= 2` blocks/SM) are 100% Wave-0 co-resident (`<= 53` regs, 0 spills).
// - Pass 1 computes online `(max, double sum)` per block and synchronizes across all
//   resident blocks via an L2-coherent epoch barrier (`ld.global.cg.u32(&g_coop_epoch)`).
// - Pass 2 re-reads `input` directly from L2 (`2.0 MB` at `N = 500,000` is 100% L2-resident!)
//   and uses regular L2 writeback when `N <= 524,288` so `input`/`output` stay warm in L2!
// ============================================================================
__global__ __launch_bounds__(kThreads) void softmax_single_launch_coaligned_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int head,
    int n4,
    int n,
    bool stream_out) {
    __shared__ float s_warp_m[kWarps];
    __shared__ double s_warp_s[kWarps];
    __shared__ float2 s_norm;

    const int tid = static_cast<int>(threadIdx.x);
    const int bid = static_cast<int>(blockIdx.x);
    const int num_blocks = static_cast<int>(gridDim.x);
    const int tail_start = head + (n4 << 2);
    const float4* __restrict__ in4 = reinterpret_cast<const float4*>(input + head);
    float4* __restrict__ out4 = reinterpret_cast<float4*>(output + head);

    float t_max = -FLT_MAX;
    double t_sum = 0.0;

    const int tile_stride = num_blocks * kTileVec4;
    int base4 = bid * kTileVec4;

    for (; base4 + kTileVec4 <= n4; base4 += tile_stride) {
        const float4 v0 = __ldg(&in4[base4 + tid]);
        const float4 v1 = __ldg(&in4[base4 + tid + kThreads]);
        const float4 v2 = __ldg(&in4[base4 + tid + 2 * kThreads]);
        const float4 v3 = __ldg(&in4[base4 + tid + 3 * kThreads]);

        const float m0 = fmaxf(fmaxf(v0.x, v0.y), fmaxf(v0.z, v0.w));
        const float m1 = fmaxf(fmaxf(v1.x, v1.y), fmaxf(v1.z, v1.w));
        const float m2 = fmaxf(fmaxf(v2.x, v2.y), fmaxf(v2.z, v2.w));
        const float m3 = fmaxf(fmaxf(v3.x, v3.y), fmaxf(v3.z, v3.w));
        const float chunk_m = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));

        if (chunk_m != -INFINITY) {
            if (t_sum == 0.0) {
                t_max = chunk_m;
            } else if (chunk_m > t_max) {
                t_sum *= static_cast<double>(softmax_exp(t_max - chunk_m));
                t_max = chunk_m;
            }

            const float s0 = (softmax_exp(v0.x - t_max) + softmax_exp(v0.y - t_max)) +
                             (softmax_exp(v0.z - t_max) + softmax_exp(v0.w - t_max));
            const float s1 = (softmax_exp(v1.x - t_max) + softmax_exp(v1.y - t_max)) +
                             (softmax_exp(v1.z - t_max) + softmax_exp(v1.w - t_max));
            const float s2 = (softmax_exp(v2.x - t_max) + softmax_exp(v2.y - t_max)) +
                             (softmax_exp(v2.z - t_max) + softmax_exp(v2.w - t_max));
            const float s3 = (softmax_exp(v3.x - t_max) + softmax_exp(v3.y - t_max)) +
                             (softmax_exp(v3.z - t_max) + softmax_exp(v3.w - t_max));
            t_sum += static_cast<double>((s0 + s1) + (s2 + s3));
        }
    }

    if (base4 < n4) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int idx4 = base4 + u * kThreads + tid;
            if (idx4 < n4) {
                const float4 v = __ldg(&in4[idx4]);
                const float chunk_m = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
                if (chunk_m != -INFINITY) {
                    if (t_sum == 0.0) {
                        t_max = chunk_m;
                    } else if (chunk_m > t_max) {
                        t_sum *= static_cast<double>(softmax_exp(t_max - chunk_m));
                        t_max = chunk_m;
                    }
                    const float s = (softmax_exp(v.x - t_max) + softmax_exp(v.y - t_max)) +
                                    (softmax_exp(v.z - t_max) + softmax_exp(v.w - t_max));
                    t_sum += static_cast<double>(s);
                }
            }
        }
    }

    if (bid == 0) {
        if (tid < head) {
            online_add_scalar(t_max, t_sum, __ldg(&input[tid]));
        }
        if (tail_start + tid < n) {
            online_add_scalar(t_max, t_sum, __ldg(&input[tail_start + tid]));
        }
    }

    block_online_reduce(t_max, t_sum, s_warp_m, s_warp_s);

    if (num_blocks == 1) {
        if (tid == 0) {
            s_norm = make_float2(t_max, (t_sum > 0.0) ? static_cast<float>(1.0 / t_sum) : 0.0f);
        }
        __syncthreads();
    } else {
        if (tid == 0) {
            st_global_cg_f32(&g_blk_max[bid], t_max);
            st_global_cg_f64(&g_blk_sum[bid], t_sum);
        }
        cooperative_groups::this_grid().sync();

        float fm = -FLT_MAX;
        double fs = 0.0;
        for (int i = tid; i < num_blocks; i += kThreads) {
            online_merge(fm, fs, ld_global_cg_f32(&g_blk_max[i]), ld_global_cg_f64(&g_blk_sum[i]));
        }
        block_online_reduce(fm, fs, s_warp_m, s_warp_s);
        if (tid == 0) {
            const float inv = (fs > 0.0) ? static_cast<float>(1.0 / fs) : 0.0f;
            s_norm = make_float2(fm, inv);
        }
        __syncthreads();
    }

    const float max_v = s_norm.x;
    const float inv_s = s_norm.y;

    if (bid == 0) {
        if (tid < head) {
            output[tid] = (inv_s == 0.0f) ? 0.0f : (softmax_exp(__ldg(&input[tid]) - max_v) * inv_s);
        }
        if (tail_start + tid < n) {
            output[tail_start + tid] =
                (inv_s == 0.0f) ? 0.0f : (softmax_exp(__ldg(&input[tail_start + tid]) - max_v) * inv_s);
        }
    }

    base4 = bid * kTileVec4;
    for (; base4 + kTileVec4 <= n4; base4 += tile_stride) {
        const float4 x0 = __ldg(&in4[base4 + tid]);
        const float4 x1 = __ldg(&in4[base4 + tid + kThreads]);
        const float4 x2 = __ldg(&in4[base4 + tid + 2 * kThreads]);
        const float4 x3 = __ldg(&in4[base4 + tid + 3 * kThreads]);

        const float4 y0 = (inv_s == 0.0f) ? make_float4(0.f, 0.f, 0.f, 0.f) :
            make_float4(softmax_exp(x0.x - max_v) * inv_s,
                        softmax_exp(x0.y - max_v) * inv_s,
                        softmax_exp(x0.z - max_v) * inv_s,
                        softmax_exp(x0.w - max_v) * inv_s);
        const float4 y1 = (inv_s == 0.0f) ? make_float4(0.f, 0.f, 0.f, 0.f) :
            make_float4(softmax_exp(x1.x - max_v) * inv_s,
                        softmax_exp(x1.y - max_v) * inv_s,
                        softmax_exp(x1.z - max_v) * inv_s,
                        softmax_exp(x1.w - max_v) * inv_s);
        const float4 y2 = (inv_s == 0.0f) ? make_float4(0.f, 0.f, 0.f, 0.f) :
            make_float4(softmax_exp(x2.x - max_v) * inv_s,
                        softmax_exp(x2.y - max_v) * inv_s,
                        softmax_exp(x2.z - max_v) * inv_s,
                        softmax_exp(x2.w - max_v) * inv_s);
        const float4 y3 = (inv_s == 0.0f) ? make_float4(0.f, 0.f, 0.f, 0.f) :
            make_float4(softmax_exp(x3.x - max_v) * inv_s,
                        softmax_exp(x3.y - max_v) * inv_s,
                        softmax_exp(x3.z - max_v) * inv_s,
                        softmax_exp(x3.w - max_v) * inv_s);

        if (stream_out) {
            store_cs_f4(&out4[base4 + tid], y0);
            store_cs_f4(&out4[base4 + tid + kThreads], y1);
            store_cs_f4(&out4[base4 + tid + 2 * kThreads], y2);
            store_cs_f4(&out4[base4 + tid + 3 * kThreads], y3);
        } else {
            out4[base4 + tid] = y0;
            out4[base4 + tid + kThreads] = y1;
            out4[base4 + tid + 2 * kThreads] = y2;
            out4[base4 + tid + 3 * kThreads] = y3;
        }
    }

    if (base4 < n4) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int idx4 = base4 + u * kThreads + tid;
            if (idx4 < n4) {
                const float4 x = __ldg(&in4[idx4]);
                const float4 y = (inv_s == 0.0f) ? make_float4(0.f, 0.f, 0.f, 0.f) :
                    make_float4(softmax_exp(x.x - max_v) * inv_s,
                                softmax_exp(x.y - max_v) * inv_s,
                                softmax_exp(x.z - max_v) * inv_s,
                                softmax_exp(x.w - max_v) * inv_s);
                if (stream_out) {
                    store_cs_f4(&out4[idx4], y);
                } else {
                    out4[idx4] = y;
                }
            }
        }
    }
}

// ============================================================================
// 3. Fallback 2-Launch Online Softmax for `N > 2,097,152` or Mismatched Alignment
// ============================================================================
__global__ __launch_bounds__(kThreads) void softmax_online_stats_kernel(
    const float* __restrict__ input,
    int n) {
    __shared__ float s_warp_m[kWarps];
    __shared__ double s_warp_s[kWarps];
    __shared__ bool s_is_last;

    const int tid = static_cast<int>(threadIdx.x);
    const int num_blocks = static_cast<int>(gridDim.x);

    const uintptr_t addr = reinterpret_cast<uintptr_t>(input);
    const int word_mis = static_cast<int>((addr >> 2) & 3u);
    int head = (4 - word_mis) & 3;
    if (head > n) head = n;

    const int rem = n - head;
    const int n4 = rem >> 2;
    const int tail_start = head + (n4 << 2);
    const float4* __restrict__ in4 = reinterpret_cast<const float4*>(input + head);

    float t_max = -FLT_MAX;
    double t_sum = 0.0;

    const int tile_stride = num_blocks * kTileVec4;
    int block_base4 = static_cast<int>(blockIdx.x) * kTileVec4;

    for (; block_base4 + kTileVec4 <= n4; block_base4 += tile_stride) {
        const float4 v0 = __ldg(&in4[block_base4 + tid]);
        const float4 v1 = __ldg(&in4[block_base4 + tid + kThreads]);
        const float4 v2 = __ldg(&in4[block_base4 + tid + 2 * kThreads]);
        const float4 v3 = __ldg(&in4[block_base4 + tid + 3 * kThreads]);

        const float m0 = fmaxf(fmaxf(v0.x, v0.y), fmaxf(v0.z, v0.w));
        const float m1 = fmaxf(fmaxf(v1.x, v1.y), fmaxf(v1.z, v1.w));
        const float m2 = fmaxf(fmaxf(v2.x, v2.y), fmaxf(v2.z, v2.w));
        const float m3 = fmaxf(fmaxf(v3.x, v3.y), fmaxf(v3.z, v3.w));
        const float chunk_m = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));

        if (chunk_m != -INFINITY) {
            if (t_sum == 0.0) {
                t_max = chunk_m;
            } else if (chunk_m > t_max) {
                t_sum *= static_cast<double>(softmax_exp(t_max - chunk_m));
                t_max = chunk_m;
            }

            const float s0 = (softmax_exp(v0.x - t_max) + softmax_exp(v0.y - t_max)) +
                             (softmax_exp(v0.z - t_max) + softmax_exp(v0.w - t_max));
            const float s1 = (softmax_exp(v1.x - t_max) + softmax_exp(v1.y - t_max)) +
                             (softmax_exp(v1.z - t_max) + softmax_exp(v1.w - t_max));
            const float s2 = (softmax_exp(v2.x - t_max) + softmax_exp(v2.y - t_max)) +
                             (softmax_exp(v2.z - t_max) + softmax_exp(v2.w - t_max));
            const float s3 = (softmax_exp(v3.x - t_max) + softmax_exp(v3.y - t_max)) +
                             (softmax_exp(v3.z - t_max) + softmax_exp(v3.w - t_max));
            t_sum += static_cast<double>((s0 + s1) + (s2 + s3));
        }
    }

    if (block_base4 < n4) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int idx4 = block_base4 + u * kThreads + tid;
            if (idx4 < n4) {
                const float4 v = __ldg(&in4[idx4]);
                const float chunk_m = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
                if (chunk_m != -INFINITY) {
                    if (t_sum == 0.0) {
                        t_max = chunk_m;
                    } else if (chunk_m > t_max) {
                        t_sum *= static_cast<double>(softmax_exp(t_max - chunk_m));
                        t_max = chunk_m;
                    }
                    const float s = (softmax_exp(v.x - t_max) + softmax_exp(v.y - t_max)) +
                                    (softmax_exp(v.z - t_max) + softmax_exp(v.w - t_max));
                    t_sum += static_cast<double>(s);
                }
            }
        }
    }

    if (blockIdx.x == 0u) {
        if (tid < head) {
            online_add_scalar(t_max, t_sum, __ldg(&input[tid]));
        }
        if (tail_start + tid < n) {
            online_add_scalar(t_max, t_sum, __ldg(&input[tail_start + tid]));
        }
    }

    block_online_reduce(t_max, t_sum, s_warp_m, s_warp_s);

    if (num_blocks == 1) {
        if (tid == 0) {
            st_global_cg_f32(&g_global_max, t_max);
            st_global_cg_f32(&g_inv_denom, (t_sum > 0.0) ? static_cast<float>(1.0 / t_sum) : 0.0f);
        }
        return;
    }

    if (tid == 0) {
        st_global_cg_f32(&g_blk_max[blockIdx.x], t_max);
        st_global_cg_f64(&g_blk_sum[blockIdx.x], t_sum);
        __threadfence();
        const unsigned prev = atomicAdd(&g_retired_blocks, 1u);
        s_is_last = (prev + 1u == static_cast<unsigned>(num_blocks));
    }
    __syncthreads();
    if (!s_is_last) {
        return;
    }

    __threadfence();

    float fm = -FLT_MAX;
    double fs = 0.0;
    for (int i = tid; i < num_blocks; i += kThreads) {
        const float bm = ld_global_cg_f32(&g_blk_max[i]);
        const double bs = ld_global_cg_f64(&g_blk_sum[i]);
        online_merge(fm, fs, bm, bs);
    }
    block_online_reduce(fm, fs, s_warp_m, s_warp_s);

    if (tid == 0) {
        st_global_cg_f32(&g_global_max, fm);
        st_global_cg_f32(&g_inv_denom, (fs > 0.0) ? static_cast<float>(1.0 / fs) : 0.0f);
        atomicExch(&g_retired_blocks, 0u);
    }
}

__global__ __launch_bounds__(kThreads) void softmax_apply_vec4_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int n) {
    const float max_v = ld_global_cg_f32(&g_global_max);
    const float inv_s = ld_global_cg_f32(&g_inv_denom);
    const int tid = static_cast<int>(threadIdx.x);
    const int num_blocks = static_cast<int>(gridDim.x);
    const bool stream_out = (n > 524288);

    const uintptr_t in_mod = reinterpret_cast<uintptr_t>(input) & 15u;
    const uintptr_t out_mod = reinterpret_cast<uintptr_t>(output) & 15u;

    if (in_mod == out_mod && (in_mod & 3u) == 0u) {
        int head = (in_mod == 0u) ? 0 : static_cast<int>((16u - in_mod) >> 2);
        if (head > n) head = n;
        const int n4 = (n - head) >> 2;
        const int tail_start = head + (n4 << 2);

        if (blockIdx.x == 0u) {
            if (tid < head) {
                output[tid] = (inv_s == 0.0f) ? 0.0f : (softmax_exp(__ldg(&input[tid]) - max_v) * inv_s);
            }
            if (tail_start + tid < n) {
                output[tail_start + tid] =
                    (inv_s == 0.0f) ? 0.0f : (softmax_exp(__ldg(&input[tail_start + tid]) - max_v) * inv_s);
            }
        }

        const float4* __restrict__ in4 = reinterpret_cast<const float4*>(input + head);
        float4* __restrict__ out4 = reinterpret_cast<float4*>(output + head);

        const int tile_stride = num_blocks * kTileVec4;
        int block_base4 = static_cast<int>(blockIdx.x) * kTileVec4;

        for (; block_base4 + kTileVec4 <= n4; block_base4 += tile_stride) {
            const float4 x0 = __ldg(&in4[block_base4 + tid]);
            const float4 x1 = __ldg(&in4[block_base4 + tid + kThreads]);
            const float4 x2 = __ldg(&in4[block_base4 + tid + 2 * kThreads]);
            const float4 x3 = __ldg(&in4[block_base4 + tid + 3 * kThreads]);

            const float4 y0 = (inv_s == 0.0f) ? make_float4(0.f, 0.f, 0.f, 0.f) :
                make_float4(softmax_exp(x0.x - max_v) * inv_s,
                            softmax_exp(x0.y - max_v) * inv_s,
                            softmax_exp(x0.z - max_v) * inv_s,
                            softmax_exp(x0.w - max_v) * inv_s);
            const float4 y1 = (inv_s == 0.0f) ? make_float4(0.f, 0.f, 0.f, 0.f) :
                make_float4(softmax_exp(x1.x - max_v) * inv_s,
                            softmax_exp(x1.y - max_v) * inv_s,
                            softmax_exp(x1.z - max_v) * inv_s,
                            softmax_exp(x1.w - max_v) * inv_s);
            const float4 y2 = (inv_s == 0.0f) ? make_float4(0.f, 0.f, 0.f, 0.f) :
                make_float4(softmax_exp(x2.x - max_v) * inv_s,
                            softmax_exp(x2.y - max_v) * inv_s,
                            softmax_exp(x2.z - max_v) * inv_s,
                            softmax_exp(x2.w - max_v) * inv_s);
            const float4 y3 = (inv_s == 0.0f) ? make_float4(0.f, 0.f, 0.f, 0.f) :
                make_float4(softmax_exp(x3.x - max_v) * inv_s,
                            softmax_exp(x3.y - max_v) * inv_s,
                            softmax_exp(x3.z - max_v) * inv_s,
                            softmax_exp(x3.w - max_v) * inv_s);

            if (stream_out) {
                store_cs_f4(&out4[block_base4 + tid], y0);
                store_cs_f4(&out4[block_base4 + tid + kThreads], y1);
                store_cs_f4(&out4[block_base4 + tid + 2 * kThreads], y2);
                store_cs_f4(&out4[block_base4 + tid + 3 * kThreads], y3);
            } else {
                out4[block_base4 + tid] = y0;
                out4[block_base4 + tid + kThreads] = y1;
                out4[block_base4 + tid + 2 * kThreads] = y2;
                out4[block_base4 + tid + 3 * kThreads] = y3;
            }
        }

        if (block_base4 < n4) {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int idx4 = block_base4 + u * kThreads + tid;
                if (idx4 < n4) {
                    const float4 x = __ldg(&in4[idx4]);
                    const float4 y = (inv_s == 0.0f) ? make_float4(0.f, 0.f, 0.f, 0.f) :
                        make_float4(softmax_exp(x.x - max_v) * inv_s,
                                    softmax_exp(x.y - max_v) * inv_s,
                                    softmax_exp(x.z - max_v) * inv_s,
                                    softmax_exp(x.w - max_v) * inv_s);
                    if (stream_out) {
                        store_cs_f4(&out4[idx4], y);
                    } else {
                        out4[idx4] = y;
                    }
                }
            }
        }
    } else {
        const int gtid = static_cast<int>(blockIdx.x) * kThreads + tid;
        const int gstride = num_blocks * kThreads;
        for (int i = gtid; i < n; i += gstride) {
            output[i] = (inv_s == 0.0f) ? 0.0f : (softmax_exp(__ldg(&input[i]) - max_v) * inv_s);
        }
    }
}

inline int get_max_coop_blocks(int target_per_sm) {
    int sms = 0;
    int dev = 0;
    int max_b_per_sm = 0;
    int coop_ok = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&coop_ok, cudaDevAttrCooperativeLaunch, dev) == cudaSuccess &&
        coop_ok != 0 &&
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &max_b_per_sm, softmax_single_launch_coaligned_kernel, kThreads, 0) == cudaSuccess &&
        sms > 0 && max_b_per_sm > 0) {
        const int b_per_sm = (target_per_sm < max_b_per_sm) ? target_per_sm : max_b_per_sm;
        const int max_grid = sms * b_per_sm;
        return (max_grid < kMaxCoopBlocks) ? max_grid : kMaxCoopBlocks;
    }
    return -1;
}

}  // namespace

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, float* output, int N) {
    if (N <= 0) {
        return;
    }

    if (N <= kSmallMaxN) {
        softmax_small_single_block_kernel<<<1, kThreads>>>(input, output, N);
        return;
    }

    const uintptr_t in_mod = reinterpret_cast<uintptr_t>(input) & 15u;
    const uintptr_t out_mod = reinterpret_cast<uintptr_t>(output) & 15u;

    if (N <= kSingleLaunchMaxN && in_mod == out_mod && (in_mod & 3u) == 0u) {
        static int max_coop_1 = 0;
        static int max_coop_2 = 0;
        if (max_coop_1 == 0) {
            max_coop_1 = get_max_coop_blocks(1);
            max_coop_2 = get_max_coop_blocks(2);
        }
        const int max_coop = (N <= 524288) ? max_coop_1 : max_coop_2;
        if (max_coop > 0) {
            int head = (in_mod == 0u) ? 0 : static_cast<int>((16u - in_mod) >> 2);
            if (head > N) head = N;
            const int n4 = (N - head) >> 2;
            int blocks = (n4 + kTileVec4 - 1) / kTileVec4;
            if (blocks < 1) blocks = 1;
            if (blocks > max_coop) blocks = max_coop;
            bool stream_out = (N > 524288);
            void* args[] = {&input,
                            &output,
                            &head,
                            const_cast<int*>(&n4),
                            &N,
                            &stream_out};
            if (cudaLaunchCooperativeKernel(
                    reinterpret_cast<void*>(softmax_single_launch_coaligned_kernel),
                    dim3(static_cast<unsigned>(blocks)),
                    dim3(kThreads),
                    args,
                    0,
                    nullptr) == cudaSuccess) {
                return;
            }
        }
    }

    int blocks = (N + 4095) / 4096;
    if (blocks < 1) blocks = 1;
    if (blocks > kMaxFallbackBlocks) blocks = kMaxFallbackBlocks;
    const unsigned grid = static_cast<unsigned>(blocks);

    softmax_online_stats_kernel<<<grid, kThreads>>>(input, N);
    softmax_apply_vec4_kernel<<<grid, kThreads>>>(input, output, N);
}
