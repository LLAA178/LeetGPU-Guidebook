#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace {

#ifndef SA_FORCE_DIRECT
#define SA_FORCE_DIRECT 0
#endif

constexpr int kWarp = 32;
constexpr unsigned kFullMask = 0xffffffffu;
constexpr int kThreads = 256;
constexpr int kWarpsPerBlock = kThreads / kWarp;
constexpr int kSmemOutLimit = 8192;     // 32 KiB shared memory output table
constexpr int kMaxBuckets = 64;
constexpr int kMaxBucketedN = 2000000;  // Constraint max N = 2,000,000 (8 MB static .bss)

// Compact 8.00 MB static .bss (1-arg `__launch_bounds__` everywhere!)
__device__ uint32_t g_perm[kMaxBucketedN];
__device__ int g_bucket_cnt[kMaxBuckets];
__device__ int g_bucket_off[kMaxBuckets];
__device__ int g_bucket_end[kMaxBuckets];
__device__ unsigned int g_hist_retired = 0u;
__device__ unsigned int g_warp_ticket = 0u;

__device__ __forceinline__ int warp_inclusive_scan_int(int val, int lane) {
    #pragma unroll
    for (int offset = 1; offset < kWarp; offset <<= 1) {
        const int prev = __shfl_up_sync(kFullMask, val, offset);
        if (lane >= offset) {
            val += prev;
        }
    }
    return val;
}

// ============================================================================
// Fast 4x-float4 Zero Kernel + Fused Bucket-State Reset (saves 1 launch!)
// ============================================================================
__global__ __launch_bounds__(kThreads) void zero_output_vec4_kernel(
    float4* __restrict__ out4,
    size_t n_vec4,
    float* __restrict__ out_tail,
    size_t tail_start,
    size_t total_elems,
    int reset_num_buckets) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * kThreads + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * kThreads;
    const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    if (blockIdx.x == 0u && reset_num_buckets > 0) {
        const int tid = static_cast<int>(threadIdx.x);
        if (tid < reset_num_buckets) {
            g_bucket_cnt[tid] = 0;
        }
        if (tid == 0) {
            g_hist_retired = 0u;
            g_warp_ticket = 0u;
        }
    }

    size_t i = gid;
    const size_t unroll4_end = (n_vec4 >= 3 * stride) ? (n_vec4 - 3 * stride) : 0;
    for (; i < unroll4_end; i += 4 * stride) {
        out4[i] = z;
        out4[i + stride] = z;
        out4[i + 2 * stride] = z;
        out4[i + 3 * stride] = z;
    }
    for (; i < n_vec4; i += stride) {
        out4[i] = z;
    }

    if (blockIdx.x == 0u) {
        for (size_t t = tail_start + threadIdx.x; t < total_elems; t += kThreads) {
            out_tail[t] = 0.0f;
        }
    }
}

__global__ __launch_bounds__(kThreads) void zero_output_scalar_kernel(
    float* __restrict__ out,
    size_t total_elems,
    int reset_num_buckets) {
    if (blockIdx.x == 0u && reset_num_buckets > 0) {
        const int tid = static_cast<int>(threadIdx.x);
        if (tid < reset_num_buckets) {
            g_bucket_cnt[tid] = 0;
        }
        if (tid == 0) {
            g_hist_retired = 0u;
            g_warp_ticket = 0u;
        }
    }

    const size_t gid = static_cast<size_t>(blockIdx.x) * kThreads + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * kThreads;
    for (size_t i = gid; i < total_elems; i += stride) {
        out[i] = 0.0f;
    }
}

// ============================================================================
// Path 1 (`M * D <= 8,192`, `<= 32 KiB`): Shared-Memory Privatized Accumulation
// ============================================================================
__global__ __launch_bounds__(kThreads) void scatter_add_smem_privatized_kernel(
    const float* __restrict__ src,
    const int* __restrict__ index,
    float* __restrict__ output,
    int N,
    int D,
    int M,
    bool vec4_aligned) {
    __shared__ float s_out[kSmemOutLimit];

    const int tid = static_cast<int>(threadIdx.x);
    const int out_elems = M * D;

    for (int i = tid; i < out_elems; i += kThreads) {
        s_out[i] = 0.0f;
    }
    __syncthreads();

    if (vec4_aligned && D >= 4) {
        const int D4 = D >> 2;
        const float4* __restrict__ src4 = reinterpret_cast<const float4*>(src);

        if (D >= 64) {
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int global_warp = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp;
            const int warp_stride = static_cast<int>(gridDim.x) * kWarpsPerBlock;
            for (int r = global_warp; r < N; r += warp_stride) {
                int dst = 0;
                if (lane == 0) dst = __ldg(&index[r]);
                dst = __shfl_sync(kFullMask, dst, 0);
                if (dst >= 0 && dst < M) {
                    const size_t s_base4 = static_cast<size_t>(r) * static_cast<size_t>(D4);
                    float* s_dst = s_out + dst * D;
                    for (int c4 = lane; c4 < D4; c4 += kWarp) {
                        const float4 v = __ldg(&src4[s_base4 + c4]);
                        const int c0 = c4 << 2;
                        atomicAdd(&s_dst[c0 + 0], v.x);
                        atomicAdd(&s_dst[c0 + 1], v.y);
                        atomicAdd(&s_dst[c0 + 2], v.z);
                        atomicAdd(&s_dst[c0 + 3], v.w);
                    }
                }
            }
        } else {
            const size_t total4 = static_cast<size_t>(N) * static_cast<size_t>(D4);
            const size_t stride = static_cast<size_t>(gridDim.x) * kThreads;
            for (size_t idx4 = static_cast<size_t>(blockIdx.x) * kThreads + tid;
                 idx4 < total4;
                 idx4 += stride) {
                const int r = static_cast<int>(idx4 / static_cast<size_t>(D4));
                const int c0 = static_cast<int>(idx4 % static_cast<size_t>(D4)) << 2;
                const int dst = __ldg(&index[r]);
                if (dst >= 0 && dst < M) {
                    const float4 v = __ldg(&src4[idx4]);
                    float* s_dst = s_out + dst * D + c0;
                    atomicAdd(&s_dst[0], v.x);
                    atomicAdd(&s_dst[1], v.y);
                    atomicAdd(&s_dst[2], v.z);
                    atomicAdd(&s_dst[3], v.w);
                }
            }
        }
    } else {
        const size_t total = static_cast<size_t>(N) * static_cast<size_t>(D);
        const size_t stride = static_cast<size_t>(gridDim.x) * kThreads;
        for (size_t idx = static_cast<size_t>(blockIdx.x) * kThreads + tid;
             idx < total;
             idx += stride) {
            const int r = static_cast<int>(idx / static_cast<size_t>(D));
            const int c = static_cast<int>(idx % static_cast<size_t>(D));
            const int dst = __ldg(&index[r]);
            if (dst >= 0 && dst < M) {
                atomicAdd(&s_out[dst * D + c], __ldg(&src[idx]));
            }
        }
    }
    __syncthreads();

    for (int i = tid; i < out_elems; i += kThreads) {
        const float val = s_out[i];
        if (val != 0.0f) {
            atomicAdd(&output[i], val);
        }
    }
}

// ============================================================================
// Path 2: Fused L2-Sliced Destination Bucketing + 32-Bit Packed `(dst, src)`
//         + 4-Row Unrolled Parallel MLP Scatter!
// - Fuses `bucket_prefix_sum` into the last retiring block of `bucket_histogram`
//   (total pipeline drops from 6 kernel launches down to 4!).
// - Packs `(dst_local << 21) | src_row` into 32-bit `g_perm[i]` whenever
//   `rows_per_bucket <= 2048` (covers `M = 50,000` with 25 1.0-MiB L2 slices!),
//   COMPLETELY ELIMINATING the 32 MB cache-missed random `index[src_row]` gather!
// - Unrolls 4 source rows in parallel per warp step (`64 B` in flight/thread)!
// ============================================================================
__global__ __launch_bounds__(kThreads) void bucket_histogram_fused_prefix_kernel(
    const int* __restrict__ index,
    int N,
    int M,
    int rows_per_bucket,
    int num_buckets) {
    __shared__ int s_cnt[kMaxBuckets];
    __shared__ bool s_is_last;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < num_buckets) {
        s_cnt[tid] = 0;
    }
    __syncthreads();

    const int stride = static_cast<int>(gridDim.x) * kThreads;
    for (int i = static_cast<int>(blockIdx.x) * kThreads + tid; i < N; i += stride) {
        const int dst = __ldg(&index[i]);
        if (dst >= 0 && dst < M) {
            int b = dst / rows_per_bucket;
            if (b >= num_buckets) b = num_buckets - 1;
            atomicAdd(&s_cnt[b], 1);
        }
    }
    __syncthreads();

    if (tid < num_buckets) {
        const int c = s_cnt[tid];
        if (c > 0) {
            atomicAdd(&g_bucket_cnt[tid], c);
        }
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence();
        const unsigned int prev = atomicAdd(&g_hist_retired, 1u);
        s_is_last = (prev + 1u == gridDim.x);
    }
    __syncthreads();

    if (s_is_last) {
        __threadfence();
        if (tid < kWarp) {
            const int lane = tid;
            const int c0 = (lane < num_buckets)
                               ? static_cast<const volatile int*>(g_bucket_cnt)[lane]
                               : 0;
            const int inc0 = warp_inclusive_scan_int(c0, lane);
            if (lane < num_buckets) {
                g_bucket_off[lane] = inc0 - c0;
                g_bucket_end[lane] = inc0;
            }
            const int sum0 = __shfl_sync(kFullMask, inc0, 31);
            int total = sum0;
            if (num_buckets > 32) {
                const int b1 = 32 + lane;
                const int c1 = (b1 < num_buckets)
                                   ? static_cast<const volatile int*>(g_bucket_cnt)[b1]
                                   : 0;
                const int inc1 = warp_inclusive_scan_int(c1, lane);
                if (b1 < num_buckets) {
                    g_bucket_off[b1] = sum0 + inc1 - c1;
                    g_bucket_end[b1] = sum0 + inc1;
                }
                total = sum0 + __shfl_sync(kFullMask, inc1, 31);
            }
            if (lane == 0) {
                g_bucket_cnt[0] = total;
            }
        }
    }
}

__global__ __launch_bounds__(kThreads) void bucket_scatter_perm_kernel(
    const int* __restrict__ index,
    int N,
    int M,
    int rows_per_bucket,
    int num_buckets,
    bool pack_dst) {
    __shared__ int s_cnt[kMaxBuckets];
    __shared__ int s_base[kMaxBuckets];

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < num_buckets) {
        s_cnt[tid] = 0;
    }
    __syncthreads();

    const int start = static_cast<int>(blockIdx.x) * kThreads * 4;
    int end = start + kThreads * 4;
    if (end > N) end = N;

    uint32_t local_payload[4];
    int local_b[4];
    int local_pos[4];

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = start + k * kThreads + tid;
        int b = -1;
        int pos = 0;
        uint32_t payload = 0u;
        if (i < end) {
            const int dst = __ldg(&index[i]);
            if (dst >= 0 && dst < M) {
                b = dst / rows_per_bucket;
                if (b >= num_buckets) b = num_buckets - 1;
                pos = atomicAdd(&s_cnt[b], 1);
                if (pack_dst) {
                    const uint32_t dst_local = static_cast<uint32_t>(dst - b * rows_per_bucket);
                    payload = (dst_local << 21) | static_cast<uint32_t>(i);
                } else {
                    payload = static_cast<uint32_t>(i);
                }
            }
        }
        local_payload[k] = payload;
        local_b[k] = b;
        local_pos[k] = pos;
    }
    __syncthreads();

    if (tid < num_buckets) {
        const int cnt = s_cnt[tid];
        s_base[tid] = (cnt > 0) ? atomicAdd(&g_bucket_off[tid], cnt) : 0;
    }
    __syncthreads();

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int b = local_b[k];
        if (b >= 0) {
            g_perm[s_base[b] + local_pos[k]] = local_payload[k];
        }
    }
}

__device__ __forceinline__ int find_bucket_smem(const int* s_end, int num_buckets, int ticket) {
    int lo = 0;
    int hi = num_buckets - 1;
    #pragma unroll
    for (int s = 0; s < 6; ++s) {
        const int mid = (lo + hi) >> 1;
        if (ticket >= s_end[mid]) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// 4-Row Unrolled Parallel MLP D==128 (`512 B` row) Bucketed Scatter Kernel!
__global__ __launch_bounds__(kThreads) void scatter_add_perm_d128_vec4_kernel(
    const float4* __restrict__ src4,
    const int* __restrict__ index,
    float* __restrict__ output,
    int rows_per_bucket,
    int num_buckets,
    bool pack_dst) {
    __shared__ int s_end[kMaxBuckets];

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < num_buckets) {
        s_end[tid] = g_bucket_end[tid];
    }
    __syncthreads();

    const int valid_n = g_bucket_cnt[0];
    const int lane = tid & 31;

    while (true) {
        int base_ticket = 0;
        if (lane == 0) {
            base_ticket = static_cast<int>(atomicAdd(&g_warp_ticket, 32u));
        }
        base_ticket = __shfl_sync(kFullMask, base_ticket, 0);
        if (base_ticket >= valid_n) {
            break;
        }

        const int end_ticket = ((base_ticket + 32) < valid_n) ? (base_ticket + 32) : valid_n;
        int t = base_ticket;

        // Fast 4-row unrolled MLP loop (`64 B` of `src4` in flight per thread!)
        for (; t + 3 < end_ticket; t += 4) {
            int s_row_lane = 0;
            int d_row_lane = 0;
            if (lane < 4) {
                const int tk = t + lane;
                const uint32_t p = g_perm[tk];
                if (pack_dst) {
                    const int b = find_bucket_smem(s_end, num_buckets, tk);
                    s_row_lane = static_cast<int>(p & 0x1fffffu);
                    d_row_lane = b * rows_per_bucket + static_cast<int>(p >> 21);
                } else {
                    s_row_lane = static_cast<int>(p);
                    d_row_lane = __ldg(&index[s_row_lane]);
                }
            }

            const int sr0 = __shfl_sync(kFullMask, s_row_lane, 0);
            const int dr0 = __shfl_sync(kFullMask, d_row_lane, 0);
            const int sr1 = __shfl_sync(kFullMask, s_row_lane, 1);
            const int dr1 = __shfl_sync(kFullMask, d_row_lane, 1);
            const int sr2 = __shfl_sync(kFullMask, s_row_lane, 2);
            const int dr2 = __shfl_sync(kFullMask, d_row_lane, 2);
            const int sr3 = __shfl_sync(kFullMask, s_row_lane, 3);
            const int dr3 = __shfl_sync(kFullMask, d_row_lane, 3);

            // Issue all 4 512B coalesced row loads UPFRONT to saturate GDDR6 read queue!
            const float4 v0 = __ldg(&src4[(static_cast<size_t>(sr0) << 5) + lane]);
            const float4 v1 = __ldg(&src4[(static_cast<size_t>(sr1) << 5) + lane]);
            const float4 v2 = __ldg(&src4[(static_cast<size_t>(sr2) << 5) + lane]);
            const float4 v3 = __ldg(&src4[(static_cast<size_t>(sr3) << 5) + lane]);

            float* p0 = output + (static_cast<size_t>(dr0) << 7) + (lane << 2);
            atomicAdd(&p0[0], v0.x); atomicAdd(&p0[1], v0.y);
            atomicAdd(&p0[2], v0.z); atomicAdd(&p0[3], v0.w);

            float* p1 = output + (static_cast<size_t>(dr1) << 7) + (lane << 2);
            atomicAdd(&p1[0], v1.x); atomicAdd(&p1[1], v1.y);
            atomicAdd(&p1[2], v1.z); atomicAdd(&p1[3], v1.w);

            float* p2 = output + (static_cast<size_t>(dr2) << 7) + (lane << 2);
            atomicAdd(&p2[0], v2.x); atomicAdd(&p2[1], v2.y);
            atomicAdd(&p2[2], v2.z); atomicAdd(&p2[3], v2.w);

            float* p3 = output + (static_cast<size_t>(dr3) << 7) + (lane << 2);
            atomicAdd(&p3[0], v3.x); atomicAdd(&p3[1], v3.y);
            atomicAdd(&p3[2], v3.z); atomicAdd(&p3[3], v3.w);
        }

        for (; t < end_ticket; ++t) {
            int sr = 0, dr = 0;
            if (lane == 0) {
                const uint32_t p = g_perm[t];
                if (pack_dst) {
                    const int b = find_bucket_smem(s_end, num_buckets, t);
                    sr = static_cast<int>(p & 0x1fffffu);
                    dr = b * rows_per_bucket + static_cast<int>(p >> 21);
                } else {
                    sr = static_cast<int>(p);
                    dr = __ldg(&index[sr]);
                }
            }
            sr = __shfl_sync(kFullMask, sr, 0);
            dr = __shfl_sync(kFullMask, dr, 0);
            const float4 v = __ldg(&src4[(static_cast<size_t>(sr) << 5) + lane]);
            float* dst_ptr = output + (static_cast<size_t>(dr) << 7) + (lane << 2);
            atomicAdd(&dst_ptr[0], v.x); atomicAdd(&dst_ptr[1], v.y);
            atomicAdd(&dst_ptr[2], v.z); atomicAdd(&dst_ptr[3], v.w);
        }
    }
}

__global__ __launch_bounds__(kThreads) void scatter_add_perm_general_kernel(
    const float* __restrict__ src,
    const int* __restrict__ index,
    float* __restrict__ output,
    int D,
    int rows_per_bucket,
    int num_buckets,
    bool pack_dst,
    bool vec4_aligned) {
    __shared__ int s_end[kMaxBuckets];

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < num_buckets) {
        s_end[tid] = g_bucket_end[tid];
    }
    __syncthreads();

    const int valid_n = g_bucket_cnt[0];
    const int lane = tid & 31;

    while (true) {
        int base_ticket = 0;
        if (lane == 0) {
            base_ticket = static_cast<int>(atomicAdd(&g_warp_ticket, 16u));
        }
        base_ticket = __shfl_sync(kFullMask, base_ticket, 0);
        if (base_ticket >= valid_n) {
            break;
        }

        const int end_ticket = ((base_ticket + 16) < valid_n) ? (base_ticket + 16) : valid_n;
        for (int t = base_ticket; t < end_ticket; ++t) {
            int src_row = 0;
            int dst_row = 0;
            if (lane == 0) {
                const uint32_t p = g_perm[t];
                if (pack_dst) {
                    const int b = find_bucket_smem(s_end, num_buckets, t);
                    src_row = static_cast<int>(p & 0x1fffffu);
                    dst_row = b * rows_per_bucket + static_cast<int>(p >> 21);
                } else {
                    src_row = static_cast<int>(p);
                    dst_row = __ldg(&index[src_row]);
                }
            }
            src_row = __shfl_sync(kFullMask, src_row, 0);
            dst_row = __shfl_sync(kFullMask, dst_row, 0);

            if (vec4_aligned) {
                const int D4 = D >> 2;
                const float4* src4 = reinterpret_cast<const float4*>(src) +
                                     static_cast<size_t>(src_row) * static_cast<size_t>(D4);
                float* dst_base = output + static_cast<size_t>(dst_row) * static_cast<size_t>(D);
                for (int c4 = lane; c4 < D4; c4 += kWarp) {
                    const float4 v = __ldg(&src4[c4]);
                    const int c0 = c4 << 2;
                    atomicAdd(&dst_base[c0 + 0], v.x);
                    atomicAdd(&dst_base[c0 + 1], v.y);
                    atomicAdd(&dst_base[c0 + 2], v.z);
                    atomicAdd(&dst_base[c0 + 3], v.w);
                }
            } else {
                const float* src_base = src + static_cast<size_t>(src_row) * static_cast<size_t>(D);
                float* dst_base = output + static_cast<size_t>(dst_row) * static_cast<size_t>(D);
                for (int c = lane; c < D; c += kWarp) {
                    atomicAdd(&dst_base[c], __ldg(&src_base[c]));
                }
            }
        }
    }
}

// ============================================================================
// Path 3: Direct Warp-Cooperative / Elementwise Scatter (L2-Resident Output <= 3 MiB)
// ============================================================================
__global__ __launch_bounds__(kThreads) void scatter_add_direct_warp_vec4_kernel(
    const float4* __restrict__ src4,
    const int* __restrict__ index,
    float* __restrict__ output,
    int N,
    int D4,
    int M) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int global_warp = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp;
    const int total_warps = static_cast<int>(gridDim.x) * kWarpsPerBlock;

    for (int r = global_warp; r < N; r += total_warps) {
        int dst = 0;
        if (lane == 0) {
            dst = __ldg(&index[r]);
        }
        dst = __shfl_sync(kFullMask, dst, 0);
        if (dst >= 0 && dst < M) {
            const float4* src_row4 = src4 + static_cast<size_t>(r) * static_cast<size_t>(D4);
            float* dst_row = output + static_cast<size_t>(dst) * static_cast<size_t>(D4 << 2);
            for (int c4 = lane; c4 < D4; c4 += kWarp) {
                const float4 v = __ldg(&src_row4[c4]);
                const int c0 = c4 << 2;
                atomicAdd(&dst_row[c0 + 0], v.x);
                atomicAdd(&dst_row[c0 + 1], v.y);
                atomicAdd(&dst_row[c0 + 2], v.z);
                atomicAdd(&dst_row[c0 + 3], v.w);
            }
        }
    }
}

__global__ __launch_bounds__(kThreads) void scatter_add_direct_scalar_kernel(
    const float* __restrict__ src,
    const int* __restrict__ index,
    float* __restrict__ output,
    int N,
    int D,
    int M) {
    if (D >= 32) {
        const int warp = static_cast<int>(threadIdx.x) >> 5;
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const int global_warp = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp;
        const int total_warps = static_cast<int>(gridDim.x) * kWarpsPerBlock;

        for (int r = global_warp; r < N; r += total_warps) {
            int dst = 0;
            if (lane == 0) dst = __ldg(&index[r]);
            dst = __shfl_sync(kFullMask, dst, 0);
            if (dst >= 0 && dst < M) {
                const float* src_row = src + static_cast<size_t>(r) * static_cast<size_t>(D);
                float* dst_row = output + static_cast<size_t>(dst) * static_cast<size_t>(D);
                for (int c = lane; c < D; c += kWarp) {
                    atomicAdd(&dst_row[c], __ldg(&src_row[c]));
                }
            }
        }
    } else {
        const size_t total = static_cast<size_t>(N) * static_cast<size_t>(D);
        const size_t stride = static_cast<size_t>(gridDim.x) * kThreads;
        for (size_t gid = static_cast<size_t>(blockIdx.x) * kThreads + threadIdx.x;
             gid < total;
             gid += stride) {
            const int r = static_cast<int>(gid / static_cast<size_t>(D));
            const int c = static_cast<int>(gid % static_cast<size_t>(D));
            const int dst = __ldg(&index[r]);
            if (dst >= 0 && dst < M) {
                atomicAdd(&output[static_cast<size_t>(dst) * static_cast<size_t>(D) + c],
                          __ldg(&src[gid]));
            }
        }
    }
}

inline bool is_aligned_16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

inline void zero_output_fast(float* output, size_t total_elems, int reset_num_buckets) {
    if (is_aligned_16(output) && total_elems >= 4) {
        const size_t n_vec4 = total_elems >> 2;
        const size_t tail_start = n_vec4 << 2;
        int blocks = static_cast<int>((n_vec4 + kThreads * 4 - 1) / (kThreads * 4));
        if (blocks < 1) blocks = 1;
        if (blocks > 640) blocks = 640;
        zero_output_vec4_kernel<<<static_cast<unsigned>(blocks), kThreads>>>(
            reinterpret_cast<float4*>(output), n_vec4, output, tail_start, total_elems,
            reset_num_buckets);
    } else {
        int blocks = static_cast<int>((total_elems + kThreads * 4 - 1) / (kThreads * 4));
        if (blocks < 1) blocks = 1;
        if (blocks > 640) blocks = 640;
        zero_output_scalar_kernel<<<static_cast<unsigned>(blocks), kThreads>>>(
            output, total_elems, reset_num_buckets);
    }
}

}  // namespace

// src, index, output are device pointers
extern "C" void solve(const float* src, const int* index, float* output, int N, int D, int M) {
    if (M <= 0 || D <= 0) {
        return;
    }

    const size_t out_elems = static_cast<size_t>(M) * static_cast<size_t>(D);
    const size_t out_bytes = out_elems * sizeof(float);
    const bool vec4_aligned = ((D & 3) == 0) && is_aligned_16(src) && is_aligned_16(output);

    const bool use_bucketed = (!SA_FORCE_DIRECT &&
                               out_elems > static_cast<size_t>(kSmemOutLimit) &&
                               out_bytes > (3u * 1024u * 1024u) &&
                               D >= 32 &&
                               N >= 16384 &&
                               N <= kMaxBucketedN);

    int num_buckets = 0;
    int rows_per_bucket = 1;
    bool pack_dst = false;
    if (use_bucketed) {
        // Target ~512 KiB output slice per bucket (`<= 1024` rows when `D >= 128`) so BOTH
        // deep 100% L2 residency AND 32-bit `(dst_local << 21) | src_row` packing hold!
        constexpr size_t kTargetSliceBytes = 524288u;
        num_buckets = static_cast<int>((out_bytes + kTargetSliceBytes - 1) / kTargetSliceBytes);
        if (num_buckets < 2) num_buckets = 2;
        if (num_buckets > kMaxBuckets) num_buckets = kMaxBuckets;
        rows_per_bucket = (M + num_buckets - 1) / num_buckets;
        pack_dst = (rows_per_bucket <= 2048);
    }

    zero_output_fast(output, out_elems, num_buckets);

    if (N <= 0) {
        return;
    }

    if (out_elems <= static_cast<size_t>(kSmemOutLimit)) {
        const size_t work = static_cast<size_t>(N) * static_cast<size_t>(D);
        int blocks = static_cast<int>((work + kThreads * 8 - 1) / (kThreads * 8));
        if (blocks < 1) blocks = 1;
        if (blocks > 160) blocks = 160;
        scatter_add_smem_privatized_kernel<<<static_cast<unsigned>(blocks), kThreads>>>(
            src, index, output, N, D, M, vec4_aligned);
        return;
    }

    if (use_bucketed) {
        int hist_blocks = (N + kThreads * 4 - 1) / (kThreads * 4);
        if (hist_blocks < 1) hist_blocks = 1;
        if (hist_blocks > 320) hist_blocks = 320;
        bucket_histogram_fused_prefix_kernel<<<static_cast<unsigned>(hist_blocks), kThreads>>>(
            index, N, M, rows_per_bucket, num_buckets);

        const int scatter_blocks = (N + kThreads * 4 - 1) / (kThreads * 4);
        bucket_scatter_perm_kernel<<<static_cast<unsigned>(scatter_blocks), kThreads>>>(
            index, N, M, rows_per_bucket, num_buckets, pack_dst);

        if (vec4_aligned && D == 128) {
            scatter_add_perm_d128_vec4_kernel<<<160u, kThreads>>>(
                reinterpret_cast<const float4*>(src), index, output,
                rows_per_bucket, num_buckets, pack_dst);
        } else {
            scatter_add_perm_general_kernel<<<160u, kThreads>>>(
                src, index, output, D, rows_per_bucket, num_buckets, pack_dst, vec4_aligned);
        }
        return;
    }

    if (vec4_aligned && D >= 32) {
        int blocks = (N + kWarpsPerBlock - 1) / kWarpsPerBlock;
        if (blocks > 1280) blocks = 1280;
        scatter_add_direct_warp_vec4_kernel<<<static_cast<unsigned>(blocks), kThreads>>>(
            reinterpret_cast<const float4*>(src), index, output, N, D >> 2, M);
    } else {
        const size_t total = static_cast<size_t>(N) * static_cast<size_t>(D);
        int blocks = (D >= 32)
                         ? ((N + kWarpsPerBlock - 1) / kWarpsPerBlock)
                         : static_cast<int>((total + kThreads - 1) / kThreads);
        if (blocks < 1) blocks = 1;
        if (blocks > 1280) blocks = 1280;
        scatter_add_direct_scalar_kernel<<<static_cast<unsigned>(blocks), kThreads>>>(
            src, index, output, N, D, M);
    }
}
