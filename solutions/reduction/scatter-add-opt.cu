#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace {

constexpr int kWarp = 32;
constexpr unsigned kFullMask = 0xffffffffu;
constexpr int kThreads = 256;
constexpr int kWarpsPerBlock = kThreads / kWarp;
constexpr int kSmemOutLimit = 8192;      // 32 KiB shared memory output table
constexpr int kMaxSlices = 1024;         // Up to 1,024 L2/smem destination slices (65,536 rows @ 64 rows/slice!)
constexpr int kMaxBucketedN = 2000000;   // Constraint max N = 2,000,000 (8.00 MB static .bss)

// Compact 8.01 MB static .bss (zero cudaMalloc, 1-arg `__launch_bounds__` everywhere!)
__device__ uint32_t g_perm[kMaxBucketedN];
__device__ int g_bucket_cnt[kMaxSlices];
__device__ int g_bucket_start[kMaxSlices];
__device__ int g_bucket_off[kMaxSlices];
__device__ int g_bucket_end[kMaxSlices];
__device__ unsigned int g_hist_retired = 0u;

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

__device__ __forceinline__ void store_cs_float4(float4* ptr, float4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
#else
    *ptr = v;
#endif
}

// ============================================================================
// Fast 4x-float4 Zero Kernel (ONLY used when NOT running smem-slice direct write!)
// ============================================================================
__global__ __launch_bounds__(kThreads) void zero_output_vec4_kernel(
    float4* __restrict__ out4,
    size_t n_vec4,
    float* __restrict__ out_tail,
    size_t tail_start,
    size_t total_elems) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * kThreads + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * kThreads;
    const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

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
    size_t total_elems) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * kThreads + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * kThreads;
    for (size_t i = gid; i < total_elems; i += stride) {
        out[i] = 0.0f;
    }
}

__global__ __launch_bounds__(kThreads) void reset_bucket_state_kernel(int num_buckets) {
    const int tid = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
    if (tid < num_buckets) {
        g_bucket_cnt[tid] = 0;
    }
    if (tid == 0) {
        g_hist_retired = 0u;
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
// Path 2 (Zero-Global-Atomic Shared-Memory Slice Gather & Direct `float4` Write!):
// - Partitions `M` destination rows into `num_buckets <= 1,024` disjoint slices
//   (e.g. `rows_per_bucket = 64` for `D = 128, M = 50,000` -> `782` slices of `32 KiB`!).
// - Kernel A (`bucket_histogram_fused_prefix_kernel`): builds `g_bucket_cnt[0..B-1]`
//   in `4 KiB` shared memory and computes `g_bucket_start / g_bucket_off / g_bucket_end`
//   in the last retiring block (`8` warps parallel prefix sum over up to `1,024` buckets!).
// - Kernel B (`bucket_scatter_perm_kernel`): scatters packed `(dst_local << 21) | src_row`
//   into `g_perm[0..valid_n-1]` (single sequential write, 0 reads of `src`!).
// - Kernel C (`scatter_add_smem_slice_d128_vec4_kernel` / `scatter_add_smem_slice_general_kernel`):
//   1 CTA owns 1 disjoint destination slice `b = blockIdx.x`!
//   * Zeroes `s_out` in shared memory (ELIMINATING global `zero_output_fast` launch & `25.6 MB` DRAM write!).
//   * Gathers `src` rows belonging to slice `b` with 4-row unrolled `float4` MLP loads,
//     accumulates into bank-conflict-free shared memory `s_plane[4][64][32]` (`lane` -> bank `lane`!),
//     and writes the finished slice to `output` ONCE with coalesced `st.global.cs.v4.f32`
//     (**ZERO global `atomicAdd`s across the entire `512 MB` gather!**)!
// ============================================================================
__global__ __launch_bounds__(kThreads) void bucket_histogram_fused_prefix_kernel(
    const int* __restrict__ index,
    int N,
    int M,
    int rows_per_bucket,
    int num_buckets,
    int shift_bits) {
    __shared__ int s_cnt[kMaxSlices];
    __shared__ int s_warp_sum[32];
    __shared__ bool s_is_last;

    const int tid = static_cast<int>(threadIdx.x);
    for (int b = tid; b < num_buckets; b += kThreads) {
        s_cnt[b] = 0;
    }
    __syncthreads();

    const int stride = static_cast<int>(gridDim.x) * kThreads;
    if (shift_bits > 0) {
        const int4* idx4 = reinterpret_cast<const int4*>(index);
        const int n4 = ((reinterpret_cast<uintptr_t>(index) & 15u) == 0u) ? (N >> 2) : 0;
        for (int i4 = static_cast<int>(blockIdx.x) * kThreads + tid; i4 < n4; i4 += stride) {
            const int4 v = __ldg(&idx4[i4]);
            if (static_cast<unsigned>(v.x) < static_cast<unsigned>(M)) atomicAdd(&s_cnt[v.x >> shift_bits], 1);
            if (static_cast<unsigned>(v.y) < static_cast<unsigned>(M)) atomicAdd(&s_cnt[v.y >> shift_bits], 1);
            if (static_cast<unsigned>(v.z) < static_cast<unsigned>(M)) atomicAdd(&s_cnt[v.z >> shift_bits], 1);
            if (static_cast<unsigned>(v.w) < static_cast<unsigned>(M)) atomicAdd(&s_cnt[v.w >> shift_bits], 1);
        }
        if (blockIdx.x == 0u) {
            for (int i = (n4 << 2) + tid; i < N; i += kThreads) {
                const int dst = __ldg(&index[i]);
                if (dst >= 0 && dst < M) {
                    atomicAdd(&s_cnt[dst >> shift_bits], 1);
                }
            }
        }
    } else {
        for (int i = static_cast<int>(blockIdx.x) * kThreads + tid; i < N; i += stride) {
            const int dst = __ldg(&index[i]);
            if (dst >= 0 && dst < M) {
                int b = dst / rows_per_bucket;
                if (b >= num_buckets) b = num_buckets - 1;
                atomicAdd(&s_cnt[b], 1);
            }
        }
    }
    __syncthreads();

    for (int b = tid; b < num_buckets; b += kThreads) {
        const int c = s_cnt[b];
        if (c > 0) {
            atomicAdd(&g_bucket_cnt[b], c);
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
        // Parallel prefix sum across up to 1,024 buckets using 256 threads (4 chunks of 256 or 32 chunks of 32)
        const int lane = tid & 31;
        const int warp = tid >> 5;  // 0..7
        int running = 0;
        for (int base = 0; base < num_buckets; base += kThreads) {
            const int b = base + tid;
            const int c = (b < num_buckets)
                              ? static_cast<const volatile int*>(g_bucket_cnt)[b]
                              : 0;
            const int inc = warp_inclusive_scan_int(c, lane);
            if (lane == 31) {
                s_warp_sum[warp] = inc;
            }
            __syncthreads();
            if (warp == 0) {
                const int ws = (lane < kWarpsPerBlock) ? s_warp_sum[lane] : 0;
                const int winc = warp_inclusive_scan_int(ws, lane);
                if (lane < kWarpsPerBlock) {
                    s_warp_sum[lane] = winc - ws;
                    if (lane == kWarpsPerBlock - 1) {
                        s_warp_sum[kWarpsPerBlock] = winc;
                    }
                }
            }
            __syncthreads();
            const int off = running + s_warp_sum[warp] + (inc - c);
            if (b < num_buckets) {
                g_bucket_start[b] = off;
                g_bucket_off[b] = off;
                g_bucket_end[b] = off + c;
            }
            running += s_warp_sum[kWarpsPerBlock];
            __syncthreads();
        }
    }
}

__global__ __launch_bounds__(kThreads) void bucket_scatter_perm_kernel(
    const int* __restrict__ index,
    int N,
    int M,
    int rows_per_bucket,
    int num_buckets,
    int shift_bits,
    bool pack_dst) {
    __shared__ int s_cnt[kMaxSlices];
    __shared__ int s_base[kMaxSlices];

    const int tid = static_cast<int>(threadIdx.x);
    for (int b = tid; b < num_buckets; b += kThreads) {
        s_cnt[b] = 0;
    }
    __syncthreads();

    const int start = static_cast<int>(blockIdx.x) * kThreads * 4;
    int end = start + kThreads * 4;
    if (end > N) end = N;

    uint32_t local_payload[4];
    int16_t local_b[4];
    int local_pos[4];

    const int mask_local = (shift_bits > 0) ? ((1 << shift_bits) - 1) : 0;

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = start + k * kThreads + tid;
        int b = -1;
        int pos = 0;
        uint32_t payload = 0u;
        if (i < end) {
            const int dst = __ldg(&index[i]);
            if (dst >= 0 && dst < M) {
                int dst_local = 0;
                if (shift_bits > 0) {
                    b = dst >> shift_bits;
                    dst_local = dst & mask_local;
                } else {
                    b = dst / rows_per_bucket;
                    if (b >= num_buckets) b = num_buckets - 1;
                    dst_local = dst - b * rows_per_bucket;
                }
                pos = atomicAdd(&s_cnt[b], 1);
                if (pack_dst) {
                    payload = (static_cast<uint32_t>(dst_local) << 21) | static_cast<uint32_t>(i);
                } else {
                    payload = static_cast<uint32_t>(i);
                }
            }
        }
        local_payload[k] = payload;
        local_b[k] = static_cast<int16_t>(b);
        local_pos[k] = pos;
    }
    __syncthreads();

    for (int b = tid; b < num_buckets; b += kThreads) {
        const int cnt = s_cnt[b];
        s_base[b] = (cnt > 0) ? atomicAdd(&g_bucket_off[b], cnt) : 0;
    }
    __syncthreads();

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int b = static_cast<int>(local_b[k]);
        if (b >= 0) {
            g_perm[s_base[b] + local_pos[k]] = local_payload[k];
        }
    }
}

// ============================================================================
// Dedicated Zero-Bank-Conflict Shared-Memory Slice Kernel for `D == 128` (`rows_per_slice == 64`):
// - `s_plane[4][64][32]` = `32.00 KiB` shared memory -> **2 blocks/SM = 80 active blocks**!
// - Within each warp, `lane` (`0..31`) ONLY touches `s_plane[0..3][dr][lane]` (bank `lane`),
//   giving **1-way conflict-free shared-memory atomicAdd** across all 32 lanes!
// - Zeroes `s_plane` on-chip and writes `[64, 128]` output directly via `st.global.cs.v4.f32`
//   (eliminates BOTH `zero_output_fast` and ALL global `atomicAdd`s!).
// ============================================================================
__global__ __launch_bounds__(kThreads, 2) void scatter_add_smem_slice_d128_vec4_kernel(
    const float4* __restrict__ src4,
    const int* __restrict__ index,
    float4* __restrict__ out4,
    int M,
    bool pack_dst) {
    __shared__ float s_plane[4][64][32];  // 32,768 bytes exact!

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31
    const int slice_id = static_cast<int>(blockIdx.x);
    const int row_base = slice_id * 64;
    if (row_base >= M) {
        return;
    }

    float* s_flat = &s_plane[0][0][0];
    #pragma unroll
    for (int u = 0; u < 32; ++u) {
        s_flat[tid + u * 256] = 0.0f;
    }
    __syncthreads();

    const int p_start = g_bucket_start[slice_id];
    const int p_end = g_bucket_end[slice_id];

    // 4-row unrolled per-warp gather (`stride = 8 * 4 = 32` tickets per outer step -> 64B in flight/thread!)
    const int rem_base = p_start + ((p_end - p_start) & ~31);
    for (int t = p_start + warp * 4; t < rem_base; t += 32) {
        int sr_l = 0;
        int dr_l = 0;
        if (lane < 4) {
            const uint32_t p = g_perm[t + lane];
            if (pack_dst) {
                sr_l = static_cast<int>(p & 0x1fffffu);
                dr_l = static_cast<int>(p >> 21);
            } else {
                sr_l = static_cast<int>(p);
                dr_l = __ldg(&index[sr_l]) - row_base;
            }
        }
        const int sr0 = __shfl_sync(kFullMask, sr_l, 0);
        const int dr0 = __shfl_sync(kFullMask, dr_l, 0);
        const int sr1 = __shfl_sync(kFullMask, sr_l, 1);
        const int dr1 = __shfl_sync(kFullMask, dr_l, 1);
        const int sr2 = __shfl_sync(kFullMask, sr_l, 2);
        const int dr2 = __shfl_sync(kFullMask, dr_l, 2);
        const int sr3 = __shfl_sync(kFullMask, sr_l, 3);
        const int dr3 = __shfl_sync(kFullMask, dr_l, 3);

        const float4 v0 = __ldg(&src4[(static_cast<size_t>(sr0) << 5) + lane]);
        const float4 v1 = __ldg(&src4[(static_cast<size_t>(sr1) << 5) + lane]);
        const float4 v2 = __ldg(&src4[(static_cast<size_t>(sr2) << 5) + lane]);
        const float4 v3 = __ldg(&src4[(static_cast<size_t>(sr3) << 5) + lane]);

        atomicAdd(&s_plane[0][dr0][lane], v0.x);
        atomicAdd(&s_plane[1][dr0][lane], v0.y);
        atomicAdd(&s_plane[2][dr0][lane], v0.z);
        atomicAdd(&s_plane[3][dr0][lane], v0.w);

        atomicAdd(&s_plane[0][dr1][lane], v1.x);
        atomicAdd(&s_plane[1][dr1][lane], v1.y);
        atomicAdd(&s_plane[2][dr1][lane], v1.z);
        atomicAdd(&s_plane[3][dr1][lane], v1.w);

        atomicAdd(&s_plane[0][dr2][lane], v2.x);
        atomicAdd(&s_plane[1][dr2][lane], v2.y);
        atomicAdd(&s_plane[2][dr2][lane], v2.z);
        atomicAdd(&s_plane[3][dr2][lane], v2.w);

        atomicAdd(&s_plane[0][dr3][lane], v3.x);
        atomicAdd(&s_plane[1][dr3][lane], v3.y);
        atomicAdd(&s_plane[2][dr3][lane], v3.z);
        atomicAdd(&s_plane[3][dr3][lane], v3.w);
    }

    // Remainder tickets `< 32` at tail of slice (`rem_base .. p_end - 1`)
    for (int r_tk = rem_base + warp; r_tk < p_end; r_tk += kWarpsPerBlock) {
        int sr = 0, dr = 0;
        if (lane == 0) {
            const uint32_t p = g_perm[r_tk];
            if (pack_dst) {
                sr = static_cast<int>(p & 0x1fffffu);
                dr = static_cast<int>(p >> 21);
            } else {
                sr = static_cast<int>(p);
                dr = __ldg(&index[sr]) - row_base;
            }
        }
        sr = __shfl_sync(kFullMask, sr, 0);
        dr = __shfl_sync(kFullMask, dr, 0);
        const float4 v = __ldg(&src4[(static_cast<size_t>(sr) << 5) + lane]);
        atomicAdd(&s_plane[0][dr][lane], v.x);
        atomicAdd(&s_plane[1][dr][lane], v.y);
        atomicAdd(&s_plane[2][dr][lane], v.z);
        atomicAdd(&s_plane[3][dr][lane], v.w);
    }
    __syncthreads();

    // Coalesced 128-bit direct writeback of `[valid_rows, 128]` (`32` float4s per row)
    int valid_rows = M - row_base;
    if (valid_rows > 64) valid_rows = 64;
    for (int r_loc = warp; r_loc < valid_rows; r_loc += kWarpsPerBlock) {
        const float4 out_v = make_float4(
            s_plane[0][r_loc][lane],
            s_plane[1][r_loc][lane],
            s_plane[2][r_loc][lane],
            s_plane[3][r_loc][lane]);
        store_cs_float4(&out4[(static_cast<size_t>(row_base + r_loc) << 5) + lane], out_v);
    }
}

// General Shared-Memory / L2 Slice Gather Kernel for arbitrary `D` (or `M > 65,536`):
// When `rows_per_bucket * D <= 8,192` (`<= 32 KiB`), accumulates in shared memory with zero global atomics!
// Otherwise (`rows_per_bucket * D > 8,192`), accumulates into the slice's L2-resident `output` rows (`zeroed` beforehand).
__global__ __launch_bounds__(kThreads) void scatter_add_slice_general_kernel(
    const float* __restrict__ src,
    const int* __restrict__ index,
    float* __restrict__ output,
    int D,
    int M,
    int rows_per_bucket,
    bool pack_dst,
    bool vec4_aligned,
    bool use_smem_slice) {
    __shared__ float s_out[kSmemOutLimit];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int slice_id = static_cast<int>(blockIdx.x);
    const int row_base = slice_id * rows_per_bucket;
    if (row_base >= M) return;

    int valid_rows = M - row_base;
    if (valid_rows > rows_per_bucket) valid_rows = rows_per_bucket;
    const int slice_elems = valid_rows * D;

    if (use_smem_slice) {
        for (int i = tid; i < slice_elems; i += kThreads) {
            s_out[i] = 0.0f;
        }
        __syncthreads();
    }

    const int p_start = g_bucket_start[slice_id];
    const int p_end = g_bucket_end[slice_id];
    float* dst_root = use_smem_slice
                          ? s_out
                          : (output + static_cast<size_t>(row_base) * static_cast<size_t>(D));

    for (int t = p_start + warp; t < p_end; t += kWarpsPerBlock) {
        int sr = 0, dr_loc = 0;
        if (lane == 0) {
            const uint32_t p = g_perm[t];
            if (pack_dst) {
                sr = static_cast<int>(p & 0x1fffffu);
                dr_loc = static_cast<int>(p >> 21);
            } else {
                sr = static_cast<int>(p);
                dr_loc = __ldg(&index[sr]) - row_base;
            }
        }
        sr = __shfl_sync(kFullMask, sr, 0);
        dr_loc = __shfl_sync(kFullMask, dr_loc, 0);

        float* dst_row = dst_root + static_cast<size_t>(dr_loc) * static_cast<size_t>(D);
        if (vec4_aligned) {
            const int D4 = D >> 2;
            const float4* src_row4 = reinterpret_cast<const float4*>(src) +
                                     static_cast<size_t>(sr) * static_cast<size_t>(D4);
            for (int c4 = lane; c4 < D4; c4 += kWarp) {
                const float4 v = __ldg(&src_row4[c4]);
                const int c0 = c4 << 2;
                atomicAdd(&dst_row[c0 + 0], v.x);
                atomicAdd(&dst_row[c0 + 1], v.y);
                atomicAdd(&dst_row[c0 + 2], v.z);
                atomicAdd(&dst_row[c0 + 3], v.w);
            }
        } else {
            const float* src_row = src + static_cast<size_t>(sr) * static_cast<size_t>(D);
            for (int c = lane; c < D; c += kWarp) {
                atomicAdd(&dst_row[c], __ldg(&src_row[c]));
            }
        }
    }

    if (use_smem_slice) {
        __syncthreads();
        float* out_slice = output + static_cast<size_t>(row_base) * static_cast<size_t>(D);
        if (vec4_aligned && ((slice_elems & 3) == 0)) {
            float4* out_slice4 = reinterpret_cast<float4*>(out_slice);
            const float4* s_out4 = reinterpret_cast<const float4*>(s_out);
            const int n4 = slice_elems >> 2;
            for (int i4 = tid; i4 < n4; i4 += kThreads) {
                store_cs_float4(&out_slice4[i4], s_out4[i4]);
            }
        } else {
            for (int i = tid; i < slice_elems; i += kThreads) {
                out_slice[i] = s_out[i];
            }
        }
    }
}

// ============================================================================
// Path 3: Direct Warp-Cooperative / Elementwise Scatter (Small N or N > 2,000,000)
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

inline void zero_output_fast(float* output, size_t total_elems) {
    if (is_aligned_16(output) && total_elems >= 4) {
        const size_t n_vec4 = total_elems >> 2;
        const size_t tail_start = n_vec4 << 2;
        int blocks = static_cast<int>((n_vec4 + kThreads * 4 - 1) / (kThreads * 4));
        if (blocks < 1) blocks = 1;
        if (blocks > 640) blocks = 640;
        zero_output_vec4_kernel<<<static_cast<unsigned>(blocks), kThreads>>>(
            reinterpret_cast<float4*>(output), n_vec4, output, tail_start, total_elems);
    } else {
        int blocks = static_cast<int>((total_elems + kThreads * 4 - 1) / (kThreads * 4));
        if (blocks < 1) blocks = 1;
        if (blocks > 640) blocks = 640;
        zero_output_scalar_kernel<<<static_cast<unsigned>(blocks), kThreads>>>(
            output, total_elems);
    }
}

}  // namespace

// src, index, output are device pointers
extern "C" void solve(const float* src, const int* index, float* output, int N, int D, int M) {
    if (M <= 0 || D <= 0) {
        return;
    }

    const size_t out_elems = static_cast<size_t>(M) * static_cast<size_t>(D);
    const bool vec4_aligned = ((D & 3) == 0) && is_aligned_16(src) && is_aligned_16(output);

    if (N <= 0) {
        zero_output_fast(output, out_elems);
        return;
    }

    if (out_elems <= static_cast<size_t>(kSmemOutLimit)) {
        zero_output_fast(output, out_elems);
        const size_t work = static_cast<size_t>(N) * static_cast<size_t>(D);
        int blocks = static_cast<int>((work + kThreads * 8 - 1) / (kThreads * 8));
        if (blocks < 1) blocks = 1;
        if (blocks > 160) blocks = 160;
        scatter_add_smem_privatized_kernel<<<static_cast<unsigned>(blocks), kThreads>>>(
            src, index, output, N, D, M, vec4_aligned);
        return;
    }

    const bool use_slice_gather = (D >= 16 && N >= 8192 && N <= kMaxBucketedN);
    if (use_slice_gather) {
        int rows_per_bucket = 1;
        int shift_bits = 0;
        if (vec4_aligned && D == 128 && M <= 64 * kMaxSlices) {
            rows_per_bucket = 64;
            shift_bits = 6;  // exact power-of-2 shift (`dst >> 6`) -> zero integer division!
        } else {
            int max_smem_rows = kSmemOutLimit / D;
            if (max_smem_rows < 1) max_smem_rows = 1;
            // Pick largest power-of-2 <= max_smem_rows if `M <= rows * kMaxSlices`, else ceil(M / kMaxSlices)
            int p2 = 1;
            int sb = 0;
            while ((p2 << 1) <= max_smem_rows && (p2 << 1) <= 2048) {
                p2 <<= 1;
                ++sb;
            }
            if (p2 >= 4 && M <= p2 * kMaxSlices) {
                rows_per_bucket = p2;
                shift_bits = sb;
            } else {
                rows_per_bucket = (M + kMaxSlices - 1) / kMaxSlices;
                shift_bits = 0;
            }
        }

        const int num_buckets = (M + rows_per_bucket - 1) / rows_per_bucket;
        const bool pack_dst = (rows_per_bucket <= 2048);
        const bool use_smem_slice =
            (static_cast<size_t>(rows_per_bucket) * static_cast<size_t>(D) <=
             static_cast<size_t>(kSmemOutLimit));

        if (!use_smem_slice) {
            zero_output_fast(output, out_elems);
        }
        reset_bucket_state_kernel<<<static_cast<unsigned>((num_buckets + kThreads - 1) / kThreads), kThreads>>>(
            num_buckets);

        int hist_blocks = (N + kThreads * 8 - 1) / (kThreads * 8);
        if (hist_blocks < 1) hist_blocks = 1;
        if (hist_blocks > 320) hist_blocks = 320;
        bucket_histogram_fused_prefix_kernel<<<static_cast<unsigned>(hist_blocks), kThreads>>>(
            index, N, M, rows_per_bucket, num_buckets, shift_bits);

        const int scatter_blocks = (N + kThreads * 4 - 1) / (kThreads * 4);
        bucket_scatter_perm_kernel<<<static_cast<unsigned>(scatter_blocks), kThreads>>>(
            index, N, M, rows_per_bucket, num_buckets, shift_bits, pack_dst);

        if (vec4_aligned && D == 128 && rows_per_bucket == 64 && use_smem_slice) {
            scatter_add_smem_slice_d128_vec4_kernel<<<static_cast<unsigned>(num_buckets), kThreads>>>(
                reinterpret_cast<const float4*>(src), index, reinterpret_cast<float4*>(output),
                M, pack_dst);
        } else {
            scatter_add_slice_general_kernel<<<static_cast<unsigned>(num_buckets), kThreads>>>(
                src, index, output, D, M, rows_per_bucket, pack_dst, vec4_aligned, use_smem_slice);
        }
        return;
    }

    zero_output_fast(output, out_elems);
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
