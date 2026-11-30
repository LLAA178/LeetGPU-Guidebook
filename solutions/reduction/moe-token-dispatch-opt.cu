#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

#ifndef MOE_USE_CS
#define MOE_USE_CS 1
#endif

#ifndef MOE_DIRECT_COPY
#define MOE_DIRECT_COPY 1
#endif

namespace {

constexpr int kWarp = 32;
constexpr unsigned kFullMask = 0xffffffffu;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / kWarp;
constexpr int kTileT = 1024;
constexpr int kMaxT = 65536;
constexpr int kMaxE = 64;
constexpr int kMaxTiles = kMaxT / kTileT;  // 64 tiles max

// Compact ~288 KiB static .bss (fits inside L2 cache, 1-arg `__launch_bounds__` everywhere!)
__device__ int g_tile_hist[kMaxTiles * kMaxE];      // 16 KiB
__device__ int g_tile_excl_off[kMaxTiles * kMaxE];  // 16 KiB
__device__ int g_tile_local_slot[kMaxT];            // 256 KiB
__device__ unsigned int g_retired_tiles = 0u;

__device__ __forceinline__ void store_streaming_float4(float4* addr, float4 v) {
#if MOE_USE_CS && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 500)
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(addr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
#else
    *addr = v;
#endif
}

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
// Exact Intra-Warp Peer Mask for `0 <= e < 64` (or `e == -1`):
// - On `sm_70`+: single hardware `__match_any_sync(0xffffffffu, e)` instruction!
// - On `< sm_70` (default `sm_52` PTX JIT!): 6-bit `__ballot_sync` bit-plane
//   intersection — computes the exact 32-bit peer mask in just 7 instructions
//   with ZERO loops over 32 lanes and ZERO shared memory!
// ============================================================================
__device__ __forceinline__ unsigned int warp_match_expert_mask(int e) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    return __match_any_sync(kFullMask, e);
#else
    const unsigned int valid_mask = __ballot_sync(kFullMask, e >= 0);
    unsigned int m = valid_mask;
    #pragma unroll
    for (int bit = 0; bit < 6; ++bit) {
        const unsigned int bset = __ballot_sync(kFullMask, ((e >> bit) & 1) != 0);
        m &= (((e >> bit) & 1) != 0) ? bset : ~bset;
    }
    return (e >= 0) ? m : (~valid_mask);
#endif
}

// ============================================================================
// Kernel 1: Order-Preserving Tile Ranking + Last-Tile Prefix Sum & token_counts
// ============================================================================
__global__ __launch_bounds__(kThreads) void moe_rank_tiles_kernel(
    const int* __restrict__ expert_idx,
    int* __restrict__ token_counts,
    int T,
    int E,
    int num_tiles) {
    __shared__ int s_warp_hist[kWarps][kMaxE];
    __shared__ int s_warp_off[kWarps][kMaxE];
    __shared__ bool s_is_last;

    const int tile = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    s_warp_hist[0][tid] = 0;
    s_warp_hist[0][tid + 256] = 0;
    __syncthreads();

    const int warp_token_start = tile * kTileT + warp * 128;
    int tok_e[4];
    int tok_rank[4];

    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int t = warp_token_start + step * kWarp + lane;
        int e = -1;
        if (t < T) {
            const int raw_e = __ldg(&expert_idx[t]);
            if (raw_e >= 0 && raw_e < E) {
                e = raw_e;
            }
        }

        const unsigned int same_mask = warp_match_expert_mask(e);
        const int peer_lt = __popc(same_mask & ((1u << lane) - 1u));
        const int leader = __ffs(same_mask) - 1;

        int base = 0;
        if (lane == leader && e >= 0) {
            base = s_warp_hist[warp][e];
            s_warp_hist[warp][e] = base + __popc(same_mask);
        }
        base = __shfl_sync(kFullMask, base, leader);

        tok_e[step] = e;
        tok_rank[step] = base + peer_lt;
    }
    __syncthreads();

    if (tid < E) {
        int running = 0;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            s_warp_off[w][tid] = running;
            running += s_warp_hist[w][tid];
        }
        g_tile_hist[tile * kMaxE + tid] = running;
    }
    __syncthreads();

    // Pack `(e << 24) | local_slot` into `g_tile_local_slot[t]` so Kernel 2 never re-reads `expert_idx`!
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int t = warp_token_start + step * kWarp + lane;
        if (t < T) {
            const int e = tok_e[step];
            g_tile_local_slot[t] = (e >= 0) ? ((e << 24) | (s_warp_off[warp][e] + tok_rank[step])) : -1;
        }
    }

    if (num_tiles == 1) {
        if (tid < E) {
            g_tile_excl_off[tid] = 0;
            token_counts[tid] = g_tile_hist[tid];
        }
        return;
    }

    if (tid == 0) {
        __threadfence();
        const unsigned int prev = atomicAdd(&g_retired_tiles, 1u);
        s_is_last = (prev + 1u == static_cast<unsigned int>(num_tiles));
    }
    __syncthreads();

    if (s_is_last) {
        __threadfence();
        for (int e = warp; e < E; e += kWarps) {
            const int c0 =
                (lane < num_tiles) ? static_cast<const volatile int*>(g_tile_hist)[lane * kMaxE + e] : 0;
            const int inc0 = warp_inclusive_scan_int(c0, lane);
            if (lane < num_tiles) {
                g_tile_excl_off[lane * kMaxE + e] = inc0 - c0;
            }
            const int sum0 = __shfl_sync(kFullMask, inc0, 31);

            int total_e = sum0;
            if (num_tiles > 32) {
                const int tile1 = 32 + lane;
                const int c1 = (tile1 < num_tiles)
                                   ? static_cast<const volatile int*>(g_tile_hist)[tile1 * kMaxE + e]
                                   : 0;
                const int inc1 = warp_inclusive_scan_int(c1, lane);
                if (tile1 < num_tiles) {
                    g_tile_excl_off[tile1 * kMaxE + e] = sum0 + inc1 - c1;
                }
                total_e = sum0 + __shfl_sync(kFullMask, inc1, 31);
            }
            if (lane == 0) {
                token_counts[e] = total_e;
            }
        }
        __syncthreads();
        if (tid == 0) {
            atomicExch(&g_retired_tiles, 0u);
        }
    }
}

// ============================================================================
// Kernel 2A: Direct Non-Looping 1-Warp-Per-Token `float4` Streaming Copy
// - Eliminates 2:1 wave-tail imbalance (`2,048` exact blocks at `T = 16,384`!).
// - Reads packed `(e << 24) | local_slot` from L2-cached `g_tile_local_slot[t]`
//   in 1 load (eliminating the redundant `expert_idx[t]` global read!).
// ============================================================================
__global__ __launch_bounds__(kThreads) void moe_dispatch_copy_warp_vec4_kernel(
    const float4* __restrict__ x4,
    float4* __restrict__ dispatched4,
    int T,
    int D4,
    int capacity) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int global_warp = static_cast<int>(blockIdx.x) * kWarps + warp;

#if MOE_DIRECT_COPY
    const int t = global_warp;
    if (t >= T) {
        return;
    }
    {
#else
    const int total_warps = static_cast<int>(gridDim.x) * kWarps;
    for (int t = global_warp; t < T; t += total_warps) {
#endif
        int e = -1;
        int slot = 0;
        if (lane == 0) {
            const int packed = g_tile_local_slot[t];
            if (packed >= 0) {
                e = packed >> 24;
                slot = g_tile_excl_off[(t >> 10) * kMaxE + e] + (packed & 0x00ffffff);
            }
        }
        e = __shfl_sync(kFullMask, e, 0);
        slot = __shfl_sync(kFullMask, slot, 0);

        if (e >= 0 && slot < capacity) {
            const float4* __restrict__ src_row4 =
                x4 + static_cast<size_t>(t) * static_cast<size_t>(D4);
            float4* __restrict__ dst_row4 =
                dispatched4 +
                (static_cast<size_t>(e) * static_cast<size_t>(capacity) + static_cast<size_t>(slot)) *
                    static_cast<size_t>(D4);

            if (D4 == 128) {
                const float4 v0 = __ldg(&src_row4[lane]);
                const float4 v1 = __ldg(&src_row4[lane + 32]);
                const float4 v2 = __ldg(&src_row4[lane + 64]);
                const float4 v3 = __ldg(&src_row4[lane + 96]);
                store_streaming_float4(&dst_row4[lane], v0);
                store_streaming_float4(&dst_row4[lane + 32], v1);
                store_streaming_float4(&dst_row4[lane + 64], v2);
                store_streaming_float4(&dst_row4[lane + 96], v3);
            } else {
                for (int c4 = lane; c4 < D4; c4 += kWarp) {
                    store_streaming_float4(&dst_row4[c4], __ldg(&src_row4[c4]));
                }
            }
        }
    }
}

// ============================================================================
// Kernel 2B: General Copy Kernel for Small D (< 128), Odd D, or Unaligned Pointers
// ============================================================================
__global__ __launch_bounds__(kThreads) void moe_dispatch_copy_general_kernel(
    const float* __restrict__ x,
    float* __restrict__ dispatched_x,
    int T,
    int D,
    int capacity,
    bool vec4_aligned) {
    if (vec4_aligned) {
        const int D4 = D >> 2;
        const size_t total4 = static_cast<size_t>(T) * static_cast<size_t>(D4);
        const size_t stride = static_cast<size_t>(gridDim.x) * kThreads;
        const float4* __restrict__ x4 = reinterpret_cast<const float4*>(x);
        float4* __restrict__ out4 = reinterpret_cast<float4*>(dispatched_x);

        for (size_t gid = static_cast<size_t>(blockIdx.x) * kThreads + threadIdx.x;
             gid < total4;
             gid += stride) {
            const int t = static_cast<int>(gid / static_cast<size_t>(D4));
            const int c4 = static_cast<int>(gid % static_cast<size_t>(D4));
            const int packed = g_tile_local_slot[t];
            if (packed >= 0) {
                const int e = packed >> 24;
                const int slot = g_tile_excl_off[(t >> 10) * kMaxE + e] + (packed & 0x00ffffff);
                if (slot < capacity) {
                    const size_t dst_idx4 =
                        (static_cast<size_t>(e) * static_cast<size_t>(capacity) + static_cast<size_t>(slot)) *
                            static_cast<size_t>(D4) +
                        static_cast<size_t>(c4);
                    store_streaming_float4(&out4[dst_idx4], __ldg(&x4[gid]));
                }
            }
        }
    } else if (D >= 32) {
        const int warp = static_cast<int>(threadIdx.x) >> 5;
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const int global_warp = static_cast<int>(blockIdx.x) * kWarps + warp;
        const int total_warps = static_cast<int>(gridDim.x) * kWarps;

        for (int t = global_warp; t < T; t += total_warps) {
            int e = -1;
            int slot = 0;
            if (lane == 0) {
                const int packed = g_tile_local_slot[t];
                if (packed >= 0) {
                    e = packed >> 24;
                    slot = g_tile_excl_off[(t >> 10) * kMaxE + e] + (packed & 0x00ffffff);
                }
            }
            e = __shfl_sync(kFullMask, e, 0);
            slot = __shfl_sync(kFullMask, slot, 0);
            if (e >= 0 && slot < capacity) {
                const float* src_row = x + static_cast<size_t>(t) * static_cast<size_t>(D);
                float* dst_row =
                    dispatched_x +
                    (static_cast<size_t>(e) * static_cast<size_t>(capacity) + static_cast<size_t>(slot)) *
                        static_cast<size_t>(D);
                for (int c = lane; c < D; c += kWarp) {
                    dst_row[c] = __ldg(&src_row[c]);
                }
            }
        }
    } else {
        const size_t total = static_cast<size_t>(T) * static_cast<size_t>(D);
        const size_t stride = static_cast<size_t>(gridDim.x) * kThreads;
        for (size_t gid = static_cast<size_t>(blockIdx.x) * kThreads + threadIdx.x;
             gid < total;
             gid += stride) {
            const int t = static_cast<int>(gid / static_cast<size_t>(D));
            const int c = static_cast<int>(gid % static_cast<size_t>(D));
            const int packed = g_tile_local_slot[t];
            if (packed >= 0) {
                const int e = packed >> 24;
                const int slot = g_tile_excl_off[(t >> 10) * kMaxE + e] + (packed & 0x00ffffff);
                if (slot < capacity) {
                    const size_t dst_idx =
                        (static_cast<size_t>(e) * static_cast<size_t>(capacity) + static_cast<size_t>(slot)) *
                            static_cast<size_t>(D) +
                        static_cast<size_t>(c);
                    dispatched_x[dst_idx] = __ldg(&x[gid]);
                }
            }
        }
    }
}

__global__ __launch_bounds__(kThreads) void moe_fallback_per_expert_kernel(
    const float* __restrict__ x,
    const int* __restrict__ expert_idx,
    float* __restrict__ dispatched_x,
    int* __restrict__ token_counts,
    int T,
    int D,
    int capacity) {
    const int e = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    int slot = 0;
    for (int t = 0; t < T; ++t) {
        if (__ldg(&expert_idx[t]) == e) {
            if (slot < capacity) {
                const size_t sb = static_cast<size_t>(t) * D;
                const size_t db = (static_cast<size_t>(e) * capacity + slot) * D;
                for (int d = tid; d < D; d += kThreads) {
                    dispatched_x[db + d] = __ldg(&x[sb + d]);
                }
            }
            ++slot;
        }
    }
    if (tid == 0) token_counts[e] = slot;
}

inline bool is_aligned_16b(const void* p0, const void* p1) {
    return ((reinterpret_cast<uintptr_t>(p0) | reinterpret_cast<uintptr_t>(p1)) & 15u) == 0u;
}

}  // namespace

// x, expert_idx, dispatched_x, token_counts are device pointers
extern "C" void solve(const float* x, const int* expert_idx, float* dispatched_x,
                      int* token_counts, int T, int D, int E, int capacity) {
    if (E <= 0) {
        return;
    }
    if (T <= 0 || D <= 0) {
        cudaMemsetAsync(token_counts, 0, static_cast<size_t>(E) * sizeof(int));
        return;
    }

    if (T > kMaxT || E > kMaxE) {
        moe_fallback_per_expert_kernel<<<static_cast<unsigned>(E), kThreads>>>(
            x, expert_idx, dispatched_x, token_counts, T, D, capacity);
        return;
    }

    const int num_tiles = (T + kTileT - 1) / kTileT;
    moe_rank_tiles_kernel<<<static_cast<unsigned>(num_tiles), kThreads>>>(
        expert_idx, token_counts, T, E, num_tiles);

    const bool vec4_ok = ((D & 3) == 0) && ((capacity * D) % 4 == 0) && is_aligned_16b(x, dispatched_x);
    if (vec4_ok && D >= 128) {
        int copy_blocks = (T + kWarps - 1) / kWarps;
#if !MOE_DIRECT_COPY
        if (copy_blocks > 1280) copy_blocks = 1280;
#endif
        moe_dispatch_copy_warp_vec4_kernel<<<static_cast<unsigned>(copy_blocks), kThreads>>>(
            reinterpret_cast<const float4*>(x),
            reinterpret_cast<float4*>(dispatched_x),
            T,
            D >> 2,
            capacity);
        return;
    }

    int copy_blocks = 0;
    if (vec4_ok) {
        const size_t total4 = static_cast<size_t>(T) * static_cast<size_t>(D >> 2);
        copy_blocks = static_cast<int>((total4 + kThreads - 1) / kThreads);
    } else if (D >= 32) {
        copy_blocks = (T + kWarps - 1) / kWarps;
    } else {
        const size_t total = static_cast<size_t>(T) * static_cast<size_t>(D);
        copy_blocks = static_cast<int>((total + kThreads - 1) / kThreads);
    }
    if (copy_blocks < 1) copy_blocks = 1;
    if (copy_blocks > 2048) copy_blocks = 2048;

    moe_dispatch_copy_general_kernel<<<static_cast<unsigned>(copy_blocks), kThreads>>>(
        x, dispatched_x, T, D, capacity, vec4_ok);
}
