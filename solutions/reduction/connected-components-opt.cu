#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

#ifndef CC_MAX_BLOCKS
#define CC_MAX_BLOCKS 640
#endif

#ifndef CC_AFFOREST
#define CC_AFFOREST 1
#endif

namespace {

constexpr int kThreads = 256;
constexpr int kMaxBlocks = CC_MAX_BLOCKS;
static_assert(kMaxBlocks >= 1 && kMaxBlocks <= 4096, "CC_MAX_BLOCKS must be in [1, 4096]");

// Non-volatile streaming int4 load: avoids evicting 3.81 MiB `labels` from L2
// while letting ptxas pipeline `src4` and `dst4` loads!
__device__ __forceinline__ int4 load_streaming_int4(const int4* ptr) {
#ifdef __CUDA_ARCH__
    int4 ret;
    asm("ld.global.cs.v4.s32 {%0, %1, %2, %3}, [%4];"
        : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w)
        : "l"(ptr));
    return ret;
#else
    return *ptr;
#endif
}

// Read-only non-coherent L1 load (.nc) for monotonic connectivity fast-skips & static flattening
__device__ __forceinline__ int load_nc_i32(const int* ptr) {
#ifdef __CUDA_ARCH__
    int v;
    asm("ld.global.nc.s32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

// L2-coherent read (.cg) for active Union-Find pointer chasing: reads fresh L2 state
// WITHOUT invalidating L1 `.nc` cache lines of already-flattened giant-component roots!
__device__ __forceinline__ int load_cg_i32(const int* ptr) {
#ifdef __CUDA_ARCH__
    int v;
    asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
#else
    return *static_cast<const volatile int*>(ptr);
#endif
}

__device__ __forceinline__ int find_root_nc(const int* __restrict__ labels, int x) {
    int r = x;
    while (true) {
        const int p = load_nc_i32(&labels[r]);
        if (p == r) {
            return r;
        }
        r = p;
    }
}

// Wait-free, cycle-free min-root Union-Find directly inside `labels[]`.
// By monotonic connectivity, if `labels[u]` and `labels[v]` ever held the same
// vertex `r`, `u ~ r ~ v` are already connected, so `.nc` L1 fast-skip is 100% exact!
__device__ __forceinline__ void unite_min_root(int* __restrict__ labels, int u, int v) {
    if (u == v) {
        return;
    }
    int p1 = load_nc_i32(&labels[u]);
    int p2 = load_nc_i32(&labels[v]);
    if (p1 == p2) {
        return;
    }

    while (p1 != p2) {
        int hi = (p1 > p2) ? p1 : p2;
        const int lo = (p1 > p2) ? p2 : p1;

        const int start_hi = hi;
        int hops = 0;
        while (true) {
            const int next = load_cg_i32(&labels[hi]);
            if (next == hi) {
                break;
            }
            hi = next;
            ++hops;
            if (hi <= lo) {
                break;
            }
        }

        if (hops >= 4 && hi < start_hi) {
            atomicMin(&labels[start_hi], hi);
        }

        if (hi == lo) {
            break;
        }
        if (hi < lo) {
            p1 = hi;
            p2 = lo;
            continue;
        }

        const int prev = atomicMin(&labels[hi], lo);
        if (prev == hi) {
            break;
        }
        p1 = prev;
        p2 = lo;
    }
}

// 1. Vectorized `int4` initialization `labels[i] = i` (runtime byte-aligned)
__global__ __launch_bounds__(kThreads) void init_labels_vec4_kernel(int* __restrict__ labels,
                                                                    int head_elems,
                                                                    int num_vec4,
                                                                    int N) {
    const int tid = threadIdx.x;
    if (blockIdx.x == 0) {
        if (tid < head_elems) {
            labels[tid] = tid;
        }
        const int tail_start = head_elems + (num_vec4 << 2);
        const int tail_idx = tail_start + tid;
        if (tail_idx < N) {
            labels[tail_idx] = tail_idx;
        }
    }

    int4* vec_out = reinterpret_cast<int4*>(labels + head_elems);
    const int stride = gridDim.x * kThreads;
    for (int v = blockIdx.x * kThreads + tid; v < num_vec4; v += stride) {
        const int base = head_elems + (v << 2);
        vec_out[v] = make_int4(base, base + 1, base + 2, base + 3);
    }
}

__global__ __launch_bounds__(kThreads) void init_labels_scalar_kernel(int* __restrict__ labels,
                                                                      int N) {
    const int stride = gridDim.x * kThreads;
    for (int i = blockIdx.x * kThreads + threadIdx.x; i < N; i += stride) {
        labels[i] = i;
    }
}

// 2. Streaming `ld.global.cs.v4.s32` Union Pass
__global__ __launch_bounds__(kThreads) void union_edges_aligned_vec4_kernel(
    const int* __restrict__ e_src,
    const int* __restrict__ e_dst,
    int* __restrict__ labels,
    int count) {
    const int num_vec4 = count >> 2;
    const int4* src4 = reinterpret_cast<const int4*>(e_src);
    const int4* dst4 = reinterpret_cast<const int4*>(e_dst);

    const int stride = gridDim.x * kThreads;
    for (int idx = blockIdx.x * kThreads + threadIdx.x; idx < num_vec4; idx += stride) {
        const int4 s = load_streaming_int4(&src4[idx]);
        const int4 d = load_streaming_int4(&dst4[idx]);
        unite_min_root(labels, s.x, d.x);
        unite_min_root(labels, s.y, d.y);
        unite_min_root(labels, s.z, d.z);
        unite_min_root(labels, s.w, d.w);
    }

    if (blockIdx.x == 0) {
        const int tail_idx = (num_vec4 << 2) + threadIdx.x;
        if (tail_idx < count) {
            unite_min_root(labels, __ldg(&e_src[tail_idx]), __ldg(&e_dst[tail_idx]));
        }
    }
}

__global__ __launch_bounds__(kThreads) void union_edges_scalar_kernel(
    const int* __restrict__ e_src,
    const int* __restrict__ e_dst,
    int* __restrict__ labels,
    int count) {
    const int stride = gridDim.x * kThreads;
    for (int idx = blockIdx.x * kThreads + threadIdx.x; idx < count; idx += stride) {
        unite_min_root(labels, __ldg(&e_src[idx]), __ldg(&e_dst[idx]));
    }
}

// 3. Vectorized `int4` Tree Flattening with L1 `.nc` Root Walk & Conditional Writeback Skip
__global__ __launch_bounds__(kThreads) void compress_labels_aligned_vec4_kernel(
    int* __restrict__ labels,
    int N) {
    const int num_vec4 = N >> 2;
    int4* vec_labels = reinterpret_cast<int4*>(labels);

    const int stride = gridDim.x * kThreads;
    for (int idx = blockIdx.x * kThreads + threadIdx.x; idx < num_vec4; idx += stride) {
        const int4 cur = __ldg(&vec_labels[idx]);
        const int r0 = find_root_nc(labels, cur.x);
        const int r1 = find_root_nc(labels, cur.y);
        const int r2 = find_root_nc(labels, cur.z);
        const int r3 = find_root_nc(labels, cur.w);

        if ((r0 != cur.x) | (r1 != cur.y) | (r2 != cur.z) | (r3 != cur.w)) {
            vec_labels[idx] = make_int4(r0, r1, r2, r3);
        }
    }

    if (blockIdx.x == 0) {
        const int tail_idx = (num_vec4 << 2) + threadIdx.x;
        if (tail_idx < N) {
            const int cur = load_nc_i32(&labels[tail_idx]);
            const int r = find_root_nc(labels, cur);
            if (r != cur) {
                labels[tail_idx] = r;
            }
        }
    }
}

__global__ __launch_bounds__(kThreads) void compress_labels_scalar_kernel(
    int* __restrict__ labels,
    int N) {
    const int stride = gridDim.x * kThreads;
    for (int idx = blockIdx.x * kThreads + threadIdx.x; idx < N; idx += stride) {
        const int cur = load_nc_i32(&labels[idx]);
        const int r = find_root_nc(labels, cur);
        if (r != cur) {
            labels[idx] = r;
        }
    }
}

inline void launch_union_range(const int* e_src, const int* e_dst, int* labels, int count) {
    if (count <= 0) {
        return;
    }
    const uintptr_t mask =
        reinterpret_cast<uintptr_t>(e_src) | reinterpret_cast<uintptr_t>(e_dst);
    if ((mask & 15u) == 0u && count >= 16) {
        const int num_vec4 = count >> 2;
        int blocks = (num_vec4 + kThreads - 1) / kThreads;
        if (blocks < 1) blocks = 1;
        if (blocks > kMaxBlocks) blocks = kMaxBlocks;
        union_edges_aligned_vec4_kernel<<<blocks, kThreads>>>(e_src, e_dst, labels, count);
    } else {
        int blocks = (count + kThreads - 1) / kThreads;
        if (blocks < 1) blocks = 1;
        if (blocks > kMaxBlocks) blocks = kMaxBlocks;
        union_edges_scalar_kernel<<<blocks, kThreads>>>(e_src, e_dst, labels, count);
    }
}

inline void launch_compress(int* labels, int N) {
    if ((reinterpret_cast<uintptr_t>(labels) & 15u) == 0u && N >= 16) {
        const int num_vec4 = N >> 2;
        int blocks = (num_vec4 + kThreads - 1) / kThreads;
        if (blocks < 1) blocks = 1;
        if (blocks > kMaxBlocks) blocks = kMaxBlocks;
        compress_labels_aligned_vec4_kernel<<<blocks, kThreads>>>(labels, N);
    } else {
        int blocks = (N + kThreads - 1) / kThreads;
        if (blocks < 1) blocks = 1;
        if (blocks > kMaxBlocks) blocks = kMaxBlocks;
        compress_labels_scalar_kernel<<<blocks, kThreads>>>(labels, N);
    }
}

}  // namespace

// src, dst, labels are device pointers
extern "C" void solve(const int* src, const int* dst, int* labels, int N, int M) {
    if (N <= 0) {
        return;
    }

    // Step 1: Initialize labels[0..N-1] = 0..N-1
    const uintptr_t l_addr = reinterpret_cast<uintptr_t>(labels);
    if ((l_addr & 3u) == 0u && N >= 16) {
        const int head = (4 - static_cast<int>((l_addr >> 2) & 3u)) & 3;
        const int num_vec4 = (N - head) >> 2;
        int blocks = (num_vec4 + kThreads - 1) / kThreads;
        if (blocks < 1) blocks = 1;
        if (blocks > kMaxBlocks) blocks = kMaxBlocks;
        init_labels_vec4_kernel<<<blocks, kThreads>>>(labels, head, num_vec4, N);
    } else {
        int blocks = (N + kThreads - 1) / kThreads;
        if (blocks < 1) blocks = 1;
        if (blocks > kMaxBlocks) blocks = kMaxBlocks;
        init_labels_scalar_kernel<<<blocks, kThreads>>>(labels, N);
    }

    if (M <= 0) {
        return;
    }

#if CC_AFFOREST
    // Step 2 (Afforest 1.0*N Subgraph Sampling):
    // Sample first N edges (mean degree 2.0 -> giant component ~80%, 33% fewer
    // unflattened Phase-1 atomic walks than 1.5*N), flatten to roots, then stream
    // remaining edges with L1 `.nc` fast-skip!
    if (N >= 4096 && M >= 2 * N) {
        const int sample_edges = N & ~3;
        if (sample_edges > 0 && sample_edges < M) {
            launch_union_range(src, dst, labels, sample_edges);
            launch_compress(labels, N);
            launch_union_range(src + sample_edges, dst + sample_edges, labels, M - sample_edges);
            launch_compress(labels, N);
            return;
        }
    }
#endif

    launch_union_range(src, dst, labels, M);
    launch_compress(labels, N);
}
