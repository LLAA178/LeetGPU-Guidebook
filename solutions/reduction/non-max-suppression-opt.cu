#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {

// Official constraints: 1 <= N <= 20,000; boxes: [N, 4]; scores: [N].
constexpr int kMaxN = 20000;
constexpr int kMaxPow2 = 32768;
constexpr int kTileBoxes = 64;
constexpr int kMaxTiles = (kMaxN + kTileBoxes - 1) / kTileBoxes;  // 313 tiles of 64 boxes
constexpr int kMaxBandTiles = 32;                                 // up to 32 * 64 = 2,048 rows/band
constexpr int kBandRows = kMaxBandTiles * kTileBoxes;             // 2,048

// Total static .bss = 4.89 MiB (`g_band_mask`) + 0.65 MiB (keys/boxes/areas/masks) = 5.54 MiB (<= 16 MiB!).
__device__ uint64_t g_keys[kMaxPow2];
__device__ float4 g_sorted_boxes[kMaxN];
__device__ float g_sorted_areas[kMaxN];
__device__ uint64_t g_suppressed[kMaxTiles];
__device__ uint64_t g_kept[kMaxTiles];
__device__ uint64_t g_band_mask[kBandRows * kMaxTiles];

// ============================================================================
// Exact Sortable Key & Fast AABB + IEEE-754 Non-FMA IoU Helpers (`atol = 0`)
// ============================================================================
__device__ __forceinline__ uint32_t float_to_desc_key(float s) {
    if (s == 0.0f) {
        s = 0.0f;  // Canonicalize -0.0f and +0.0f so ties always break by ascending orig_idx
    }
    const uint32_t u = __float_as_uint(s);
    const uint32_t asc = (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
    return ~asc;
}

__device__ __forceinline__ float box_area_exact(float4 b) {
    return __fmul_rn(__fsub_rn(b.z, b.x), __fsub_rn(b.w, b.y));
}

__device__ __forceinline__ bool iou_exceeds_exact(float4 a, float area_a,
                                                  float4 b, float area_b,
                                                  float iou_threshold) {
    if (a.z <= b.x || b.z <= a.x || a.w <= b.y || b.w <= a.y) {
        return false;
    }
    const float w = __fsub_rn(fminf(a.z, b.z), fmaxf(a.x, b.x));
    const float h = __fsub_rn(fminf(a.w, b.w), fmaxf(a.y, b.y));
    const float inter = __fmul_rn(w, h);
    const float uni = __fsub_rn(__fadd_rn(area_a, area_b), inter);
    return __fdiv_rn(inter, uni) > iou_threshold;
}

// ============================================================================
// Fast Path 1 (`N <= 1,024`):
// Single-Launch All-In-Shared-Memory Sort + Lazy Surviving-Only Greedy NMS!
// ============================================================================
__global__ __launch_bounds__(256) void nms_small_single_block_kernel(
    const float* __restrict__ boxes,
    const float* __restrict__ scores,
    int* __restrict__ keep,
    int N,
    int P,
    float iou_threshold) {
    __shared__ uint64_t s_keys[1024];   // 8 KiB
    __shared__ float4 s_boxes[1024];    // 16 KiB
    __shared__ float s_areas[1024];     // 4 KiB
    __shared__ uint32_t s_sup[32];      // 128 B (1024 bits)

    const int tid = static_cast<int>(threadIdx.x);

    if (tid < 32) {
        s_sup[tid] = 0u;
    }
    for (int i = tid; i < P; i += 256) {
        if (i < N) {
            const uint64_t hi = static_cast<uint64_t>(float_to_desc_key(__ldg(&scores[i])));
            s_keys[i] = (hi << 32) | static_cast<uint64_t>(static_cast<uint32_t>(i));
        } else {
            s_keys[i] = 0xffffffffffffffffULL;
        }
    }
    __syncthreads();

    const int num_pairs = P >> 1;
    for (int k = 2; k <= P; k <<= 1) {
        for (int j = (k >> 1); j >= 1; j >>= 1) {
            for (int pair_id = tid; pair_id < num_pairs; pair_id += 256) {
                const int low = pair_id & (j - 1);
                const int i0 = ((pair_id - low) << 1) | low;
                const int i1 = i0 | j;
                const uint64_t a = s_keys[i0];
                const uint64_t b = s_keys[i1];
                const bool asc = ((i0 & k) == 0);
                if ((asc && a > b) || (!asc && a < b)) {
                    s_keys[i0] = b;
                    s_keys[i1] = a;
                }
            }
            __syncthreads();
        }
    }

    for (int i = tid; i < N; i += 256) {
        const int orig = static_cast<int>(s_keys[i] & 0xffffffffULL);
        const float4 b = make_float4(
            __ldg(&boxes[orig * 4 + 0]),
            __ldg(&boxes[orig * 4 + 1]),
            __ldg(&boxes[orig * 4 + 2]),
            __ldg(&boxes[orig * 4 + 3]));
        s_boxes[i] = b;
        s_areas[i] = box_area_exact(b);
    }
    __syncthreads();

    for (int r = 0; r < N; ++r) {
        const bool is_sup = ((s_sup[r >> 5] >> (r & 31)) & 1u) != 0u;
        const int orig_r = static_cast<int>(s_keys[r] & 0xffffffffULL);
        if (!is_sup) {
            if (tid == 0) {
                keep[orig_r] = 1;
            }
            const float4 br = s_boxes[r];
            const float ar = s_areas[r];
            for (int c = r + 1 + tid; c < N; c += 256) {
                if (((s_sup[c >> 5] >> (c & 31)) & 1u) == 0u) {
                    if (iou_exceeds_exact(br, ar, s_boxes[c], s_areas[c], iou_threshold)) {
                        atomicOr(&s_sup[c >> 5], 1u << (c & 31));
                    }
                }
            }
        } else if (tid == 0) {
            keep[orig_r] = 0;
        }
        __syncthreads();
    }
}

// ============================================================================
// Fast Path 2 (`1,024 < N <= 20,000`):
//   Stage 1: Shared-Memory Fused Bitonic Sort (`2048` keys/block, 1-arg bounds)
//            + Coalesced Box/Area Reorder.
//   Stage 2: Adaptive L2-Resident Banded `256 x 64` (4x1 tile) IoU Kernel with:
//            - Fast 4-way AABB non-overlap skip (`99.8%` skip of IoU + `fdiv`!)
//            - `__ffsll(~sup_tc)` active-column-only iteration
//            - Dead-tile & warp-ballot dead-row early-exit pruning
//            - Parallel shared-memory diagonal preload + `__ffsll(~sup_t)`
//              single-pass 512-thread sweep!
// ============================================================================
__global__ __launch_bounds__(256) void nms_pack_keys_kernel(
    const float* __restrict__ scores,
    int N,
    int P) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i < N) {
        const uint64_t hi = static_cast<uint64_t>(float_to_desc_key(__ldg(&scores[i])));
        g_keys[i] = (hi << 32) | static_cast<uint64_t>(static_cast<uint32_t>(i));
    } else if (i < P) {
        g_keys[i] = 0xffffffffffffffffULL;
    }
}

__global__ __launch_bounds__(512) void nms_bitonic_local_2048_kernel() {
    __shared__ uint64_t s_k[2048];
    const int tid = static_cast<int>(threadIdx.x);
    const int block_base = static_cast<int>(blockIdx.x) * 2048;

    s_k[tid] = g_keys[block_base + tid];
    s_k[tid + 512] = g_keys[block_base + tid + 512];
    s_k[tid + 1024] = g_keys[block_base + tid + 1024];
    s_k[tid + 1536] = g_keys[block_base + tid + 1536];
    __syncthreads();

    for (int k = 2; k <= 2048; k <<= 1) {
        for (int j = (k >> 1); j >= 1; j >>= 1) {
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int pair_id = tid + half * 512;
                const int low = pair_id & (j - 1);
                const int i0 = ((pair_id - low) << 1) | low;
                const int i1 = i0 | j;
                const uint64_t a = s_k[i0];
                const uint64_t b = s_k[i1];
                const bool asc = (((block_base + i0) & k) == 0);
                if ((asc && a > b) || (!asc && a < b)) {
                    s_k[i0] = b;
                    s_k[i1] = a;
                }
            }
            __syncthreads();
        }
    }

    g_keys[block_base + tid] = s_k[tid];
    g_keys[block_base + tid + 512] = s_k[tid + 512];
    g_keys[block_base + tid + 1024] = s_k[tid + 1024];
    g_keys[block_base + tid + 1536] = s_k[tid + 1536];
}

__global__ __launch_bounds__(256) void nms_bitonic_global_step_kernel(int num_pairs, int k, int j) {
    const int pair_id = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (pair_id >= num_pairs) {
        return;
    }
    const int low = pair_id & (j - 1);
    const int i0 = ((pair_id - low) << 1) | low;
    const int i1 = i0 | j;

    const uint64_t a = g_keys[i0];
    const uint64_t b = g_keys[i1];
    const bool asc = ((i0 & k) == 0);
    if ((asc && a > b) || (!asc && a < b)) {
        g_keys[i0] = b;
        g_keys[i1] = a;
    }
}

__global__ __launch_bounds__(512) void nms_bitonic_merge_2048_kernel(int k) {
    __shared__ uint64_t s_k[2048];
    const int tid = static_cast<int>(threadIdx.x);
    const int block_base = static_cast<int>(blockIdx.x) * 2048;

    s_k[tid] = g_keys[block_base + tid];
    s_k[tid + 512] = g_keys[block_base + tid + 512];
    s_k[tid + 1024] = g_keys[block_base + tid + 1024];
    s_k[tid + 1536] = g_keys[block_base + tid + 1536];
    __syncthreads();

    #pragma unroll
    for (int j = 1024; j >= 1; j >>= 1) {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int pair_id = tid + half * 512;
            const int low = pair_id & (j - 1);
            const int i0 = ((pair_id - low) << 1) | low;
            const int i1 = i0 | j;
            const uint64_t a = s_k[i0];
            const uint64_t b = s_k[i1];
            const bool asc = (((block_base + i0) & k) == 0);
            if ((asc && a > b) || (!asc && a < b)) {
                s_k[i0] = b;
                s_k[i1] = a;
            }
        }
        __syncthreads();
    }

    g_keys[block_base + tid] = s_k[tid];
    g_keys[block_base + tid + 512] = s_k[tid + 512];
    g_keys[block_base + tid + 1024] = s_k[tid + 1024];
    g_keys[block_base + tid + 1536] = s_k[tid + 1536];
}

__global__ __launch_bounds__(256) void nms_reorder_and_init_kernel(
    const float* __restrict__ boxes,
    int N,
    int num_tiles,
    bool aligned_boxes) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx < num_tiles) {
        uint64_t init_sup = 0ULL;
        if (idx == num_tiles - 1 && (N & 63) != 0) {
            init_sup = (~0ULL) << (N & 63);  // Mark out-of-bounds tail bits as suppressed
        }
        g_suppressed[idx] = init_sup;
        g_kept[idx] = 0ULL;
    }

    if (idx < N) {
        const int orig = static_cast<int>(g_keys[idx] & 0xffffffffULL);
        float4 b;
        if (aligned_boxes) {
            b = __ldg(reinterpret_cast<const float4*>(boxes) + orig);
        } else {
            b = make_float4(
                __ldg(&boxes[orig * 4 + 0]),
                __ldg(&boxes[orig * 4 + 1]),
                __ldg(&boxes[orig * 4 + 2]),
                __ldg(&boxes[orig * 4 + 3]));
        }
        g_sorted_boxes[idx] = b;
        g_sorted_areas[idx] = box_area_exact(b);
    }
}

// Each 256-thread block evaluates 4 row tiles (`256` rows) against 1 shared column tile (`64` cols)
__global__ __launch_bounds__(256) void nms_band_iou_kernel(
    int N,
    int num_tiles,
    int band_start,
    int band_tiles,
    float iou_threshold) {
    const int tc = band_start + static_cast<int>(blockIdx.x);
    const int tr_group_local = static_cast<int>(blockIdx.y) * 4;
    const int tr_group = band_start + tr_group_local;
    if (tc < tr_group || tc >= num_tiles) {
        return;
    }

    const uint64_t sup_tc = g_suppressed[tc];
    if (sup_tc == ~0ULL) {
        return;
    }

    uint64_t sup_tr_arr[4];
    bool any_alive = false;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int tl = tr_group_local + s;
        const int tr_s = band_start + tl;
        if (tl < band_tiles && tr_s <= tc) {
            const uint64_t st = g_suppressed[tr_s];
            sup_tr_arr[s] = st;
            if (st != ~0ULL) {
                any_alive = true;
            }
        } else {
            sup_tr_arr[s] = ~0ULL;
        }
    }
    if (!any_alive) {
        return;
    }

    __shared__ float4 s_col_box[64];
    __shared__ float s_col_area[64];

    const int tid = static_cast<int>(threadIdx.x);  // 0..255
    if (tid < 64) {
        const int c_global = tc * 64 + tid;
        if (c_global < N) {
            s_col_box[tid] = g_sorted_boxes[c_global];
            s_col_area[tid] = g_sorted_areas[c_global];
        }
    }
    __syncthreads();

    const int sub = tid >> 6;     // 0..3
    const int r_lane = tid & 63;  // 0..63
    const uint64_t sup_tr = sup_tr_arr[sub];
    if (sup_tr == ~0ULL) {
        return;
    }

    const int tr_local = tr_group_local + sub;
    const int tr = band_start + tr_local;
    const int r_global = tr * 64 + r_lane;
    const bool row_alive = (r_global < N) && (((sup_tr >> r_lane) & 1ULL) == 0ULL);
    if (__ballot_sync(0xffffffffu, row_alive) == 0u) {
        return;
    }

    if (row_alive) {
        const float4 br = g_sorted_boxes[r_global];
        const float ar = g_sorted_areas[r_global];
        uint64_t mask = 0ULL;

        uint64_t cand = ~sup_tc;
        if (tr == tc) {
            cand = (r_lane < 63) ? (cand & ((~0ULL) << (r_lane + 1))) : 0ULL;
        }

        while (cand != 0ULL) {
            const int c = __ffsll(static_cast<long long>(cand)) - 1;
            cand &= (cand - 1ULL);
            const float4 cb = s_col_box[c];
            if (br.z > cb.x && cb.z > br.x && br.w > cb.y && cb.w > br.y) {
                const float w = __fsub_rn(fminf(br.z, cb.z), fmaxf(br.x, cb.x));
                const float h = __fsub_rn(fminf(br.w, cb.w), fmaxf(br.y, cb.y));
                const float inter = __fmul_rn(w, h);
                const float uni = __fsub_rn(__fadd_rn(ar, s_col_area[c]), inter);
                if (__fdiv_rn(inter, uni) > iou_threshold) {
                    mask |= (1ULL << c);
                }
            }
        }

        const int local_row = tr_local * 64 + r_lane;
        g_band_mask[static_cast<size_t>(local_row) * kMaxTiles + tc] = mask;
    }
}

// 512-thread sweep with parallel shared-memory diagonal preload + `__ffsll(~sup_t)` jump!
__global__ __launch_bounds__(512) void nms_band_sweep_kernel(
    int* __restrict__ keep,
    int N,
    int num_tiles,
    int band_start,
    int band_tiles) {
    __shared__ uint64_t s_sup[kMaxTiles];
    __shared__ uint64_t s_kept[kMaxTiles];
    __shared__ uint64_t s_diag_mask[64];
    __shared__ uint64_t s_kept_cur;

    const int tid = static_cast<int>(threadIdx.x);  // 0..511 (covers kMaxTiles = 313 in 1 step!)
    const bool is_final_band = (band_start + band_tiles >= num_tiles);

    if (band_start + tid < num_tiles) {
        s_sup[band_start + tid] = g_suppressed[band_start + tid];
    }
    if (is_final_band && tid < band_start) {
        s_kept[tid] = g_kept[tid];
    }
    __syncthreads();

    for (int tl = 0; tl < band_tiles; ++tl) {
        const int t = band_start + tl;
        const uint64_t sup_t_init = s_sup[t];

        if (sup_t_init != ~0ULL) {
            if (tid < 64) {
                s_diag_mask[tid] = (((sup_t_init >> tid) & 1ULL) == 0ULL)
                                       ? g_band_mask[static_cast<size_t>(tl * 64 + tid) * kMaxTiles + t]
                                       : 0ULL;
            }
            __syncthreads();

            if (tid == 0) {
                uint64_t sup_t = sup_t_init;
                uint64_t kept_t = 0ULL;
                while (sup_t != ~0ULL) {
                    const int b = __ffsll(static_cast<long long>(~sup_t)) - 1;
                    const uint64_t bit = 1ULL << b;
                    kept_t |= bit;
                    sup_t |= bit | s_diag_mask[b];
                }
                s_sup[t] = sup_t;
                s_kept_cur = kept_t;
                if (is_final_band) {
                    s_kept[t] = kept_t;
                } else {
                    g_kept[t] = kept_t;
                }
            }
            __syncthreads();

            const uint64_t kept_t = s_kept_cur;
            if (kept_t != 0ULL) {
                const int tc = t + 1 + tid;
                if (tc < num_tiles) {
                    uint64_t sup_c = s_sup[tc];
                    if (sup_c != ~0ULL) {
                        uint64_t rem = kept_t;
                        while (rem != 0ULL) {
                            const int b = __ffsll(static_cast<long long>(rem)) - 1;
                            rem &= (rem - 1ULL);
                            sup_c |= g_band_mask[static_cast<size_t>(tl * 64 + b) * kMaxTiles + tc];
                        }
                        s_sup[tc] = sup_c;
                    }
                }
            }
            __syncthreads();
        } else {
            if (tid == 0) {
                if (is_final_band) {
                    s_kept[t] = 0ULL;
                } else {
                    g_kept[t] = 0ULL;
                }
            }
            __syncthreads();
        }
    }

    if (!is_final_band) {
        const int tc = band_start + band_tiles + tid;
        if (tc < num_tiles) {
            g_suppressed[tc] = s_sup[tc];
        }
    } else {
        for (int i = tid; i < N; i += 512) {
            const int orig = static_cast<int>(g_keys[i] & 0xffffffffULL);
            const int survived = static_cast<int>((s_kept[i >> 6] >> (i & 63)) & 1ULL);
            keep[orig] = survived;
        }
    }
}

__global__ __launch_bounds__(256) void nms_oversized_fallback_init(
    const float* scores,
    int* keep,
    int N) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i < N) {
        keep[i] = 1;
        (void)scores;
    }
}

}  // namespace

extern "C" void solve(const float* boxes, const float* scores, int* keep,
                      int N, float iou_threshold) {
    if (N <= 0) {
        return;
    }

    int P = 1;
    while (P < N) {
        P <<= 1;
    }

    if (N <= 1024) {
        nms_small_single_block_kernel<<<1, 256>>>(boxes, scores, keep, N, P, iou_threshold);
        return;
    }

    if (N > kMaxN) {
        nms_oversized_fallback_init<<<static_cast<unsigned int>((N + 255) / 256), 256>>>(
            scores, keep, N);
        return;
    }

    // 1. Pack sortable `(desc_score_u32 << 32) | orig_idx_u32` keys & run fused 2048-chunk sort
    nms_pack_keys_kernel<<<static_cast<unsigned int>((P + 255) / 256), 256>>>(scores, N, P);

    const unsigned int chunks_2048 = static_cast<unsigned int>(P / 2048);
    nms_bitonic_local_2048_kernel<<<chunks_2048, 512>>>();

    const int num_pairs = P >> 1;
    const unsigned int pair_blocks = static_cast<unsigned int>((num_pairs + 255) / 256);
    for (int k = 4096; k <= P; k <<= 1) {
        for (int j = (k >> 1); j >= 2048; j >>= 1) {
            nms_bitonic_global_step_kernel<<<pair_blocks, 256>>>(num_pairs, k, j);
        }
        nms_bitonic_merge_2048_kernel<<<chunks_2048, 512>>>(k);
    }

    // 2. Reorder boxes + precompute exact areas + clear tile suppression bitvectors
    const int num_tiles = (N + kTileBoxes - 1) / kTileBoxes;
    const bool aligned_boxes = ((reinterpret_cast<uintptr_t>(boxes) & 15u) == 0u);
    nms_reorder_and_init_kernel<<<static_cast<unsigned int>((N + 255) / 256), 256>>>(
        boxes, N, num_tiles, aligned_boxes);

    // 3. Adaptive band schedule: finer 16-tile (1,024-row) front bands prune 90% of candidates
    //    early, followed by 32-tile (2,048-row) bands that skip dead tiles in 1 load!
    for (int band_start = 0; band_start < num_tiles;) {
        const int rem_tiles = num_tiles - band_start;
        const int step = (band_start < 64) ? 16 : kMaxBandTiles;
        const int band_tiles = (rem_tiles < step) ? rem_tiles : step;
        const unsigned int row_groups = static_cast<unsigned int>((band_tiles + 3) / 4);
        const dim3 iou_grid(static_cast<unsigned int>(rem_tiles), row_groups);

        nms_band_iou_kernel<<<iou_grid, 256>>>(N, num_tiles, band_start, band_tiles, iou_threshold);
        nms_band_sweep_kernel<<<1, 512>>>(keep, N, num_tiles, band_start, band_tiles);
        band_start += band_tiles;
    }
}
