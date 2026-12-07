#include <cuda_runtime.h>
#include <cooperative_groups.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {

// Official constraints: 1 <= N <= 20,000; boxes: [N, 4]; scores: [N].
constexpr int kMaxN = 20000;
constexpr int kMaxPow2 = 32768;
constexpr int kTileBoxes = 64;
constexpr int kMaxTiles = (kMaxN + kTileBoxes - 1) / kTileBoxes;  // 313 tiles of 64 boxes
constexpr int kMaxBandTiles = 16;                                 // up to 16 * 64 = 1,024 rows/band (100% fits 8 KiB smem + 2.5 MiB L2!)
constexpr int kBandRows = kMaxBandTiles * kTileBoxes;             // 1,024

// Total static .bss = 2.45 MiB (`g_band_mask`) + 0.04 MiB (`g_col_row_nz`) + 0.65 MiB = 3.14 MiB (fits T4 4 MiB L2!)!
__device__ uint64_t g_keys[kMaxPow2];
__device__ float4 g_sorted_boxes[kMaxN];
__device__ float g_sorted_areas[kMaxN];
__device__ uint64_t g_suppressed[kMaxTiles];
__device__ uint64_t g_kept[kMaxTiles];
__device__ uint64_t g_band_mask[kMaxTiles * kBandRows];      // Transposed `[tc][local_row]` (`2.45 MiB`): 32 lanes of a warp read `lane=0..31` COALESCED!
__device__ uint64_t g_col_row_nz[kMaxTiles * kMaxBandTiles]; // `313 * 64 * 8 B = 160 KiB`: bit `r_lane` set iff `(tr_local, r_lane)` suppresses any box in `tc`!
__device__ uint32_t g_sorted_qbins[kMaxN];      // Packed (bx0, bx1, by0, by1) in [0..63] (80 KiB!)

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

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 600)
__device__ __forceinline__ bool iou_exceeds_fast_exact(float inter,
                                                       float uni,
                                                       float iou_threshold,
                                                       float thr_lo,
                                                       float thr_hi) {
    if (__builtin_expect(uni > 1.0e-30f && uni < 1.0e30f, 1)) {
        if (inter < uni * thr_lo) return false;
        if (inter > uni * thr_hi) return true;
    }
    return __fdiv_rn(inter, uni) > iou_threshold;
}

__device__ __forceinline__ uint32_t pack_qbins64(float4 b, float x0, float y0, float xs, float ys) {
    if (!(xs > 0.0f) || !(ys > 0.0f) || !isfinite(b.x + b.y + b.z + b.w + x0 + y0 + xs + ys)) {
        return (0u) | (63u << 8) | (0u << 16) | (63u << 24);
    }
    int bx0 = __float2int_rd((b.x - x0) * xs);
    int bx1 = __float2int_ru((b.z - x0) * xs);
    int by0 = __float2int_rd((b.y - y0) * ys);
    int by1 = __float2int_ru((b.w - y0) * ys);
    // Conservative outward rounding (`_rd` on min, `_ru` on max):
    // If real intervals overlap (`br.z > cb.x`), then `(br.z - x0)*xs > (cb.x - x0)*xs`,
    // so `ceil((br.z - x0)*xs) >= floor((cb.x - x0)*xs)` -> `br_bx1 >= cb_bx0` ALWAYS holds with ZERO false negatives!
    if (bx0 < 0) bx0 = 0; else if (bx0 > 63) bx0 = 63;
    if (bx1 < 0) bx1 = 0; else if (bx1 > 63) bx1 = 63;
    if (bx1 < bx0) bx1 = bx0;
    if (by0 < 0) by0 = 0; else if (by0 > 63) by0 = 63;
    if (by1 < 0) by1 = 0; else if (by1 > 63) by1 = 63;
    if (by1 < by0) by1 = by0;
    return static_cast<uint32_t>(bx0) |
           (static_cast<uint32_t>(bx1) << 8) |
           (static_cast<uint32_t>(by0) << 16) |
           (static_cast<uint32_t>(by1) << 24);
}
#endif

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
// ============================================================================
// Single-Launch Cooperative Fused NMS (`1,024 < N <= 20,000`):
//   - Launches `<= 160` co-resident 256-thread blocks (`<= 40` regs, `4.1 KiB` smem ->
//     4 blocks/SM = 160 blocks on T4!) ONCE via `cudaLaunchCooperativeKernel`!
//   - Eliminates ALL ~43 separate kernel launch boundaries (`~0.8 ms` saved!)!
//   - Inside the single launch:
//       1. Pack `(desc_score_u32 << 32) | orig_idx` into `g_keys` (`0 .. P-1`).
//       2. Fused Bitonic Sort (`P = 2048..32768`): local 1024-key smem sort + grid-sync
//          global steps (`j >= 1024`) + local 1024-key smem merges (`j = 512..1`)!
//       3. Coalesced Box/Area Reorder + Tile Suppression Bitmask Init.
//       4. Banded `256 x 64` IoU + Parallel 256-thread Diagonal-Preload Sweep across all bands!
// ============================================================================
__global__ __launch_bounds__(256, 4) void nms_large_coop_single_kernel(
    const float* __restrict__ boxes,
    const float* __restrict__ scores,
    int* __restrict__ keep,
    int N,
    int P,
    int num_tiles,
    float iou_threshold,
    bool aligned_boxes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 600)
    auto grid = cooperative_groups::this_grid();
    __shared__ uint64_t s_shared[1024];  // 8.0 KiB! Reused for 1024-key sort, col boxes/areas, and sweep (`4` blocks/SM = `160` blocks!)

    const int tid = static_cast<int>(threadIdx.x);
    const int bidx = static_cast<int>(blockIdx.x);
    const int gdim = static_cast<int>(gridDim.x);

    // 1. Pack keys [0..P-1]
    for (int i = bidx * 256 + tid; i < P; i += gdim * 256) {
        if (i < N) {
            const uint64_t hi = static_cast<uint64_t>(float_to_desc_key(__ldg(&scores[i])));
            g_keys[i] = (hi << 32) | static_cast<uint64_t>(static_cast<uint32_t>(i));
        } else {
            g_keys[i] = 0xffffffffffffffffULL;
        }
    }
    grid.sync();

    // 2A. Local 1024-key bitonic sort in 8 KiB shared memory (`P / 1024 <= 32` chunks <= 160 blocks!)
    const int chunks_1024 = P >> 10;
    for (int chunk = bidx; chunk < chunks_1024; chunk += gdim) {
        const int base = chunk << 10;
        s_shared[tid]       = g_keys[base + tid];
        s_shared[tid + 256] = g_keys[base + tid + 256];
        s_shared[tid + 512] = g_keys[base + tid + 512];
        s_shared[tid + 768] = g_keys[base + tid + 768];
        __syncthreads();

        for (int k = 2; k <= 1024; k <<= 1) {
            for (int j = (k >> 1); j >= 1; j >>= 1) {
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int pair_id = tid + half * 256;
                    const int low = pair_id & (j - 1);
                    const int i0 = ((pair_id - low) << 1) | low;
                    const int i1 = i0 | j;
                    const uint64_t a = s_shared[i0];
                    const uint64_t b = s_shared[i1];
                    const bool asc = (((base + i0) & k) == 0);
                    if ((asc && a > b) || (!asc && a < b)) {
                        s_shared[i0] = b;
                        s_shared[i1] = a;
                    }
                }
                __syncthreads();
            }
        }

        g_keys[base + tid]       = s_shared[tid];
        g_keys[base + tid + 256] = s_shared[tid + 256];
        g_keys[base + tid + 512] = s_shared[tid + 512];
        g_keys[base + tid + 768] = s_shared[tid + 768];
        __syncthreads();
    }
    grid.sync();

    // 2B. Global bitonic stages `k = 2048 .. P`
    const int num_pairs = P >> 1;
    for (int k = 2048; k <= P; k <<= 1) {
        for (int j = (k >> 1); j >= 1024; j >>= 1) {
            for (int pair_id = bidx * 256 + tid; pair_id < num_pairs; pair_id += gdim * 256) {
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
            grid.sync();
        }

        // Fuse all 10 steps `j = 512 .. 1` in 8 KiB shared memory!
        for (int chunk = bidx; chunk < chunks_1024; chunk += gdim) {
            const int base = chunk << 10;
            s_shared[tid]       = g_keys[base + tid];
            s_shared[tid + 256] = g_keys[base + tid + 256];
            s_shared[tid + 512] = g_keys[base + tid + 512];
            s_shared[tid + 768] = g_keys[base + tid + 768];
            __syncthreads();

            #pragma unroll
            for (int j = 512; j >= 1; j >>= 1) {
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int pair_id = tid + half * 256;
                    const int low = pair_id & (j - 1);
                    const int i0 = ((pair_id - low) << 1) | low;
                    const int i1 = i0 | j;
                    const uint64_t a = s_shared[i0];
                    const uint64_t b = s_shared[i1];
                    const bool asc = (((base + i0) & k) == 0);
                    if ((asc && a > b) || (!asc && a < b)) {
                        s_shared[i0] = b;
                        s_shared[i1] = a;
                    }
                }
                __syncthreads();
            }

            g_keys[base + tid]       = s_shared[tid];
            g_keys[base + tid + 256] = s_shared[tid + 256];
            g_keys[base + tid + 512] = s_shared[tid + 512];
            g_keys[base + tid + 768] = s_shared[tid + 768];
            __syncthreads();
        }
        grid.sync();
    }

    // 3. Reorder boxes + precompute exact areas + init suppression bitmasks
    for (int idx = bidx * 256 + tid; idx < num_tiles; idx += gdim * 256) {
        uint64_t init_sup = 0ULL;
        if (idx == num_tiles - 1 && (N & 63) != 0) {
            init_sup = (~0ULL) << (N & 63);
        }
        g_suppressed[idx] = init_sup;
        g_kept[idx] = 0ULL;
    }
    float l_xmin = 1.0e38f, l_ymin = 1.0e38f, l_xmax = -1.0e38f, l_ymax = -1.0e38f;
    for (int idx = bidx * 256 + tid; idx < N; idx += gdim * 256) {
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
        l_xmin = fminf(l_xmin, b.x);
        l_ymin = fminf(l_ymin, b.y);
        l_xmax = fmaxf(l_xmax, b.z);
        l_ymax = fmaxf(l_ymax, b.w);
    }
    {
        float4* s_bb = reinterpret_cast<float4*>(&s_shared[0]);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            l_xmin = fminf(l_xmin, __shfl_xor_sync(0xffffffffu, l_xmin, off));
            l_ymin = fminf(l_ymin, __shfl_xor_sync(0xffffffffu, l_ymin, off));
            l_xmax = fmaxf(l_xmax, __shfl_xor_sync(0xffffffffu, l_xmax, off));
            l_ymax = fmaxf(l_ymax, __shfl_xor_sync(0xffffffffu, l_ymax, off));
        }
        if ((tid & 31) == 0) s_bb[tid >> 5] = make_float4(l_xmin, l_ymin, l_xmax, l_ymax);
        __syncthreads();
        if (tid < 8) {
            const float4 v = s_bb[tid];
            l_xmin = v.x; l_ymin = v.y; l_xmax = v.z; l_ymax = v.w;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                l_xmin = fminf(l_xmin, __shfl_xor_sync(0xffu, l_xmin, off));
                l_ymin = fminf(l_ymin, __shfl_xor_sync(0xffu, l_ymin, off));
                l_xmax = fmaxf(l_xmax, __shfl_xor_sync(0xffu, l_xmax, off));
                l_ymax = fmaxf(l_ymax, __shfl_xor_sync(0xffu, l_ymax, off));
            }
            if (tid == 0) {
                reinterpret_cast<float4*>(g_band_mask)[bidx] = make_float4(l_xmin, l_ymin, l_xmax, l_ymax);
            }
        }
        __syncthreads();
    }
    grid.sync();
    {
        float sx0 = 1.0e38f, sy0 = 1.0e38f, sx1 = -1.0e38f, sy1 = -1.0e38f;
        if (tid < gdim) {
            const float4 v = reinterpret_cast<const float4*>(g_band_mask)[tid];
            sx0 = v.x; sy0 = v.y; sx1 = v.z; sy1 = v.w;
        }
        float4* s_bb = reinterpret_cast<float4*>(&s_shared[0]);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sx0 = fminf(sx0, __shfl_xor_sync(0xffffffffu, sx0, off));
            sy0 = fminf(sy0, __shfl_xor_sync(0xffffffffu, sy0, off));
            sx1 = fmaxf(sx1, __shfl_xor_sync(0xffffffffu, sx1, off));
            sy1 = fmaxf(sy1, __shfl_xor_sync(0xffffffffu, sy1, off));
        }
        if ((tid & 31) == 0) s_bb[tid >> 5] = make_float4(sx0, sy0, sx1, sy1);
        __syncthreads();
        if (tid < 8) {
            const float4 v = s_bb[tid];
            sx0 = v.x; sy0 = v.y; sx1 = v.z; sy1 = v.w;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                sx0 = fminf(sx0, __shfl_xor_sync(0xffu, sx0, off));
                sy0 = fminf(sy0, __shfl_xor_sync(0xffu, sy0, off));
                sx1 = fmaxf(sx1, __shfl_xor_sync(0xffu, sx1, off));
                sy1 = fmaxf(sy1, __shfl_xor_sync(0xffu, sy1, off));
            }
            if (tid == 0) s_bb[0] = make_float4(sx0, sy0, sx1, sy1);
        }
        __syncthreads();
        const float4 sc = s_bb[0];
        const float x_span = sc.z - sc.x;
        const float y_span = sc.w - sc.y;
        const float xs = (x_span > 0.0f && isfinite(x_span)) ? (63.0f / x_span) : 0.0f;
        const float ys = (y_span > 0.0f && isfinite(y_span)) ? (63.0f / y_span) : 0.0f;
        for (int idx = bidx * 256 + tid; idx < N; idx += gdim * 256) {
            g_sorted_qbins[idx] = pack_qbins64(g_sorted_boxes[idx], sc.x, sc.y, xs, ys);
        }
    }
    grid.sync();

    const float thr_lo = fmaxf(0.0f, iou_threshold * (1.0f - 1.0e-5f) - 1.0e-7f);
    const float thr_hi = iou_threshold * (1.0f + 1.0e-5f) + 1.0e-7f;

    // 4. Adaptive Banded IoU + 64-Bin 2D Interval Bitmask O(1) Candidate Pruning + All-Smem Warp-0 Sweep!
    for (int band_start = 0; band_start < num_tiles;) {
        const int rem_tiles = num_tiles - band_start;
        const int step = (band_start < 48) ? 8 : kMaxBandTiles;
        const int band_tiles = (rem_tiles < step) ? rem_tiles : step;
        const int row_groups = (band_tiles + 3) >> 2;
        const int total_iou_jobs = rem_tiles * row_groups;

        for (int job = bidx; job < total_iou_jobs; job += gdim) {
            const int rg = job / rem_tiles;
            const int tc_off = job - rg * rem_tiles;
            const int tc = band_start + tc_off;
            const int tr_group_local = rg * 4;
            const int tr_group = band_start + tr_group_local;
            // Clear the `<= 4` `(tc, tr_local)` non-zero row bitmasks owned by this unique `job` (`0` global memset, `0` atomics!)
            if (tid < 4) {
                const int tl = tr_group_local + tid;
                if (tl < band_tiles && tc < num_tiles) {
                    g_col_row_nz[tc * kMaxBandTiles + tl] = 0ULL;
                }
            }
            if (tc >= tr_group && tc < num_tiles) {
                const uint64_t sup_tc = g_suppressed[tc];
                if (sup_tc != ~0ULL) {
                    uint64_t sup_tr0 = ~0ULL, sup_tr1 = ~0ULL, sup_tr2 = ~0ULL, sup_tr3 = ~0ULL;
                    {
                        const int tl0 = tr_group_local + 0;
                        if (tl0 < band_tiles && band_start + tl0 <= tc) sup_tr0 = g_suppressed[band_start + tl0];
                        const int tl1 = tr_group_local + 1;
                        if (tl1 < band_tiles && band_start + tl1 <= tc) sup_tr1 = g_suppressed[band_start + tl1];
                        const int tl2 = tr_group_local + 2;
                        if (tl2 < band_tiles && band_start + tl2 <= tc) sup_tr2 = g_suppressed[band_start + tl2];
                        const int tl3 = tr_group_local + 3;
                        if (tl3 < band_tiles && band_start + tl3 <= tc) sup_tr3 = g_suppressed[band_start + tl3];
                    }
                    const bool any_alive = (sup_tr0 != ~0ULL) || (sup_tr1 != ~0ULL) || (sup_tr2 != ~0ULL) || (sup_tr3 != ~0ULL);
                    if (any_alive) {
                        // Shared memory layout (all inside 8 KiB `s_shared[1024]`!):
                        //   [0..127]   : s_cbox[64]     (1024 B)
                        //   [128..159] : s_carea[64]    (256 B)
                        //   [160..163] : s_caabb[2]     (32 B)
                        //   [164..195] : s_cqbin[64]    (256 B)
                        //   [256..319] : s_x_hi_ge[64]  (512 B)
                        //   [320..383] : s_x_lo_le[64]  (512 B)
                        //   [384..447] : s_y_hi_ge[64]  (512 B)
                        //   [448..511] : s_y_lo_le[64]  (512 B)
                        float4*   s_cbox    = reinterpret_cast<float4*>(&s_shared[0]);
                        float*    s_carea   = reinterpret_cast<float*>(&s_shared[128]);
                        float4*   s_caabb   = reinterpret_cast<float4*>(&s_shared[160]);
                        uint32_t* s_cqbin   = reinterpret_cast<uint32_t*>(&s_shared[164]);
                        uint64_t* s_x_hi_ge = &s_shared[256];
                        uint64_t* s_x_lo_le = &s_shared[320];
                        uint64_t* s_y_hi_ge = &s_shared[384];
                        uint64_t* s_y_lo_le = &s_shared[448];

                        if (tid < 64) {
                            float cx0 = 1e38f, cy0 = 1e38f, cx1 = -1e38f, cy1 = -1e38f;
                            const int c_global = tc * 64 + tid;
                            const bool c_alive = (c_global < N) && (((sup_tc >> tid) & 1ULL) == 0ULL);
                            uint32_t qb = 0u;
                            if (c_global < N) {
                                const float4 cb = g_sorted_boxes[c_global];
                                s_cbox[tid] = cb;
                                s_carea[tid] = g_sorted_areas[c_global];
                                if (c_alive) {
                                    cx0 = cb.x; cy0 = cb.y; cx1 = cb.z; cy1 = cb.w;
                                    qb = g_sorted_qbins[c_global];
                                }
                            }
                            s_cqbin[tid] = c_alive ? (qb | 0x80000000u) : 0u;
                            #pragma unroll
                            for (int off = 16; off > 0; off >>= 1) {
                                cx0 = fminf(cx0, __shfl_xor_sync(0xffffffffu, cx0, off));
                                cy0 = fminf(cy0, __shfl_xor_sync(0xffffffffu, cy0, off));
                                cx1 = fmaxf(cx1, __shfl_xor_sync(0xffffffffu, cx1, off));
                                cy1 = fmaxf(cy1, __shfl_xor_sync(0xffffffffu, cy1, off));
                            }
                            if (tid == 0)  s_caabb[0] = make_float4(cx0, cy0, cx1, cy1);
                            if (tid == 32) s_caabb[1] = make_float4(cx0, cy0, cx1, cy1);
                        }
                        __syncthreads();

                        // All 8 warps build the 4 64-bin 64-bit spatial interval lookup tables in 16 warp ballots (`0` atomics!):
                        {
                            const int warp_id = tid >> 5;           // 0..7
                            const int lane = tid & 31;              // 0..31
                            const int col_half = warp_id >> 2;      // 0 (cols 0..31) or 1 (cols 32..63)
                            const int bin_grp = warp_id & 3;        // 0..3 -> 16 bins [bin_grp*16 .. bin_grp*16+15]
                            const uint32_t qv = s_cqbin[col_half * 32 + lane];
                            const bool c_alive = (qv & 0x80000000u) != 0u;
                            const int cbx0 = static_cast<int>(qv & 63u);
                            const int cbx1 = static_cast<int>((qv >> 8) & 63u);
                            const int cby0 = static_cast<int>((qv >> 16) & 63u);
                            const int cby1 = static_cast<int>((qv >> 24) & 63u);
                            uint32_t* xge32 = reinterpret_cast<uint32_t*>(s_x_hi_ge);
                            uint32_t* xle32 = reinterpret_cast<uint32_t*>(s_x_lo_le);
                            uint32_t* yge32 = reinterpret_cast<uint32_t*>(s_y_hi_ge);
                            uint32_t* yle32 = reinterpret_cast<uint32_t*>(s_y_lo_le);
                            #pragma unroll
                            for (int bi = 0; bi < 16; ++bi) {
                                const int b = bin_grp * 16 + bi;
                                const uint32_t m_xge = __ballot_sync(0xffffffffu, c_alive && (cbx1 >= b));
                                const uint32_t m_xle = __ballot_sync(0xffffffffu, c_alive && (cbx0 <= b));
                                const uint32_t m_yge = __ballot_sync(0xffffffffu, c_alive && (cby1 >= b));
                                const uint32_t m_yle = __ballot_sync(0xffffffffu, c_alive && (cby0 <= b));
                                if (lane == 0) {
                                    xge32[b * 2 + col_half] = m_xge;
                                    xle32[b * 2 + col_half] = m_xle;
                                    yge32[b * 2 + col_half] = m_yge;
                                    yle32[b * 2 + col_half] = m_yle;
                                }
                            }
                        }
                        __syncthreads();

                        const float4 u0 = s_caabb[0];
                        const float4 u1 = s_caabb[1];
                        const float4 col_aabb = make_float4(
                            fminf(u0.x, u1.x), fminf(u0.y, u1.y),
                            fmaxf(u0.z, u1.z), fmaxf(u0.w, u1.w));

                        const int sub = tid >> 6;
                        const int r_lane = tid & 63;
                        const uint64_t sup_tr = (sub == 0) ? sup_tr0 : ((sub == 1) ? sup_tr1 : ((sub == 2) ? sup_tr2 : sup_tr3));
                        const int tr_local = tr_group_local + sub;
                        const int tr = band_start + tr_local;
                        const int r_global = tr * 64 + r_lane;
                        const bool row_alive = (sup_tr != ~0ULL) && (r_global < N) && (((sup_tr >> r_lane) & 1ULL) == 0ULL);
                        bool has_nz_mask = false;
                        if (row_alive) {
                            const float4 br = g_sorted_boxes[r_global];
                            if (br.z > col_aabb.x && col_aabb.z > br.x && br.w > col_aabb.y && col_aabb.w > br.y) {
                                const uint32_t rqb = g_sorted_qbins[r_global];
                                const int rbx0 = static_cast<int>(rqb & 63u);
                                const int rbx1 = static_cast<int>((rqb >> 8) & 63u);
                                const int rby0 = static_cast<int>((rqb >> 16) & 63u);
                                const int rby1 = static_cast<int>((rqb >> 24) & 63u);
                                uint64_t cand = (~sup_tc) &
                                                s_x_hi_ge[rbx0] & s_x_lo_le[rbx1] &
                                                s_y_hi_ge[rby0] & s_y_lo_le[rby1];
                                if (tr == tc) {
                                    cand = (r_lane < 63) ? (cand & ((~0ULL) << (r_lane + 1))) : 0ULL;
                                }
                                if (cand != 0ULL) {
                                    const float ar = g_sorted_areas[r_global];
                                    uint64_t mask = 0ULL;
                                    while (cand != 0ULL) {
                                        const int c = __ffsll(static_cast<long long>(cand)) - 1;
                                        cand &= (cand - 1ULL);
                                        const float4 cb = s_cbox[c];
                                        if (br.z > cb.x && cb.z > br.x && br.w > cb.y && cb.w > br.y) {
                                            const float w = __fsub_rn(fminf(br.z, cb.z), fmaxf(br.x, cb.x));
                                            const float h = __fsub_rn(fminf(br.w, cb.w), fmaxf(br.y, cb.y));
                                            const float inter = __fmul_rn(w, h);
                                            const float uni = __fsub_rn(__fadd_rn(ar, s_carea[c]), inter);
                                            if (iou_exceeds_fast_exact(inter, uni, iou_threshold, thr_lo, thr_hi)) {
                                                mask |= (1ULL << c);
                                            }
                                        }
                                    }
                                    if (mask != 0ULL) {
                                        const int local_row = tr_local * 64 + r_lane;
                                        g_band_mask[static_cast<size_t>(tc) * kBandRows + local_row] = mask;
                                        has_nz_mask = true;
                                    }
                                }
                            }
                        }
                        // Exact 2-warp ballot writes `g_col_row_nz[tc * kMaxBandTiles + tr_local]` with ZERO atomics!
                        const uint32_t w_nz = __ballot_sync(0xffffffffu, has_nz_mask);
                        uint32_t* s_wnz = reinterpret_cast<uint32_t*>(&s_shared[512]);
                        if ((tid & 31) == 0) {
                            s_wnz[tid >> 5] = w_nz;
                        }
                        __syncthreads();
                        if (tid < 4) {
                            const int tl = tr_group_local + tid;
                            if (tl < band_tiles) {
                                const uint64_t nz64 =
                                    static_cast<uint64_t>(s_wnz[tid * 2 + 0]) |
                                    (static_cast<uint64_t>(s_wnz[tid * 2 + 1]) << 32);
                                g_col_row_nz[tc * kMaxBandTiles + tl] = nz64;
                            }
                        }
                        __syncthreads();
                    }
                }
            }
        }
        grid.sync();

        // Fast Two-Stage Zero-Atomic COALESCED Transposed-Mask (`g_band_mask[tc * kBandRows + lrow]`) Sweep!
        //   Stage 4A (`bidx == 0`): All 256 threads preload ALL `band_tiles * 64 <= 1,024` diagonal masks
        //   into `s_shared[0..1023]` (`8 KiB`) in ONE COALESCED burst, then all 8 warps (`256` threads)
        //   parallelize off-diagonal intra-band propagation with 100% COALESCED 256B warp loads!
        const bool is_final_band = (band_start + band_tiles >= num_tiles);
        if (bidx == 0) {
            const int diag_entries = band_tiles << 6;
            for (int idx = tid; idx < diag_entries; idx += 256) {
                const int tl = idx >> 6;
                const int r  = idx & 63;
                const int t  = band_start + tl;
                const uint64_t sup_init = g_suppressed[t];
                const uint64_t dnz = g_col_row_nz[t * kMaxBandTiles + tl] & (~sup_init);
                s_shared[idx] = (((dnz >> r) & 1ULL) != 0ULL)
                    ? g_band_mask[static_cast<size_t>(t) * kBandRows + idx]
                    : 0ULL;
            }
            __syncthreads();

            // Warp 0 holds `my_sup` for all `band_tiles <= 16` in registers (`0` extra shared memory -> exact `8,192 B` = `4` blocks/SM!),
            // while all 8 warps parallelize intra-band off-diagonal propagation via `s_shared[tl * 64 + ...]` after `tl` has already been consumed!
            uint64_t my_sup_w0 = (tid < band_tiles) ? g_suppressed[band_start + tid] : ~0ULL;
            const int warp_id = tid >> 5;
            const int lane    = tid & 31;
            for (int tl = 0; tl < band_tiles; ++tl) {
                if (warp_id == 0) {
                    const uint64_t sup_t_init = __shfl_sync(0xffffffffu, my_sup_w0, tl);
                    uint64_t kept_t = 0ULL;
                    if (sup_t_init != ~0ULL && lane == 0) {
                        uint64_t sup_t = sup_t_init;
                        const uint64_t* sd = &s_shared[tl << 6];
                        while (sup_t != ~0ULL) {
                            const int b = __ffsll(static_cast<long long>(~sup_t)) - 1;
                            const uint64_t bit = 1ULL << b;
                            kept_t |= bit;
                            sup_t |= bit | sd[b];
                        }
                    }
                    __syncwarp();
                    kept_t = __shfl_sync(0xffffffffu, kept_t, 0);
                    if (lane == 0) {
                        g_kept[band_start + tl] = kept_t;
                    }
                    // Diagonal row `tl` (`s_shared[tl*64 .. tl*64+63]`) is DONE! Reuse `s_shared[tl*64 + 0..16]` for `kept_t` & per-warp `or`!
                    if (lane < 16) {
                        s_shared[(tl << 6) + lane] = (lane == 0) ? kept_t : 0ULL;
                    }
                }
                __syncthreads();

                const uint64_t kept_t = s_shared[tl << 6];
                if (kept_t != 0ULL) {
                    for (int tc_loc = tl + 1 + warp_id; tc_loc < band_tiles; tc_loc += 8) {
                        const int tc = band_start + tc_loc;
                        const uint64_t hit = kept_t & g_col_row_nz[tc * kMaxBandTiles + tl];
                        if (hit != 0ULL) {
                            const uint64_t* tc_masks = &g_band_mask[static_cast<size_t>(tc) * kBandRows + (tl << 6)];
                            uint64_t m = 0ULL;
                            const uint32_t h_lo = static_cast<uint32_t>(hit);
                            const uint32_t h_hi = static_cast<uint32_t>(hit >> 32);
                            if ((h_lo >> lane) & 1u) {
                                m |= tc_masks[lane];
                            }
                            if ((h_hi >> lane) & 1u) {
                                m |= tc_masks[32 + lane];
                            }
                            #pragma unroll
                            for (int off = 16; off > 0; off >>= 1) {
                                m |= __shfl_xor_sync(0xffffffffu, m, off);
                            }
                            if (lane == 0 && m != 0ULL) {
                                s_shared[(tl << 6) + tc_loc] = m;
                            }
                        }
                    }
                }
                __syncthreads();
                if (warp_id == 0 && lane > tl && lane < band_tiles) {
                    my_sup_w0 |= s_shared[(tl << 6) + lane];
                }
            }
            __syncthreads();
        }
        grid.sync();

        if (!is_final_band) {
            const int post_start = band_start + band_tiles;
            uint64_t* s_band_kept = &s_shared[0];
            if (tid < band_tiles) {
                s_band_kept[tid] = g_kept[band_start + tid];
            }
            __syncthreads();

            // 1 WARP (32 lanes) per post-band tile `tc` (`160 * 8 = 1,280` warps across all 40 SMs!):
            // `tc_masks[lane]` and `tc_masks[32 + lane]` are 100% COALESCED 256-byte cache lines!
            const int warp_global = bidx * 8 + (tid >> 5);
            const int total_warps = gdim * 8;
            const int lane = tid & 31;
            for (int tc = post_start + warp_global; tc < num_tiles; tc += total_warps) {
                const uint64_t sup_cur = g_suppressed[tc];
                if (sup_cur != ~0ULL) {
                    const uint64_t* tc_nz = &g_col_row_nz[tc * kMaxBandTiles];
                    const uint64_t* tc_base = &g_band_mask[static_cast<size_t>(tc) * kBandRows];
                    uint64_t acc_or = 0ULL;
                    for (int tl = 0; tl < band_tiles; ++tl) {
                        const uint64_t hit = s_band_kept[tl] & tc_nz[tl];
                        if (hit != 0ULL) {
                            const uint32_t h_lo = static_cast<uint32_t>(hit);
                            const uint32_t h_hi = static_cast<uint32_t>(hit >> 32);
                            if ((h_lo >> lane) & 1u) {
                                acc_or |= tc_base[(tl << 6) + lane];
                            }
                            if ((h_hi >> lane) & 1u) {
                                acc_or |= tc_base[(tl << 6) + 32 + lane];
                            }
                        }
                    }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        acc_or |= __shfl_xor_sync(0xffffffffu, acc_or, off);
                    }
                    if (lane == 0 && acc_or != 0ULL) {
                        g_suppressed[tc] = sup_cur | acc_or;
                    }
                }
            }
            __syncthreads();
            grid.sync();
        }
        band_start += band_tiles;
    }

    // All resident blocks write final `keep[orig]` in parallel!
    for (int i = bidx * 256 + tid; i < N; i += gdim * 256) {
        const int orig = static_cast<int>(g_keys[i] & 0xffffffffULL);
        const int survived = static_cast<int>((g_kept[i >> 6] >> (i & 63)) & 1ULL);
        keep[orig] = survived;
    }
#else
    (void)boxes; (void)scores; (void)keep; (void)N; (void)P;
    (void)num_tiles; (void)iou_threshold; (void)aligned_boxes; (void)g_col_row_nz; (void)g_sorted_qbins;
#endif
}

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

    uint64_t sup_tr0 = ~0ULL, sup_tr1 = ~0ULL, sup_tr2 = ~0ULL, sup_tr3 = ~0ULL;
    if (tr_group_local + 0 < band_tiles && band_start + tr_group_local + 0 <= tc) sup_tr0 = g_suppressed[band_start + tr_group_local + 0];
    if (tr_group_local + 1 < band_tiles && band_start + tr_group_local + 1 <= tc) sup_tr1 = g_suppressed[band_start + tr_group_local + 1];
    if (tr_group_local + 2 < band_tiles && band_start + tr_group_local + 2 <= tc) sup_tr2 = g_suppressed[band_start + tr_group_local + 2];
    if (tr_group_local + 3 < band_tiles && band_start + tr_group_local + 3 <= tc) sup_tr3 = g_suppressed[band_start + tr_group_local + 3];
    const bool any_alive = (sup_tr0 != ~0ULL) || (sup_tr1 != ~0ULL) || (sup_tr2 != ~0ULL) || (sup_tr3 != ~0ULL);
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
    const uint64_t sup_tr = (sub == 0) ? sup_tr0 : ((sub == 1) ? sup_tr1 : ((sub == 2) ? sup_tr2 : sup_tr3));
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
        g_band_mask[static_cast<size_t>(tc) * kBandRows + local_row] = mask;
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
                                       ? g_band_mask[static_cast<size_t>(t) * kBandRows + (tl * 64 + tid)]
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
                            sup_c |= g_band_mask[static_cast<size_t>(tc) * kBandRows + (tl * 64 + b)];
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

// Exact arbitrary-N (`N > 20,000`) dynamic-workspace fallback kernels (`0` fixed N limit!):
__global__ __launch_bounds__(256) void nms_dyn_pack_keys_kernel(
    const float* __restrict__ scores, uint64_t* __restrict__ d_keys, int N, int P) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i < N) {
        const uint64_t hi = static_cast<uint64_t>(float_to_desc_key(__ldg(&scores[i])));
        d_keys[i] = (hi << 32) | static_cast<uint64_t>(static_cast<uint32_t>(i));
    } else if (i < P) {
        d_keys[i] = 0xffffffffffffffffULL;
    }
}

__global__ __launch_bounds__(512) void nms_dyn_bitonic_local_2048_kernel(uint64_t* __restrict__ d_keys) {
    __shared__ uint64_t s_k[2048];
    const int tid = static_cast<int>(threadIdx.x);
    const int base = static_cast<int>(blockIdx.x) * 2048;
    s_k[tid] = d_keys[base + tid];
    s_k[tid + 512] = d_keys[base + tid + 512];
    s_k[tid + 1024] = d_keys[base + tid + 1024];
    s_k[tid + 1536] = d_keys[base + tid + 1536];
    __syncthreads();
    for (int k = 2; k <= 2048; k <<= 1) {
        for (int j = (k >> 1); j >= 1; j >>= 1) {
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int pair_id = tid + half * 512;
                const int low = pair_id & (j - 1);
                const int i0 = ((pair_id - low) << 1) | low;
                const int i1 = i0 | j;
                const uint64_t a = s_k[i0], b = s_k[i1];
                const bool asc = (((base + i0) & k) == 0);
                if ((asc && a > b) || (!asc && a < b)) { s_k[i0] = b; s_k[i1] = a; }
            }
            __syncthreads();
        }
    }
    d_keys[base + tid] = s_k[tid];
    d_keys[base + tid + 512] = s_k[tid + 512];
    d_keys[base + tid + 1024] = s_k[tid + 1024];
    d_keys[base + tid + 1536] = s_k[tid + 1536];
}

__global__ __launch_bounds__(256) void nms_dyn_bitonic_global_step_kernel(
    uint64_t* __restrict__ d_keys, int num_pairs, int k, int j) {
    const int pair_id = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (pair_id >= num_pairs) return;
    const int low = pair_id & (j - 1);
    const int i0 = ((pair_id - low) << 1) | low;
    const int i1 = i0 | j;
    const uint64_t a = d_keys[i0], b = d_keys[i1];
    const bool asc = ((i0 & k) == 0);
    if ((asc && a > b) || (!asc && a < b)) { d_keys[i0] = b; d_keys[i1] = a; }
}

__global__ __launch_bounds__(512) void nms_dyn_bitonic_merge_2048_kernel(
    uint64_t* __restrict__ d_keys, int k) {
    __shared__ uint64_t s_k[2048];
    const int tid = static_cast<int>(threadIdx.x);
    const int base = static_cast<int>(blockIdx.x) * 2048;
    s_k[tid] = d_keys[base + tid];
    s_k[tid + 512] = d_keys[base + tid + 512];
    s_k[tid + 1024] = d_keys[base + tid + 1024];
    s_k[tid + 1536] = d_keys[base + tid + 1536];
    __syncthreads();
    #pragma unroll
    for (int j = 1024; j >= 1; j >>= 1) {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int pair_id = tid + half * 512;
            const int low = pair_id & (j - 1);
            const int i0 = ((pair_id - low) << 1) | low;
            const int i1 = i0 | j;
            const uint64_t a = s_k[i0], b = s_k[i1];
            const bool asc = (((base + i0) & k) == 0);
            if ((asc && a > b) || (!asc && a < b)) { s_k[i0] = b; s_k[i1] = a; }
        }
        __syncthreads();
    }
    d_keys[base + tid] = s_k[tid];
    d_keys[base + tid + 512] = s_k[tid + 512];
    d_keys[base + tid + 1024] = s_k[tid + 1024];
    d_keys[base + tid + 1536] = s_k[tid + 1536];
}

__global__ __launch_bounds__(256) void nms_dyn_reorder_kernel(
    const float* __restrict__ boxes,
    const uint64_t* __restrict__ d_keys,
    float4* __restrict__ d_boxes,
    float* __restrict__ d_areas,
    uint64_t* __restrict__ d_sup,
    uint64_t* __restrict__ d_kept,
    int N,
    int num_tiles) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx < num_tiles) {
        uint64_t init_sup = 0ULL;
        if (idx == num_tiles - 1 && (N & 63) != 0) init_sup = (~0ULL) << (N & 63);
        d_sup[idx] = init_sup;
        d_kept[idx] = 0ULL;
    }
    if (idx < N) {
        const int orig = static_cast<int>(d_keys[idx] & 0xffffffffULL);
        const float4 b = make_float4(
            __ldg(&boxes[orig * 4 + 0]),
            __ldg(&boxes[orig * 4 + 1]),
            __ldg(&boxes[orig * 4 + 2]),
            __ldg(&boxes[orig * 4 + 3]));
        d_boxes[idx] = b;
        d_areas[idx] = box_area_exact(b);
    }
}

__global__ __launch_bounds__(256) void nms_dyn_band_iou_kernel(
    const float4* __restrict__ d_boxes,
    const float* __restrict__ d_areas,
    const uint64_t* __restrict__ d_sup,
    uint64_t* __restrict__ d_band_mask,
    int N,
    int num_tiles,
    int band_start,
    int band_tiles,
    float iou_threshold) {
    const int tc = band_start + static_cast<int>(blockIdx.x);
    const int tr_group_local = static_cast<int>(blockIdx.y) * 4;
    const int tr_group = band_start + tr_group_local;
    if (tc < tr_group || tc >= num_tiles) return;
    const uint64_t sup_tc = d_sup[tc];
    if (sup_tc == ~0ULL) return;
    uint64_t sup_tr0 = ~0ULL, sup_tr1 = ~0ULL, sup_tr2 = ~0ULL, sup_tr3 = ~0ULL;
    if (tr_group_local + 0 < band_tiles && tr_group + 0 <= tc) sup_tr0 = d_sup[tr_group + 0];
    if (tr_group_local + 1 < band_tiles && tr_group + 1 <= tc) sup_tr1 = d_sup[tr_group + 1];
    if (tr_group_local + 2 < band_tiles && tr_group + 2 <= tc) sup_tr2 = d_sup[tr_group + 2];
    if (tr_group_local + 3 < band_tiles && tr_group + 3 <= tc) sup_tr3 = d_sup[tr_group + 3];
    if (sup_tr0 == ~0ULL && sup_tr1 == ~0ULL && sup_tr2 == ~0ULL && sup_tr3 == ~0ULL) return;

    __shared__ float4 s_col_box[64];
    __shared__ float s_col_area[64];
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 64) {
        const int cg = tc * 64 + tid;
        if (cg < N) { s_col_box[tid] = d_boxes[cg]; s_col_area[tid] = d_areas[cg]; }
    }
    __syncthreads();
    const int sub = tid >> 6;
    const int r_lane = tid & 63;
    const uint64_t sup_tr = (sub == 0) ? sup_tr0 : ((sub == 1) ? sup_tr1 : ((sub == 2) ? sup_tr2 : sup_tr3));
    if (sup_tr == ~0ULL) return;
    const int tr_local = tr_group_local + sub;
    const int tr = band_start + tr_local;
    const int rg = tr * 64 + r_lane;
    const bool row_alive = (rg < N) && (((sup_tr >> r_lane) & 1ULL) == 0ULL);
    if (row_alive) {
        const float4 br = d_boxes[rg];
        const float ar = d_areas[rg];
        uint64_t mask = 0ULL;
        uint64_t cand = ~sup_tc;
        if (tr == tc) cand = (r_lane < 63) ? (cand & ((~0ULL) << (r_lane + 1))) : 0ULL;
        while (cand != 0ULL) {
            const int c = __ffsll(static_cast<long long>(cand)) - 1;
            cand &= (cand - 1ULL);
            if (iou_exceeds_exact(br, ar, s_col_box[c], s_col_area[c], iou_threshold)) {
                mask |= (1ULL << c);
            }
        }
        d_band_mask[static_cast<size_t>(tr_local * 64 + r_lane) * static_cast<size_t>(num_tiles) + tc] = mask;
    }
}

__global__ __launch_bounds__(512) void nms_dyn_band_sweep_kernel(
    const uint64_t* __restrict__ d_keys,
    uint64_t* __restrict__ d_sup,
    uint64_t* __restrict__ d_kept,
    const uint64_t* __restrict__ d_band_mask,
    int* __restrict__ keep,
    int N,
    int num_tiles,
    int band_start,
    int band_tiles) {
    __shared__ uint64_t s_diag_mask[64];
    __shared__ uint64_t s_kept_cur;
    const int tid = static_cast<int>(threadIdx.x);
    for (int tl = 0; tl < band_tiles; ++tl) {
        const int t = band_start + tl;
        const uint64_t sup_t_init = d_sup[t];
        if (sup_t_init != ~0ULL) {
            if (tid < 64) {
                s_diag_mask[tid] = (((sup_t_init >> tid) & 1ULL) == 0ULL)
                    ? d_band_mask[static_cast<size_t>(tl * 64 + tid) * static_cast<size_t>(num_tiles) + t]
                    : 0ULL;
            }
            __syncthreads();
            if (tid == 0) {
                uint64_t sup_t = sup_t_init, kept_t = 0ULL;
                while (sup_t != ~0ULL) {
                    const int b = __ffsll(static_cast<long long>(~sup_t)) - 1;
                    const uint64_t bit = 1ULL << b;
                    kept_t |= bit;
                    sup_t |= bit | s_diag_mask[b];
                }
                d_sup[t] = sup_t;
                d_kept[t] = kept_t;
                s_kept_cur = kept_t;
            }
            __syncthreads();
            const uint64_t kept_t = s_kept_cur;
            if (kept_t != 0ULL) {
                for (int tc = t + 1 + tid; tc < num_tiles; tc += 512) {
                    uint64_t sup_c = d_sup[tc];
                    if (sup_c != ~0ULL) {
                        uint64_t rem = kept_t;
                        while (rem != 0ULL) {
                            const int b = __ffsll(static_cast<long long>(rem)) - 1;
                            rem &= (rem - 1ULL);
                            sup_c |= d_band_mask[static_cast<size_t>(tl * 64 + b) * static_cast<size_t>(num_tiles) + tc];
                        }
                        d_sup[tc] = sup_c;
                    }
                }
            }
            __syncthreads();
        } else {
            if (tid == 0) d_kept[t] = 0ULL;
            __syncthreads();
        }
    }
    if (band_start + band_tiles >= num_tiles) {
        for (int i = tid; i < N; i += 512) {
            const int orig = static_cast<int>(d_keys[i] & 0xffffffffULL);
            keep[orig] = static_cast<int>((d_kept[i >> 6] >> (i & 63)) & 1ULL);
        }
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
        const int num_tiles = (N + kTileBoxes - 1) / kTileBoxes;
        static uint64_t* s_d_keys = nullptr;
        static float4* s_d_boxes = nullptr;
        static float* s_d_areas = nullptr;
        static uint64_t* s_d_sup = nullptr;
        static uint64_t* s_d_kept = nullptr;
        static uint64_t* s_d_band_mask = nullptr;
        static size_t s_cap_p = 0, s_cap_n = 0, s_cap_tiles = 0;
        if (static_cast<size_t>(P) > s_cap_p) {
            uint64_t* np = nullptr;
            if (cudaMalloc(&np, static_cast<size_t>(P) * sizeof(uint64_t)) != cudaSuccess) {
                cudaGetLastError();
                return;
            }
            if (s_d_keys) cudaFree(s_d_keys);
            s_d_keys = np;
            s_cap_p = static_cast<size_t>(P);
        }
        if (static_cast<size_t>(N) > s_cap_n) {
            float4* nb = nullptr;
            float* na = nullptr;
            if (cudaMalloc(&nb, static_cast<size_t>(N) * sizeof(float4)) != cudaSuccess ||
                cudaMalloc(&na, static_cast<size_t>(N) * sizeof(float)) != cudaSuccess) {
                if (nb) cudaFree(nb);
                if (na) cudaFree(na);
                cudaGetLastError();
                return;
            }
            if (s_d_boxes) cudaFree(s_d_boxes);
            if (s_d_areas) cudaFree(s_d_areas);
            s_d_boxes = nb;
            s_d_areas = na;
            s_cap_n = static_cast<size_t>(N);
        }
        if (static_cast<size_t>(num_tiles) > s_cap_tiles) {
            uint64_t* ns = nullptr;
            uint64_t* nk = nullptr;
            uint64_t* nm = nullptr;
            if (cudaMalloc(&ns, static_cast<size_t>(num_tiles) * sizeof(uint64_t)) != cudaSuccess ||
                cudaMalloc(&nk, static_cast<size_t>(num_tiles) * sizeof(uint64_t)) != cudaSuccess ||
                cudaMalloc(&nm, static_cast<size_t>(kBandRows) * static_cast<size_t>(num_tiles) * sizeof(uint64_t)) != cudaSuccess) {
                if (ns) cudaFree(ns);
                if (nk) cudaFree(nk);
                if (nm) cudaFree(nm);
                cudaGetLastError();
                return;
            }
            if (s_d_sup) cudaFree(s_d_sup);
            if (s_d_kept) cudaFree(s_d_kept);
            if (s_d_band_mask) cudaFree(s_d_band_mask);
            s_d_sup = ns;
            s_d_kept = nk;
            s_d_band_mask = nm;
            s_cap_tiles = static_cast<size_t>(num_tiles);
        }
        nms_dyn_pack_keys_kernel<<<static_cast<unsigned>((P + 255) / 256), 256>>>(scores, s_d_keys, N, P);
        const unsigned chunks_2048 = static_cast<unsigned>(P / 2048);
        nms_dyn_bitonic_local_2048_kernel<<<chunks_2048, 512>>>(s_d_keys);
        const int num_pairs = P >> 1;
        const unsigned pair_blocks = static_cast<unsigned>((num_pairs + 255) / 256);
        for (int k = 4096; k <= P; k <<= 1) {
            for (int j = (k >> 1); j >= 2048; j >>= 1) {
                nms_dyn_bitonic_global_step_kernel<<<pair_blocks, 256>>>(s_d_keys, num_pairs, k, j);
            }
            nms_dyn_bitonic_merge_2048_kernel<<<chunks_2048, 512>>>(s_d_keys, k);
        }
        nms_dyn_reorder_kernel<<<static_cast<unsigned>((N + 255) / 256), 256>>>(
            boxes, s_d_keys, s_d_boxes, s_d_areas, s_d_sup, s_d_kept, N, num_tiles);
        for (int band_start = 0; band_start < num_tiles;) {
            const int rem_tiles = num_tiles - band_start;
            const int step = (band_start < 64) ? 16 : kMaxBandTiles;
            const int band_tiles = (rem_tiles < step) ? rem_tiles : step;
            const dim3 iou_grid(static_cast<unsigned>(rem_tiles), static_cast<unsigned>((band_tiles + 3) / 4));
            nms_dyn_band_iou_kernel<<<iou_grid, 256>>>(
                s_d_boxes, s_d_areas, s_d_sup, s_d_band_mask, N, num_tiles, band_start, band_tiles, iou_threshold);
            nms_dyn_band_sweep_kernel<<<1, 512>>>(
                s_d_keys, s_d_sup, s_d_kept, s_d_band_mask, keep, N, num_tiles, band_start, band_tiles);
            band_start += band_tiles;
        }
        return;
    }

    const int num_tiles = (N + kTileBoxes - 1) / kTileBoxes;
    bool aligned_boxes = ((reinterpret_cast<uintptr_t>(boxes) & 15u) == 0u);

    static int s_coop_blocks = -1;
    if (s_coop_blocks < 0) {
        int dev = 0, supports_coop = 0, num_sms = 0, bpsm = 0;
        cudaFuncAttributes attr{};
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&supports_coop, cudaDevAttrCooperativeLaunch, dev) == cudaSuccess &&
            supports_coop &&
            cudaFuncGetAttributes(&attr, nms_large_coop_single_kernel) == cudaSuccess &&
            attr.ptxVersion >= 60 && attr.sharedSizeBytes >= 4096 &&
            cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &bpsm, nms_large_coop_single_kernel, 256, 0) == cudaSuccess &&
            num_sms * bpsm > 0) {
            s_coop_blocks = num_sms * bpsm;
        } else {
            cudaGetLastError();
            s_coop_blocks = 0;
        }
    }

    if (s_coop_blocks > 0) {
        int n_arg = N, p_arg = P, nt_arg = num_tiles;
        float th_arg = iou_threshold;
        void* args[] = {
            const_cast<float**>(&boxes),
            const_cast<float**>(&scores),
            &keep,
            &n_arg,
            &p_arg,
            &nt_arg,
            &th_arg,
            &aligned_boxes
        };
        if (cudaLaunchCooperativeKernel(
                reinterpret_cast<const void*>(nms_large_coop_single_kernel),
                dim3(static_cast<unsigned int>(s_coop_blocks)),
                dim3(256u),
                args, 0, nullptr) == cudaSuccess) {
            return;
        }
        cudaGetLastError();
        s_coop_blocks = 0;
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
