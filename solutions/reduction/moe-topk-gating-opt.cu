#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

#ifndef MOE_SUBWARP
#define MOE_SUBWARP 8
#endif

#ifndef MOE_FAST_THREADS
#define MOE_FAST_THREADS 128
#endif

namespace {

constexpr int kWarp = 32;
constexpr int kFastThreads = MOE_FAST_THREADS;
static_assert(MOE_SUBWARP == 8 || MOE_SUBWARP == 16, "MOE_SUBWARP must be 8 or 16");
static_assert(kFastThreads >= kWarp && kFastThreads <= 1024 &&
                  (kFastThreads & (kFastThreads - 1)) == 0,
              "MOE_FAST_THREADS must be a power of two in [32, 1024]");
constexpr unsigned kFullMask = 0xffffffffu;

__device__ __forceinline__ bool is_better(float val_a, int idx_a, float val_b, int idx_b) {
    return (val_a > val_b) || (val_a == val_b && idx_a < idx_b);
}

// Compile-time index-ordered 4-choose-2 network (`base_idx + 0 < +1 < +2 < +3`):
// Every tie-break direction is known statically, reducing all 5 checks to single `>` / `>=` ops!
__device__ __forceinline__ void quad_top2_ordered(const float4& q,
                                                  int base_idx,
                                                  float& v1,
                                                  int& i1,
                                                  float& v2,
                                                  int& i2) {
    float a0 = q.x;
    int idx0 = base_idx;
    float a1 = q.y;
    int idx1 = base_idx + 1;
    if (a1 > a0) {
        float tv = a0; a0 = a1; a1 = tv;
        int ti = idx0; idx0 = idx1; idx1 = ti;
    }

    float a2 = q.z;
    int idx2 = base_idx + 2;
    float a3 = q.w;
    int idx3 = base_idx + 3;
    if (a3 > a2) {
        float tv = a2; a2 = a3; a3 = tv;
        int ti = idx2; idx2 = idx3; idx3 = ti;
    }

    // Every index in `{idx0, idx1}` is strictly `<` every index in `{idx2, idx3}`!
    if (a0 >= a2) {
        v1 = a0;
        i1 = idx0;
        if (a1 >= a2) {
            v2 = a1;
            i2 = idx1;
        } else {
            v2 = a2;
            i2 = idx2;
        }
    } else {
        v1 = a2;
        i1 = idx2;
        if (a0 >= a3) {
            v2 = a0;
            i2 = idx0;
        } else {
            v2 = a3;
            i2 = idx3;
        }
    }
}

// Merge two local top-2 pairs where EVERY index in `(a1, a2)` is strictly `<` `(b1, b2)`.
// Valid throughout `offset = 1 -> 2 -> 4` bottom-up reduction because at every stage,
// receiver lane `sub` owns a strictly lower contiguous prefix `[8*sub .. 8*sub + 8*offset - 1]`
// than donor lane `sub + offset` (`[8*(sub + offset) .. 8*(sub + 2*offset) - 1]`),
// AND `shfl_down(..., offset, 8)` only reads from active lane `sub + offset` when `(sub & offset) == 0`!
__device__ __forceinline__ void merge_top2_ordered(float a1,
                                                   int ai1,
                                                   float a2,
                                                   int ai2,
                                                   float b1,
                                                   int bi1,
                                                   float b2,
                                                   int bi2,
                                                   float& v1,
                                                   int& i1,
                                                   float& v2,
                                                   int& i2) {
    if (a1 >= b1) {
        v1 = a1;
        i1 = ai1;
        if (a2 >= b1) {
            v2 = a2;
            i2 = ai2;
        } else {
            v2 = b1;
            i2 = bi1;
        }
    } else {
        v1 = b1;
        i1 = bi1;
        if (a1 >= b2) {
            v2 = a1;
            i2 = ai1;
        } else {
            v2 = b2;
            i2 = bi2;
        }
    }
}

__device__ __forceinline__ void merge_top2(float& v1,
                                           int& i1,
                                           float& v2,
                                           int& i2,
                                           float ov1,
                                           int oi1,
                                           float ov2,
                                           int oi2) {
    if (is_better(v1, i1, ov1, oi1)) {
        if (!is_better(v2, i2, ov1, oi1)) {
            v2 = ov1;
            i2 = oi1;
        }
    } else {
        if (is_better(v1, i1, ov2, oi2)) {
            v2 = v1;
            i2 = i1;
        } else {
            v2 = ov2;
            i2 = oi2;
        }
        v1 = ov1;
        i1 = oi1;
    }
}

// ============================================================================
// Fast Path 1A (`MOE_SUBWARP == 8`, default): Quarter-warp (8 lanes/row, 4 rows/warp)
// Contiguous 32B-per-lane (`row4[2*sub], row4[2*sub+1]`) Ordered Tournament for `E == 64, k == 2`!
// - `kFastThreads = 128` -> `16` rows/block -> `64` blocks on `M = 1,024`.
// - Because lane `sub` (`0..7`) owns contiguous experts `[8*sub .. 8*sub + 7]`,
//   `sub_a < sub_b` implies ALL expert indices of `sub_a` are strictly `<` `sub_b`,
//   so BOTH local 8-choose-2 AND all 3 `__shfl_down_sync` (`offset = 4, 2, 1`)
//   steps use pure float-only `merge_top2_ordered` (ZERO integer tie-break ops!).
// ============================================================================
__global__ __launch_bounds__(kFastThreads) void moe_e64_k2_sub8_kernel(
    const float* __restrict__ logits,
    float* __restrict__ topk_weights,
    int* __restrict__ topk_indices,
    int M) {
    const int global_tid = static_cast<int>(blockIdx.x) * kFastThreads + static_cast<int>(threadIdx.x);
    const int row = global_tid >> 3;
    const int sub = global_tid & 7;
    const bool valid = (row < M);

    float v1 = -INFINITY, v2 = -INFINITY;
    int i1 = 0, i2 = 1;
    if (valid) {
        const float4* __restrict__ row4 =
            reinterpret_cast<const float4*>(logits) + (static_cast<size_t>(row) << 4);
        const float4 q0 = __ldg(&row4[sub * 2]);
        const float4 q1 = __ldg(&row4[sub * 2 + 1]);

        float a1, a2, b1, b2;
        int ai1, ai2, bi1, bi2;
        quad_top2_ordered(q0, sub * 8, a1, ai1, a2, ai2);
        quad_top2_ordered(q1, sub * 8 + 4, b1, bi1, b2, bi2);
        merge_top2_ordered(a1, ai1, a2, ai2, b1, bi1, b2, bi2, v1, i1, v2, i2);
    }

    // Bottom-up `offset = 1, 2, 4` with width=8 keeps every active receiver `(sub & offset) == 0`
    // strictly disjoint (`max(receiver) < min(donor)`) AND avoids self-shuffling clamped lane 7!
#pragma unroll
    for (int offset = 1; offset <= 4; offset <<= 1) {
        const float ov1 = __shfl_down_sync(kFullMask, v1, offset, 8);
        const int oi1 = __shfl_down_sync(kFullMask, i1, offset, 8);
        const float ov2 = __shfl_down_sync(kFullMask, v2, offset, 8);
        const int oi2 = __shfl_down_sync(kFullMask, i2, offset, 8);
        float nv1, nv2;
        int ni1, ni2;
        merge_top2_ordered(v1, i1, v2, i2, ov1, oi1, ov2, oi2, nv1, ni1, nv2, ni2);
        v1 = nv1;
        i1 = ni1;
        v2 = nv2;
        i2 = ni2;
    }

    if (valid && sub == 0) {
        const float e1 = __expf(v2 - v1);
        const float w0 = __fdividef(1.0f, 1.0f + e1);
        const float w1 = e1 * w0;
        reinterpret_cast<float2*>(topk_weights)[row] = make_float2(w0, w1);
        reinterpret_cast<int2*>(topk_indices)[row] = make_int2(i1, i2);
    }
}

// ============================================================================
// Fast Path 1B (`MOE_SUBWARP == 16`): Half-warp (16 lanes/row) with ordered `quad_top2`,
// SFU `__expf` / `__fdividef`, and balanced `kFastThreads` grid.
// ============================================================================
__global__ __launch_bounds__(kFastThreads) void moe_e64_k2_sub16_kernel(
    const float* __restrict__ logits,
    float* __restrict__ topk_weights,
    int* __restrict__ topk_indices,
    int M) {
    const int global_tid = static_cast<int>(blockIdx.x) * kFastThreads + static_cast<int>(threadIdx.x);
    const int row = global_tid >> 4;
    const int sub = global_tid & 15;
    const bool valid = (row < M);

    float v1 = -INFINITY, v2 = -INFINITY;
    int i1 = 0, i2 = 1;
    if (valid) {
        const float4* __restrict__ logits4 = reinterpret_cast<const float4*>(logits);
        const float4 q = __ldg(&logits4[(static_cast<size_t>(row) << 4) + sub]);
        quad_top2_ordered(q, sub << 2, v1, i1, v2, i2);
    }

#pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        const float ov1 = __shfl_xor_sync(kFullMask, v1, offset);
        const int oi1 = __shfl_xor_sync(kFullMask, i1, offset);
        const float ov2 = __shfl_xor_sync(kFullMask, v2, offset);
        const int oi2 = __shfl_xor_sync(kFullMask, i2, offset);
        merge_top2(v1, i1, v2, i2, ov1, oi1, ov2, oi2);
    }

    if (valid && sub == 0) {
        const float e1 = __expf(v2 - v1);
        const float w0 = __fdividef(1.0f, 1.0f + e1);
        const float w1 = e1 * w0;
        reinterpret_cast<float2*>(topk_weights)[row] = make_float2(w0, w1);
        reinterpret_cast<int2*>(topk_indices)[row] = make_int2(i1, i2);
    }
}

// ============================================================================
// Fast Path 2: Warp-per-row register kernel for `E <= 256` and `k <= 32`!
// ============================================================================
__global__ __launch_bounds__(128) void moe_warp_row_kernel(
    const float* __restrict__ logits,
    float* __restrict__ topk_weights,
    int* __restrict__ topk_indices,
    int M,
    int E,
    int k) {
    const int warp_id = (static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x)) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (warp_id >= M) {
        return;
    }

    const float* __restrict__ row_logits = logits + static_cast<size_t>(warp_id) * static_cast<size_t>(E);
    float* __restrict__ row_weights = topk_weights + static_cast<size_t>(warp_id) * static_cast<size_t>(k);
    int* __restrict__ row_indices = topk_indices + static_cast<size_t>(warp_id) * static_cast<size_t>(k);

    float vals[8];
    bool active[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int idx = (r << 5) + lane;
        if (idx < E) {
            vals[r] = __ldg(&row_logits[idx]);
            active[r] = true;
        } else {
            vals[r] = -INFINITY;
            active[r] = false;
        }
    }

    float my_sel_val = -INFINITY;
    int my_sel_idx = 0;

    for (int sel = 0; sel < k; ++sel) {
        float best_val = -INFINITY;
        int best_idx = E;

#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int idx = (r << 5) + lane;
            if (active[r] && (best_idx == E || is_better(vals[r], idx, best_val, best_idx))) {
                best_val = vals[r];
                best_idx = idx;
            }
        }

#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float ov = __shfl_xor_sync(kFullMask, best_val, offset);
            const int oi = __shfl_xor_sync(kFullMask, best_idx, offset);
            if (oi < E && (best_idx == E || is_better(ov, oi, best_val, best_idx))) {
                best_val = ov;
                best_idx = oi;
            }
        }

        if (sel == lane) {
            my_sel_val = best_val;
            my_sel_idx = best_idx;
        }

        if ((best_idx & 31) == lane) {
            const int target_r = best_idx >> 5;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r == target_r) {
                    active[r] = false;
                }
            }
        }
    }

    const float max_val = __shfl_sync(kFullMask, my_sel_val, 0);
    const float my_exp = (lane < k) ? __expf(my_sel_val - max_val) : 0.0f;
    float sum_exp = my_exp;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_exp += __shfl_xor_sync(kFullMask, sum_exp, offset);
    }

    if (lane < k) {
        row_weights[lane] = __fdividef(my_exp, sum_exp);
        row_indices[lane] = my_sel_idx;
    }
}

// ============================================================================
// General Fallback: 1 block (256 threads) per row for arbitrary E and 1 <= k <= E!
// ============================================================================
__global__ __launch_bounds__(256) void moe_block_row_smem_kernel(
    const float* __restrict__ logits,
    float* __restrict__ topk_weights,
    int* __restrict__ topk_indices,
    int E,
    int k) {
    __shared__ float s_vals[4096];
    __shared__ float s_warp_val[8];
    __shared__ int s_warp_idx[8];
    __shared__ float s_max_val;
    __shared__ float s_sum_exp;

    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const float* __restrict__ row_logits = logits + static_cast<size_t>(row) * static_cast<size_t>(E);
    float* __restrict__ row_weights = topk_weights + static_cast<size_t>(row) * static_cast<size_t>(k);
    int* __restrict__ row_indices = topk_indices + static_cast<size_t>(row) * static_cast<size_t>(k);

    __shared__ uint32_t s_active_bits[128];
    for (int w = tid; w < 128; w += 256) {
        s_active_bits[w] = 0xffffffffu;
    }
    for (int e = tid; e < E; e += 256) {
        s_vals[e] = __ldg(&row_logits[e]);
    }
    __syncthreads();

    for (int sel = 0; sel < k; ++sel) {
        float best_val = -INFINITY;
        int best_idx = E;
        for (int e = tid; e < E; e += 256) {
            const bool is_avail = ((s_active_bits[e >> 5] >> (e & 31)) & 1u) != 0u;
            if (is_avail && (best_idx == E || is_better(s_vals[e], e, best_val, best_idx))) {
                best_val = s_vals[e];
                best_idx = e;
            }
        }

#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float ov = __shfl_down_sync(kFullMask, best_val, offset);
            const int oi = __shfl_down_sync(kFullMask, best_idx, offset);
            if (oi < E && (best_idx == E || is_better(ov, oi, best_val, best_idx))) {
                best_val = ov;
                best_idx = oi;
            }
        }
        if (lane == 0) {
            s_warp_val[warp] = best_val;
            s_warp_idx[warp] = best_idx;
        }
        __syncthreads();

        if (warp == 0) {
            float bv = (lane < 8) ? s_warp_val[lane] : -INFINITY;
            int bi = (lane < 8) ? s_warp_idx[lane] : E;
#pragma unroll
            for (int offset = 4; offset > 0; offset >>= 1) {
                const float ov = __shfl_down_sync(kFullMask, bv, offset);
                const int oi = __shfl_down_sync(kFullMask, bi, offset);
                if (oi < E && (bi == E || is_better(ov, oi, bv, bi))) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                row_weights[sel] = bv;
                row_indices[sel] = bi;
                if (sel == 0) {
                    s_max_val = bv;
                }
                s_active_bits[bi >> 5] &= ~(1u << (bi & 31));
            }
        }
        __syncthreads();
    }

    const float max_val = s_max_val;
    float local_sum = 0.0f;
    for (int j = tid; j < k; j += 256) {
        const float ex = expf(row_weights[j] - max_val);
        row_weights[j] = ex;
        local_sum += ex;
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sum += __shfl_down_sync(kFullMask, local_sum, offset);
    }
    if (lane == 0) {
        s_warp_val[warp] = local_sum;
    }
    __syncthreads();

    if (warp == 0) {
        float sum = (lane < 8) ? s_warp_val[lane] : 0.0f;
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            sum += __shfl_down_sync(kFullMask, sum, offset);
        }
        if (lane == 0) {
            s_sum_exp = sum;
        }
    }
    __syncthreads();

    const float inv_sum = 1.0f / s_sum_exp;
    for (int j = tid; j < k; j += 256) {
        row_weights[j] *= inv_sum;
    }
}

__global__ __launch_bounds__(256) void moe_block_row_gmem_kernel(
    const float* __restrict__ logits,
    float* __restrict__ topk_weights,
    int* __restrict__ topk_indices,
    int E,
    int k) {
    __shared__ float s_warp_val[8];
    __shared__ int s_warp_idx[8];
    __shared__ float s_max_val;
    __shared__ float s_sum_exp;

    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const float* __restrict__ row_logits = logits + static_cast<size_t>(row) * static_cast<size_t>(E);
    float* __restrict__ row_weights = topk_weights + static_cast<size_t>(row) * static_cast<size_t>(k);
    int* __restrict__ row_indices = topk_indices + static_cast<size_t>(row) * static_cast<size_t>(k);

    for (int sel = 0; sel < k; ++sel) {
        float best_val = -INFINITY;
        int best_idx = E;
        for (int e = tid; e < E; e += 256) {
            bool picked = false;
            for (int p = 0; p < sel; ++p) {
                if (row_indices[p] == e) {
                    picked = true;
                    break;
                }
            }
            if (!picked) {
                const float val = __ldg(&row_logits[e]);
                if (best_idx == E || is_better(val, e, best_val, best_idx)) {
                    best_val = val;
                    best_idx = e;
                }
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float ov = __shfl_down_sync(kFullMask, best_val, offset);
            const int oi = __shfl_down_sync(kFullMask, best_idx, offset);
            if (oi < E && (best_idx == E || is_better(ov, oi, best_val, best_idx))) {
                best_val = ov;
                best_idx = oi;
            }
        }
        if (lane == 0) {
            s_warp_val[warp] = best_val;
            s_warp_idx[warp] = best_idx;
        }
        __syncthreads();

        if (warp == 0) {
            float bv = (lane < 8) ? s_warp_val[lane] : -INFINITY;
            int bi = (lane < 8) ? s_warp_idx[lane] : E;
#pragma unroll
            for (int offset = 4; offset > 0; offset >>= 1) {
                const float ov = __shfl_down_sync(kFullMask, bv, offset);
                const int oi = __shfl_down_sync(kFullMask, bi, offset);
                if (oi < E && (bi == E || is_better(ov, oi, bv, bi))) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                row_weights[sel] = bv;
                row_indices[sel] = bi;
                if (sel == 0) {
                    s_max_val = bv;
                }
            }
        }
        __syncthreads();
    }

    const float max_val = s_max_val;
    float local_sum = 0.0f;
    for (int j = tid; j < k; j += 256) {
        const float ex = expf(row_weights[j] - max_val);
        row_weights[j] = ex;
        local_sum += ex;
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sum += __shfl_down_sync(kFullMask, local_sum, offset);
    }
    if (lane == 0) {
        s_warp_val[warp] = local_sum;
    }
    __syncthreads();

    if (warp == 0) {
        float sum = (lane < 8) ? s_warp_val[lane] : 0.0f;
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            sum += __shfl_down_sync(kFullMask, sum, offset);
        }
        if (lane == 0) {
            s_sum_exp = sum;
        }
    }
    __syncthreads();

    const float inv_sum = 1.0f / s_sum_exp;
    for (int j = tid; j < k; j += 256) {
        row_weights[j] *= inv_sum;
    }
}

}  // namespace

// logits, topk_weights, topk_indices are device pointers
extern "C" void solve(const float* logits,
                      float* topk_weights,
                      int* topk_indices,
                      int M,
                      int E,
                      int k) {
    if (M <= 0 || E <= 0 || k <= 0) {
        return;
    }
    if (k > E) {
        k = E;
    }

    const bool aligned_e64_k2 =
        ((reinterpret_cast<uintptr_t>(logits) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(topk_weights) & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(topk_indices) & 7u) == 0u);

    if (E == 64 && k == 2 && aligned_e64_k2) {
        constexpr int kRowsPerBlock = kFastThreads / MOE_SUBWARP;
        const unsigned int blocks = static_cast<unsigned int>((M + kRowsPerBlock - 1) / kRowsPerBlock);
        if (MOE_SUBWARP == 8) {
            moe_e64_k2_sub8_kernel<<<blocks, kFastThreads>>>(
                logits, topk_weights, topk_indices, M);
        } else {
            moe_e64_k2_sub16_kernel<<<blocks, kFastThreads>>>(
                logits, topk_weights, topk_indices, M);
        }
        return;
    }

    if (E <= 256 && k <= 32) {
        constexpr int kWarpsPerBlock = 4;  // 128 threads/block = 4 rows/block
        const unsigned int blocks = static_cast<unsigned int>((M + kWarpsPerBlock - 1) / kWarpsPerBlock);
        moe_warp_row_kernel<<<blocks, 128>>>(
            logits, topk_weights, topk_indices, M, E, k);
        return;
    }

    if (E <= 4096) {
        moe_block_row_smem_kernel<<<static_cast<unsigned int>(M), 256>>>(
            logits, topk_weights, topk_indices, E, k);
    } else {
        moe_block_row_gmem_kernel<<<static_cast<unsigned int>(M), 256>>>(
            logits, topk_weights, topk_indices, E, k);
    }
}
