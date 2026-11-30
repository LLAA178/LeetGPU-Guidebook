#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {

constexpr int kWarpSize = 32;
constexpr int kThreads = 256;
constexpr int kWarpsPerBlock = kThreads / kWarpSize;
constexpr int kMaxSplitRows = 1024;
constexpr int kMaxSplits = 16;
constexpr unsigned kFullMask = 0xffffffffu;

// Static BSS scratchpad for narrow-batch Split-V partial (value, index) pairs
// and per-row last-split retirement counter (zero cudaMalloc / cudaMemset!).
__device__ float g_split_val[kMaxSplitRows * kMaxSplits];
__device__ int g_split_idx[kMaxSplitRows * kMaxSplits];
__device__ unsigned int g_row_retired[kMaxSplitRows];

__device__ __forceinline__ bool is_better_pair(float val_b, int idx_b, float val_a, int idx_a) {
    if (idx_b < 0) {
        return false;
    }
    if (idx_a < 0) {
        return true;
    }
    return (val_b > val_a) || (val_b == val_a && idx_b < idx_a);
}

__device__ __forceinline__ void warp_reduce_argmax(float* val, int* idx) {
    #pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        const float other_val = __shfl_down_sync(kFullMask, *val, offset);
        const int other_idx = __shfl_down_sync(kFullMask, *idx, offset);
        if (is_better_pair(other_val, other_idx, *val, *idx)) {
            *val = other_val;
            *idx = other_idx;
        }
    }
}

// Strict-'>' update for a single float4 visited in strictly increasing column order:
// once best_idx >= 0 has been initialized from the thread's very first element,
// any later equal value has a strictly larger column index and never wins a tie!
__device__ __forceinline__ void scan_vec4_strict(float4 v,
                                                 int base_col,
                                                 float* best_val,
                                                 int* best_idx) {
    if (v.x > *best_val) {
        *best_val = v.x;
        *best_idx = base_col;
    }
    if (v.y > *best_val) {
        *best_val = v.y;
        *best_idx = base_col + 1;
    }
    if (v.z > *best_val) {
        *best_val = v.z;
        *best_idx = base_col + 2;
    }
    if (v.w > *best_val) {
        *best_val = v.w;
        *best_idx = base_col + 3;
    }
}

__device__ __forceinline__ void init_vec4_first(float4 v,
                                                int base_col,
                                                float* best_val,
                                                int* best_idx) {
    *best_val = v.x;
    *best_idx = base_col;
    if (v.y > *best_val) {
        *best_val = v.y;
        *best_idx = base_col + 1;
    }
    if (v.z > *best_val) {
        *best_val = v.z;
        *best_idx = base_col + 2;
    }
    if (v.w > *best_val) {
        *best_val = v.w;
        *best_idx = base_col + 3;
    }
}

// ============================================================================
// Fast Path 1A: Zero-Synchronization-Overhead 1-Block-per-Row 8x float4 Kernel
// Used when B >= 160 and V > 1024 (including official perf shape B=256, V=128,000):
// 8x unrolled LDG.E.128 saturates DRAM MLP with zero global scratch writes,
// zero __threadfence(), zero atomicAdd, and single-barrier warp reduction!
// ============================================================================
__global__ __launch_bounds__(kThreads) void row_argmax_1block_vec4_8x_kernel(
    const float4* __restrict__ logits4,
    int* __restrict__ output,
    int vec_cols) {
    __shared__ float s_warp_vals[kWarpsPerBlock];
    __shared__ int s_warp_idxs[kWarpsPerBlock];

    const int tid = threadIdx.x;
    const int lane = tid & (kWarpSize - 1);
    const int warp = tid >> 5;
    const int row = blockIdx.x;

    const float4* __restrict__ row_v4 =
        logits4 + static_cast<size_t>(row) * static_cast<size_t>(vec_cols);

    float best_val = -INFINITY;
    int best_idx = -1;

    int v_idx = tid;
    if (v_idx < vec_cols) {
        init_vec4_first(__ldg(&row_v4[v_idx]), v_idx << 2, &best_val, &best_idx);
        v_idx += kThreads;

        for (; v_idx + 7 * kThreads < vec_cols; v_idx += 8 * kThreads) {
            const float4 v0 = __ldg(&row_v4[v_idx]);
            const float4 v1 = __ldg(&row_v4[v_idx + kThreads]);
            const float4 v2 = __ldg(&row_v4[v_idx + 2 * kThreads]);
            const float4 v3 = __ldg(&row_v4[v_idx + 3 * kThreads]);
            const float4 v4 = __ldg(&row_v4[v_idx + 4 * kThreads]);
            const float4 v5 = __ldg(&row_v4[v_idx + 5 * kThreads]);
            const float4 v6 = __ldg(&row_v4[v_idx + 6 * kThreads]);
            const float4 v7 = __ldg(&row_v4[v_idx + 7 * kThreads]);
            scan_vec4_strict(v0, v_idx << 2, &best_val, &best_idx);
            scan_vec4_strict(v1, (v_idx + kThreads) << 2, &best_val, &best_idx);
            scan_vec4_strict(v2, (v_idx + 2 * kThreads) << 2, &best_val, &best_idx);
            scan_vec4_strict(v3, (v_idx + 3 * kThreads) << 2, &best_val, &best_idx);
            scan_vec4_strict(v4, (v_idx + 4 * kThreads) << 2, &best_val, &best_idx);
            scan_vec4_strict(v5, (v_idx + 5 * kThreads) << 2, &best_val, &best_idx);
            scan_vec4_strict(v6, (v_idx + 6 * kThreads) << 2, &best_val, &best_idx);
            scan_vec4_strict(v7, (v_idx + 7 * kThreads) << 2, &best_val, &best_idx);
        }
        for (; v_idx < vec_cols; v_idx += kThreads) {
            scan_vec4_strict(__ldg(&row_v4[v_idx]), v_idx << 2, &best_val, &best_idx);
        }
    }

    warp_reduce_argmax(&best_val, &best_idx);
    if (lane == 0) {
        s_warp_vals[warp] = best_val;
        s_warp_idxs[warp] = best_idx;
    }
    __syncthreads();

    if (warp == 0) {
        float b_val = (lane < kWarpsPerBlock) ? s_warp_vals[lane] : -INFINITY;
        int b_idx = (lane < kWarpsPerBlock) ? s_warp_idxs[lane] : -1;
        warp_reduce_argmax(&b_val, &b_idx);
        if (lane == 0) {
            output[row] = b_idx;
        }
    }
}

// ============================================================================
// Fast Path 1B: Split-V float4 / Scalar Kernel for Narrow Batches (B < 160)
// ============================================================================
__global__ __launch_bounds__(kThreads) void row_argmax_split_vec4_kernel(
    const float4* __restrict__ logits4,
    int* __restrict__ output,
    int vec_cols,
    int num_splits) {
    __shared__ float s_warp_vals[kWarpsPerBlock];
    __shared__ int s_warp_idxs[kWarpsPerBlock];

    const int tid = threadIdx.x;
    const int lane = tid & (kWarpSize - 1);
    const int warp = tid >> 5;
    const int split_id = blockIdx.x;
    const int row = blockIdx.y;

    const int chunk_vecs = (vec_cols + num_splits - 1) / num_splits;
    const int start_vec = split_id * chunk_vecs;
    int end_vec = start_vec + chunk_vecs;
    if (end_vec > vec_cols) {
        end_vec = vec_cols;
    }

    float best_val = -INFINITY;
    int best_idx = -1;

    if (start_vec < end_vec) {
        const float4* __restrict__ row_v4 =
            logits4 + static_cast<size_t>(row) * static_cast<size_t>(vec_cols);
        int v_idx = start_vec + tid;
        if (v_idx < end_vec) {
            init_vec4_first(__ldg(&row_v4[v_idx]), v_idx << 2, &best_val, &best_idx);
            v_idx += kThreads;

            for (; v_idx + 3 * kThreads < end_vec; v_idx += 4 * kThreads) {
                const float4 v0 = __ldg(&row_v4[v_idx]);
                const float4 v1 = __ldg(&row_v4[v_idx + kThreads]);
                const float4 v2 = __ldg(&row_v4[v_idx + 2 * kThreads]);
                const float4 v3 = __ldg(&row_v4[v_idx + 3 * kThreads]);
                scan_vec4_strict(v0, v_idx << 2, &best_val, &best_idx);
                scan_vec4_strict(v1, (v_idx + kThreads) << 2, &best_val, &best_idx);
                scan_vec4_strict(v2, (v_idx + 2 * kThreads) << 2, &best_val, &best_idx);
                scan_vec4_strict(v3, (v_idx + 3 * kThreads) << 2, &best_val, &best_idx);
            }
            for (; v_idx < end_vec; v_idx += kThreads) {
                scan_vec4_strict(__ldg(&row_v4[v_idx]), v_idx << 2, &best_val, &best_idx);
            }
        }
    }

    warp_reduce_argmax(&best_val, &best_idx);
    if (lane == 0) {
        s_warp_vals[warp] = best_val;
        s_warp_idxs[warp] = best_idx;
    }
    __syncthreads();

    if (warp == 0) {
        float b_val = (lane < kWarpsPerBlock) ? s_warp_vals[lane] : -INFINITY;
        int b_idx = (lane < kWarpsPerBlock) ? s_warp_idxs[lane] : -1;
        warp_reduce_argmax(&b_val, &b_idx);
        if (lane == 0) {
            if (num_splits == 1) {
                output[row] = b_idx;
            } else {
                const int slot = row * num_splits + split_id;
                g_split_val[slot] = b_val;
                g_split_idx[slot] = b_idx;
                __threadfence();
                const unsigned int prev = atomicAdd(&g_row_retired[row], 1u);
                s_warp_idxs[0] = (prev == static_cast<unsigned int>(num_splits - 1)) ? 1 : 0;
            }
        }
    }
    if (num_splits > 1) {
        __syncthreads();
        if (s_warp_idxs[0] != 0 && warp == 0) {
            const int base_slot = row * num_splits;
            float f_val = (lane < num_splits) ? g_split_val[base_slot + lane] : -INFINITY;
            int f_idx = (lane < num_splits) ? g_split_idx[base_slot + lane] : -1;
            warp_reduce_argmax(&f_val, &f_idx);
            if (lane == 0) {
                g_row_retired[row] = 0u;
                output[row] = f_idx;
            }
        }
    }
}

__global__ __launch_bounds__(kThreads) void row_argmax_split_scalar_kernel(
    const float* __restrict__ logits,
    int* __restrict__ output,
    int V,
    int num_splits) {
    __shared__ float s_warp_vals[kWarpsPerBlock];
    __shared__ int s_warp_idxs[kWarpsPerBlock];

    const int tid = threadIdx.x;
    const int lane = tid & (kWarpSize - 1);
    const int warp = tid >> 5;
    const int split_id = blockIdx.x;
    const int row = blockIdx.y;

    const int chunk_cols = (V + num_splits - 1) / num_splits;
    const int start_col = split_id * chunk_cols;
    int end_col = start_col + chunk_cols;
    if (end_col > V) {
        end_col = V;
    }

    float best_val = -INFINITY;
    int best_idx = -1;

    if (start_col < end_col) {
        const float* __restrict__ row_logits =
            logits + static_cast<size_t>(row) * static_cast<size_t>(V);
        int col = start_col + tid;
        if (col < end_col) {
            best_val = __ldg(&row_logits[col]);
            best_idx = col;
            col += kThreads;
            for (; col < end_col; col += kThreads) {
                const float v = __ldg(&row_logits[col]);
                if (v > best_val) {
                    best_val = v;
                    best_idx = col;
                }
            }
        }
    }

    warp_reduce_argmax(&best_val, &best_idx);
    if (lane == 0) {
        s_warp_vals[warp] = best_val;
        s_warp_idxs[warp] = best_idx;
    }
    __syncthreads();

    if (warp == 0) {
        float b_val = (lane < kWarpsPerBlock) ? s_warp_vals[lane] : -INFINITY;
        int b_idx = (lane < kWarpsPerBlock) ? s_warp_idxs[lane] : -1;
        warp_reduce_argmax(&b_val, &b_idx);
        if (lane == 0) {
            if (num_splits == 1) {
                output[row] = b_idx;
            } else {
                const int slot = row * num_splits + split_id;
                g_split_val[slot] = b_val;
                g_split_idx[slot] = b_idx;
                __threadfence();
                const unsigned int prev = atomicAdd(&g_row_retired[row], 1u);
                s_warp_idxs[0] = (prev == static_cast<unsigned int>(num_splits - 1)) ? 1 : 0;
            }
        }
    }
    if (num_splits > 1) {
        __syncthreads();
        if (s_warp_idxs[0] != 0 && warp == 0) {
            const int base_slot = row * num_splits;
            float f_val = (lane < num_splits) ? g_split_val[base_slot + lane] : -INFINITY;
            int f_idx = (lane < num_splits) ? g_split_idx[base_slot + lane] : -1;
            warp_reduce_argmax(&f_val, &f_idx);
            if (lane == 0) {
                g_row_retired[row] = 0u;
                output[row] = f_idx;
            }
        }
    }
}

// ============================================================================
// Fast Path 2: 1 Warp = 1 Row for narrow vocabularies (V <= 1024).
// ============================================================================
__global__ __launch_bounds__(kThreads) void row_argmax_warp_vec4_kernel(
    const float4* __restrict__ logits4,
    int* __restrict__ output,
    int B,
    int vec_cols) {
    const int lane = threadIdx.x & (kWarpSize - 1);
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * kWarpsPerBlock + warp;
    if (row >= B) {
        return;
    }

    const float4* __restrict__ row_v4 =
        logits4 + static_cast<size_t>(row) * static_cast<size_t>(vec_cols);

    float best_val = -INFINITY;
    int best_idx = -1;

    int v_idx = lane;
    if (v_idx < vec_cols) {
        init_vec4_first(__ldg(&row_v4[v_idx]), v_idx << 2, &best_val, &best_idx);
        v_idx += kWarpSize;
        for (; v_idx < vec_cols; v_idx += kWarpSize) {
            scan_vec4_strict(__ldg(&row_v4[v_idx]), v_idx << 2, &best_val, &best_idx);
        }
    }

    warp_reduce_argmax(&best_val, &best_idx);
    if (lane == 0) {
        output[row] = best_idx;
    }
}

__global__ __launch_bounds__(kThreads) void row_argmax_warp_scalar_kernel(
    const float* __restrict__ logits,
    int* __restrict__ output,
    int B,
    int V) {
    const int lane = threadIdx.x & (kWarpSize - 1);
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * kWarpsPerBlock + warp;
    if (row >= B) {
        return;
    }

    const float* __restrict__ row_logits =
        logits + static_cast<size_t>(row) * static_cast<size_t>(V);

    float best_val = -INFINITY;
    int best_idx = -1;

    int col = lane;
    if (col < V) {
        best_val = __ldg(&row_logits[col]);
        best_idx = col;
        col += kWarpSize;
        for (; col < V; col += kWarpSize) {
            const float v = __ldg(&row_logits[col]);
            if (v > best_val) {
                best_val = v;
                best_idx = col;
            }
        }
    }

    warp_reduce_argmax(&best_val, &best_idx);
    if (lane == 0) {
        output[row] = best_idx;
    }
}

}  // namespace

extern "C" void solve(const float* logits, int* output, int B, int V) {
    if (B <= 0 || V <= 0) {
        return;
    }

    const bool aligned_vec4 =
        ((V & 3) == 0) && ((reinterpret_cast<uintptr_t>(logits) & 15u) == 0u);

    // Tier 1: Small V (<= 1,024) -> 1 Warp per Row (8 rows/block, zero smem).
    if (V <= 1024) {
        const int blocks = (B + kWarpsPerBlock - 1) / kWarpsPerBlock;
        if (aligned_vec4) {
            row_argmax_warp_vec4_kernel<<<blocks, kThreads>>>(
                reinterpret_cast<const float4*>(logits), output, B, V >> 2);
        } else {
            row_argmax_warp_scalar_kernel<<<blocks, kThreads>>>(logits, output, B, V);
        }
        return;
    }

    // Tier 2: Enough rows to saturate SMs (B >= 160) & aligned -> Zero-atomic 8x float4 1-block/row!
    if (aligned_vec4 && B >= 160) {
        row_argmax_1block_vec4_8x_kernel<<<static_cast<unsigned int>(B), kThreads>>>(
            reinterpret_cast<const float4*>(logits), output, V >> 2);
        return;
    }

    // Tier 3: Narrow batch (B < 160) & wide V (>= 16,384) -> Split-V across all SMs.
    int num_splits = 1;
    if (B < 160 && V >= 16384) {
        num_splits = (160 + B - 1) / B;
        if (num_splits > kMaxSplits) {
            num_splits = kMaxSplits;
        }
    }

    const dim3 grid(static_cast<unsigned int>(num_splits), static_cast<unsigned int>(B));
    if (aligned_vec4) {
        row_argmax_split_vec4_kernel<<<grid, kThreads>>>(
            reinterpret_cast<const float4*>(logits), output, V >> 2, num_splits);
    } else {
        row_argmax_split_scalar_kernel<<<grid, kThreads>>>(logits, output, V, num_splits);
    }
}
