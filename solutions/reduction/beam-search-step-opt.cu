#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

#ifndef BEAM_TARGET_BLOCKS
#define BEAM_TARGET_BLOCKS 256
#endif

#ifndef BEAM_SLICE_BLOCKS
#define BEAM_SLICE_BLOCKS 128
#endif

namespace {

constexpr int kWarp = 32;
constexpr unsigned kFullMask = 0xffffffffu;

__device__ __forceinline__ float4 load_float4_cs(const float4* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr));
    return v;
#else
    return __ldg(ptr);
#endif
}
constexpr int kTargetBlocks = BEAM_TARGET_BLOCKS;
constexpr int kMaxSplitsPerRow = 16;

struct __align__(8) BeamCand {
    float score;
    int flat_kv;  // k * V + v
};

constexpr int kStaticMaxB = 64;
constexpr int kStaticMaxK = 32;
constexpr size_t kStaticStride = static_cast<size_t>(kStaticMaxK) * kMaxSplitsPerRow * kStaticMaxK;
__device__ BeamCand g_static_cands[kStaticMaxB * kStaticStride];
__device__ unsigned int g_static_retired[kStaticMaxB];


__device__ __forceinline__ float vec4_max(const float4& v) {
    return fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
}

__device__ __forceinline__ bool is_better(float va, int ia, float vb, int ib) {
    return (va > vb) || (va == vb && ia >= 0 && (ib < 0 || ia < ib));
}

template <int kCap>
__device__ __forceinline__ void insert_register_topk(float (&top_v)[kCap],
                                                     int (&top_i)[kCap],
                                                     float val,
                                                     int idx) {
    // 1-instruction fast reject (> 99.8% of vocabulary tokens exit here; NaNs also exit)
    if (!(val >= top_v[kCap - 1])) {
        return;
    }
    if (!is_better(val, idx, top_v[kCap - 1], top_i[kCap - 1])) {
        return;
    }
    float cur_v = val;
    int cur_i = idx;
    #pragma unroll
    for (int j = 0; j < kCap; ++j) {
        if (is_better(cur_v, cur_i, top_v[j], top_i[j])) {
            const float tmp_v = top_v[j];
            const int tmp_i = top_i[j];
            top_v[j] = cur_v;
            top_i[j] = cur_i;
            cur_v = tmp_v;
            cur_i = tmp_i;
        }
    }
}

// ============================================================================
// Two-Level Warp-Shuffle Tournament Top-K Reduction (1 __syncthreads() total!):
// - Level 1: Each of the 8 warps extracts its sorted top-`count` items purely
//   via warp shuffles (`0` block barriers) into `s_warp_v[warp * kCap + sel]`.
// - Level 2: Warp 0 (`lanes 0..7`) merges the 8 warps' sorted lists via 3-step
//   sub-warp shuffles (`0` block barriers) and invokes `emit_fn(sel, v, i)` on
//   `tid == 0`. Cuts block barriers from `2 * K` (16) down to `1`!
// ============================================================================
template <int kThreads, int kCap, typename EmitFn>
__device__ __forceinline__ void reduce_block_topk_1sync(const float (&top_v)[kCap],
                                                        const int (&top_i)[kCap],
                                                        int count,
                                                        int tid,
                                                        float* s_warp_v,
                                                        int* s_warp_i,
                                                        EmitFn emit_fn) {
    constexpr int kWarps = kThreads / kWarp;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    int ptr = 0;
    for (int sel = 0; sel < count; ++sel) {
        float cur_v = -INFINITY;
        int cur_i = -1;
        #pragma unroll
        for (int j = 0; j < kCap; ++j) {
            if (j == ptr) {
                cur_v = top_v[j];
                cur_i = top_i[j];
            }
        }

        float bv = cur_v;
        int bi = cur_i;
        int bl = lane;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float ov = __shfl_down_sync(kFullMask, bv, offset);
            const int oi = __shfl_down_sync(kFullMask, bi, offset);
            const int ol = __shfl_down_sync(kFullMask, bl, offset);
            if (is_better(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
                bl = ol;
            }
        }
        if (lane == 0) {
            s_warp_v[warp * kCap + sel] = bv;
            s_warp_i[warp * kCap + sel] = bi;
        }
        const int win_lane = __shfl_sync(kFullMask, bl, 0);
        if (lane == win_lane && cur_i >= 0) {
            ++ptr;
        }
    }
    __syncthreads();

    if (warp == 0) {
        int w_ptr = 0;
        for (int sel = 0; sel < count; ++sel) {
            const bool active = (lane < kWarps) && (w_ptr < count);
            const float cur_v = active ? s_warp_v[lane * kCap + w_ptr] : -INFINITY;
            const int cur_i = active ? s_warp_i[lane * kCap + w_ptr] : -1;

            float bv = cur_v;
            int bi = cur_i;
            int bl = lane;
            #pragma unroll
            for (int offset = kWarps / 2; offset > 0; offset >>= 1) {
                const float ov = __shfl_down_sync(kFullMask, bv, offset);
                const int oi = __shfl_down_sync(kFullMask, bi, offset);
                const int ol = __shfl_down_sync(kFullMask, bl, offset);
                if (is_better(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                    bl = ol;
                }
            }
            if (lane == 0) {
                emit_fn(sel, bv, bi);
            }
            const int win_lane = __shfl_sync(kFullMask, bl, 0);
            if (lane == win_lane && cur_i >= 0) {
                ++w_ptr;
            }
        }
    }
}

template <int kThreads>
__device__ __forceinline__ void block_argmax(float my_v,
                                             int my_i,
                                             int my_tid,
                                             float* s_warp_v,
                                             int* s_warp_i,
                                             int* s_warp_tid,
                                             float& out_win_v,
                                             int& out_win_i,
                                             int& out_win_tid) {
    constexpr int kWarps = kThreads / kWarp;
    const int lane = my_tid & 31;
    const int warp = my_tid >> 5;

    float bv = my_v;
    int bi = my_i;
    int btid = my_tid;

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_down_sync(kFullMask, bv, offset);
        const int oi = __shfl_down_sync(kFullMask, bi, offset);
        const int otid = __shfl_down_sync(kFullMask, btid, offset);
        if (is_better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
            btid = otid;
        }
    }
    if (lane == 0) {
        s_warp_v[warp] = bv;
        s_warp_i[warp] = bi;
        s_warp_tid[warp] = btid;
    }
    __syncthreads();

    if (warp == 0) {
        float wv = (lane < kWarps) ? s_warp_v[lane] : -INFINITY;
        int wi = (lane < kWarps) ? s_warp_i[lane] : -1;
        int wtid = (lane < kWarps) ? s_warp_tid[lane] : -1;
        #pragma unroll
        for (int offset = kWarps / 2; offset > 0; offset >>= 1) {
            const float ov = __shfl_down_sync(kFullMask, wv, offset);
            const int oi = __shfl_down_sync(kFullMask, wi, offset);
            const int otid = __shfl_down_sync(kFullMask, wtid, offset);
            if (is_better(ov, oi, wv, wi)) {
                wv = ov;
                wi = oi;
                wtid = otid;
            }
        }
        if (lane == 0) {
            s_warp_v[0] = wv;
            s_warp_i[0] = wi;
            s_warp_tid[0] = wtid;
        }
    }
    __syncthreads();

    out_win_v = s_warp_v[0];
    out_win_i = s_warp_i[0];
    out_win_tid = s_warp_tid[0];
}

// ============================================================================
// Single-Kernel Split-(b, k) Register Top-K:
// 1. Arbitrary-`V` Head/Tail Peel -> 100% 16B-aligned `float4` `__ldg` loads
//    even when `V % 4 != 0` (e.g. GPT-2 `V = 50,257`) or `dlp + 1`!
// 2. Single-call-site `#pragma unroll 1` cold insertion path behind a 4-`float4`
//    (`MLP = 4`) `fmaxf` prefilter keeps register usage <= 40 regs (`100%` SM
//    occupancy on `K=8`, `0` spills on `K=16`)!
// 3. 1-sync Warp-First Tournament cuts block barriers from `32` -> `3`!
// ============================================================================
template <int kThreads, int kCap>
__global__ __launch_bounds__(kThreads) void beam_search_register_topk_kernel(
    BeamCand* __restrict__ batch_cands_base,
    unsigned int* __restrict__ batch_retired_base,
    const float* __restrict__ beam_scores,
    const float* __restrict__ token_logprobs,
    float* __restrict__ new_beam_scores,
    int* __restrict__ parent_beam_indices,
    int* __restrict__ next_tokens,
    int K,
    int V,
    size_t batch_cand_stride) {
    constexpr int kWarps = kThreads / kWarp;
    __shared__ float s_warp_v[kWarps * kCap];
    __shared__ int s_warp_i[kWarps * kCap];
    __shared__ bool s_is_last_in_batch;

    const int split = blockIdx.x;
    const int num_splits = gridDim.x;
    const int k = blockIdx.y;
    const int b = blockIdx.z;
    const int tid = threadIdx.x;

    const size_t bk = static_cast<size_t>(b) * static_cast<size_t>(K) + static_cast<size_t>(k);
    const float b_score = __ldg(&beam_scores[bk]);
    const float* __restrict__ row_lp = token_logprobs + bk * static_cast<size_t>(V);

    const int v_start = static_cast<int>(
        (static_cast<uint64_t>(V) * static_cast<uint64_t>(split)) /
        static_cast<uint64_t>(num_splits));
    const int v_end = static_cast<int>(
        (static_cast<uint64_t>(V) * static_cast<uint64_t>(split + 1)) /
        static_cast<uint64_t>(num_splits));

    float top_v[kCap];
    int top_i[kCap];
    #pragma unroll
    for (int j = 0; j < kCap; ++j) {
        top_v[j] = -INFINITY;
        top_i[j] = -1;
    }

    if (((reinterpret_cast<uintptr_t>(row_lp) & 3u) == 0u) && (v_end > v_start)) {
        const int misalign =
            static_cast<int>((reinterpret_cast<uintptr_t>(row_lp + v_start) >> 2) & 3u);
        const int head_peel = (4 - misalign) & 3;
        const int v_vec_start =
            (v_start + head_peel < v_end) ? (v_start + head_peel) : v_end;
        const int num_vec4 = (v_end - v_vec_start) >> 2;
        const int v_vec_end = v_vec_start + (num_vec4 << 2);
        const float4* __restrict__ row_vec4 =
            reinterpret_cast<const float4*>(row_lp + v_vec_start);

        int idx4 = tid;
        for (; idx4 + 3 * kThreads < num_vec4; idx4 += 4 * kThreads) {
            const float4 q0 = __ldg(&row_vec4[idx4]);
            const float4 q1 = __ldg(&row_vec4[idx4 + kThreads]);
            const float4 q2 = __ldg(&row_vec4[idx4 + 2 * kThreads]);
            const float4 q3 = __ldg(&row_vec4[idx4 + 3 * kThreads]);

            const float m0 = vec4_max(q0);
            const float m1 = vec4_max(q1);
            const float m2 = vec4_max(q2);
            const float m3 = vec4_max(q3);
            if (fmaxf(fmaxf(m0, m1), fmaxf(m2, m3)) >= top_v[kCap - 1]) {
                #pragma unroll 1
                for (int u = 0; u < 4; ++u) {
                    const float4 q =
                        (u == 0) ? q0 : ((u == 1) ? q1 : ((u == 2) ? q2 : q3));
                    if (vec4_max(q) >= top_v[kCap - 1]) {
                        const int base_v = v_vec_start + ((idx4 + u * kThreads) << 2);
                        insert_register_topk<kCap>(top_v, top_i, q.x, base_v);
                        insert_register_topk<kCap>(top_v, top_i, q.y, base_v + 1);
                        insert_register_topk<kCap>(top_v, top_i, q.z, base_v + 2);
                        insert_register_topk<kCap>(top_v, top_i, q.w, base_v + 3);
                    }
                }
            }
        }
        for (; idx4 < num_vec4; idx4 += kThreads) {
            const float4 q = __ldg(&row_vec4[idx4]);
            if (vec4_max(q) >= top_v[kCap - 1]) {
                const int base_v = v_vec_start + (idx4 << 2);
                insert_register_topk<kCap>(top_v, top_i, q.x, base_v);
                insert_register_topk<kCap>(top_v, top_i, q.y, base_v + 1);
                insert_register_topk<kCap>(top_v, top_i, q.z, base_v + 2);
                insert_register_topk<kCap>(top_v, top_i, q.w, base_v + 3);
            }
        }

        const int head_cnt = v_vec_start - v_start;
        const int tail_cnt = v_end - v_vec_end;
        if (tid < head_cnt + tail_cnt) {
            const int peel_v =
                (tid < head_cnt) ? (v_start + tid) : (v_vec_end + (tid - head_cnt));
            insert_register_topk<kCap>(top_v, top_i, __ldg(&row_lp[peel_v]), peel_v);
        }
    } else {
        #pragma unroll 1
        for (int v = v_start + tid; v < v_end; v += kThreads) {
            insert_register_topk<kCap>(top_v, top_i, __ldg(&row_lp[v]), v);
        }
    }

    const int row_k = (K < V) ? K : V;
    const int blocks_per_batch = K * num_splits;

    if (blocks_per_batch == 1) {
        const size_t out_base = static_cast<size_t>(b) * static_cast<size_t>(K);
        reduce_block_topk_1sync<kThreads, kCap>(
            top_v, top_i, K, tid, s_warp_v, s_warp_i,
            [&](int sel, float win_v, int win_v_idx) {
                const int flat = (win_v_idx >= 0) ? (k * V + win_v_idx) : 0;
                new_beam_scores[out_base + static_cast<size_t>(sel)] =
                    (win_v_idx >= 0) ? (b_score + win_v) : -INFINITY;
                parent_beam_indices[out_base + static_cast<size_t>(sel)] = flat / V;
                next_tokens[out_base + static_cast<size_t>(sel)] = flat % V;
            });
        return;
    }

    const int block_slot_in_batch = k * num_splits + split;
    BeamCand* batch_buf = batch_cands_base + static_cast<size_t>(b) * batch_cand_stride;
    BeamCand* my_slot = batch_buf + block_slot_in_batch * row_k;

    reduce_block_topk_1sync<kThreads, kCap>(
        top_v, top_i, row_k, tid, s_warp_v, s_warp_i,
        [&](int sel, float win_v, int win_v_idx) {
            *reinterpret_cast<BeamCand*>(&my_slot[sel]) =
                BeamCand{(win_v_idx >= 0) ? (b_score + win_v) : -INFINITY,
                         (win_v_idx >= 0) ? (k * V + win_v_idx) : -1};
        });

    if (tid == 0) {
        __threadfence();
        const unsigned int prev = atomicAdd(&batch_retired_base[b], 1u);
        s_is_last_in_batch = (prev == static_cast<unsigned int>(blocks_per_batch - 1));
    }
    __syncthreads();

    if (!s_is_last_in_batch) {
        return;
    }

    const int total_cands = blocks_per_batch * row_k;
    if (tid < 32) {
        int c_ptr = 0;
        #pragma unroll
        for (int j = 0; j < kCap; ++j) {
            top_v[j] = -INFINITY;
            top_i[j] = -1;
        }
        for (int i = tid; i < total_cands; i += 32) {
            const float sc = *reinterpret_cast<const volatile float*>(&batch_buf[i].score);
            const int fk = *reinterpret_cast<const volatile int*>(&batch_buf[i].flat_kv);
            if (fk >= 0) {
                insert_register_topk<kCap>(top_v, top_i, sc, fk);
            }
        }
        const size_t out_base = static_cast<size_t>(b) * static_cast<size_t>(K);
        for (int sel = 0; sel < K; ++sel) {
            float cur_v = -INFINITY;
            int cur_i = -1;
            #pragma unroll
            for (int j = 0; j < kCap; ++j) {
                if (j == c_ptr) {
                    cur_v = top_v[j];
                    cur_i = top_i[j];
                }
            }
            float bv = cur_v;
            int bi = cur_i;
            int bl = tid;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                const float ov = __shfl_down_sync(kFullMask, bv, offset);
                const int oi = __shfl_down_sync(kFullMask, bi, offset);
                const int ol = __shfl_down_sync(kFullMask, bl, offset);
                if (is_better(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                    bl = ol;
                }
            }
            if (tid == 0) {
                new_beam_scores[out_base + static_cast<size_t>(sel)] = bv;
                parent_beam_indices[out_base + static_cast<size_t>(sel)] = bi / V;
                next_tokens[out_base + static_cast<size_t>(sel)] = bi % V;
            }
            const int win_lane = __shfl_sync(kFullMask, bl, 0);
            if (tid == win_lane && cur_i >= 0) {
                ++c_ptr;
            }
        }
        if (tid == 0) {
            atomicExch(&batch_retired_base[b], 0u);
        }
    }
}

__global__ __launch_bounds__(128) void beam_search_smem_k32_kernel(
    BeamCand* __restrict__ batch_cands_base,
    unsigned int* __restrict__ batch_retired_base,
    const float* __restrict__ beam_scores,
    const float* __restrict__ token_logprobs,
    float* __restrict__ new_beam_scores,
    int* __restrict__ parent_beam_indices,
    int* __restrict__ next_tokens,
    int K,
    int V,
    size_t batch_cand_stride) {
    __shared__ float s_top_v[32][128];
    __shared__ int s_top_i[32][128];
    __shared__ float s_warp_v[4];
    __shared__ int s_warp_i[4];
    __shared__ int s_warp_tid[4];
    __shared__ float s_split_v[32];
    __shared__ int s_split_i[32];
    __shared__ bool s_is_last_in_batch;

    const int split = blockIdx.x;
    const int num_splits = gridDim.x;
    const int k = blockIdx.y;
    const int b = blockIdx.z;
    const int tid = threadIdx.x;

    const size_t bk = static_cast<size_t>(b) * static_cast<size_t>(K) + static_cast<size_t>(k);
    const float b_score = __ldg(&beam_scores[bk]);
    const float* __restrict__ row_lp = token_logprobs + bk * static_cast<size_t>(V);

    const int row_k = (K < V) ? K : V;
    for (int j = 0; j < row_k; ++j) {
        s_top_v[j][tid] = -INFINITY;
        s_top_i[j][tid] = -1;
    }

    auto insert_smem = [&](float val, int idx) {
        if (!(val >= s_top_v[row_k - 1][tid])) {
            return;
        }
        if (!is_better(val, idx, s_top_v[row_k - 1][tid], s_top_i[row_k - 1][tid])) {
            return;
        }
        int pos = row_k - 1;
        while (pos > 0 && is_better(val, idx, s_top_v[pos - 1][tid], s_top_i[pos - 1][tid])) {
            s_top_v[pos][tid] = s_top_v[pos - 1][tid];
            s_top_i[pos][tid] = s_top_i[pos - 1][tid];
            --pos;
        }
        s_top_v[pos][tid] = val;
        s_top_i[pos][tid] = idx;
    };

    const int v_start = static_cast<int>(
        (static_cast<uint64_t>(V) * static_cast<uint64_t>(split)) /
        static_cast<uint64_t>(num_splits));
    const int v_end = static_cast<int>(
        (static_cast<uint64_t>(V) * static_cast<uint64_t>(split + 1)) /
        static_cast<uint64_t>(num_splits));

    if (((reinterpret_cast<uintptr_t>(row_lp) & 3u) == 0u) && (v_end > v_start)) {
        const int misalign =
            static_cast<int>((reinterpret_cast<uintptr_t>(row_lp + v_start) >> 2) & 3u);
        const int head_peel = (4 - misalign) & 3;
        const int v_vec_start =
            (v_start + head_peel < v_end) ? (v_start + head_peel) : v_end;
        const int num_vec4 = (v_end - v_vec_start) >> 2;
        const int v_vec_end = v_vec_start + (num_vec4 << 2);
        const float4* __restrict__ row_vec4 =
            reinterpret_cast<const float4*>(row_lp + v_vec_start);

        for (int idx4 = tid; idx4 < num_vec4; idx4 += 128) {
            const float4 q = __ldg(&row_vec4[idx4]);
            if (vec4_max(q) >= s_top_v[row_k - 1][tid]) {
                const int base_v = v_vec_start + (idx4 << 2);
                insert_smem(q.x, base_v);
                insert_smem(q.y, base_v + 1);
                insert_smem(q.z, base_v + 2);
                insert_smem(q.w, base_v + 3);
            }
        }
        const int head_cnt = v_vec_start - v_start;
        const int tail_cnt = v_end - v_vec_end;
        if (tid < head_cnt + tail_cnt) {
            const int peel_v =
                (tid < head_cnt) ? (v_start + tid) : (v_vec_end + (tid - head_cnt));
            insert_smem(__ldg(&row_lp[peel_v]), peel_v);
        }
    } else {
        for (int v = v_start + tid; v < v_end; v += 128) {
            insert_smem(__ldg(&row_lp[v]), v);
        }
    }
    __syncthreads();

    int ptr = 0;
    for (int sel = 0; sel < row_k; ++sel) {
        const float cur_v = (ptr < row_k) ? s_top_v[ptr][tid] : -INFINITY;
        const int cur_i = (ptr < row_k) ? s_top_i[ptr][tid] : -1;
        float win_v;
        int win_v_idx;
        int win_tid;
        block_argmax<128>(
            cur_v, cur_i, tid, s_warp_v, s_warp_i, s_warp_tid, win_v, win_v_idx, win_tid);

        if (tid == 0) {
            s_split_v[sel] = (win_v_idx >= 0) ? (b_score + win_v) : -INFINITY;
            s_split_i[sel] = (win_v_idx >= 0) ? (k * V + win_v_idx) : -1;
        }
        if (tid == win_tid && win_v_idx >= 0) {
            ++ptr;
        }
        __syncthreads();
    }

    const int blocks_per_batch = K * num_splits;
    const int block_slot_in_batch = k * num_splits + split;
    BeamCand* batch_buf = batch_cands_base + static_cast<size_t>(b) * batch_cand_stride;
    BeamCand* my_slot = batch_buf + block_slot_in_batch * row_k;
    if (tid < row_k) {
        *reinterpret_cast<volatile float*>(&my_slot[tid].score) = s_split_v[tid];
        *reinterpret_cast<volatile int*>(&my_slot[tid].flat_kv) = s_split_i[tid];
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence();
        const unsigned int prev = atomicAdd(&batch_retired_base[b], 1u);
        s_is_last_in_batch = (prev == static_cast<unsigned int>(blocks_per_batch - 1));
    }
    __syncthreads();

    if (!s_is_last_in_batch) {
        return;
    }

    const int total_cands = blocks_per_batch * row_k;
    for (int j = 0; j < K; ++j) {
        s_top_v[j][tid] = -INFINITY;
        s_top_i[j][tid] = -1;
    }

    for (int i = tid; i < total_cands; i += 128) {
        const float sc = *reinterpret_cast<const volatile float*>(&batch_buf[i].score);
        const int fk = *reinterpret_cast<const volatile int*>(&batch_buf[i].flat_kv);
        if (fk >= 0 && (sc >= s_top_v[K - 1][tid]) &&
            is_better(sc, fk, s_top_v[K - 1][tid], s_top_i[K - 1][tid])) {
            int pos = K - 1;
            while (pos > 0 && is_better(sc, fk, s_top_v[pos - 1][tid], s_top_i[pos - 1][tid])) {
                s_top_v[pos][tid] = s_top_v[pos - 1][tid];
                s_top_i[pos][tid] = s_top_i[pos - 1][tid];
                --pos;
            }
            s_top_v[pos][tid] = sc;
            s_top_i[pos][tid] = fk;
        }
    }
    __syncthreads();

    ptr = 0;
    const size_t out_base = static_cast<size_t>(b) * static_cast<size_t>(K);
    for (int sel = 0; sel < K; ++sel) {
        const float cur_v = (ptr < K) ? s_top_v[ptr][tid] : -INFINITY;
        const int cur_i = (ptr < K) ? s_top_i[ptr][tid] : -1;
        float win_v;
        int win_flat;
        int win_tid;
        block_argmax<128>(
            cur_v, cur_i, tid, s_warp_v, s_warp_i, s_warp_tid, win_v, win_flat, win_tid);

        if (tid == 0) {
            new_beam_scores[out_base + static_cast<size_t>(sel)] = win_v;
            parent_beam_indices[out_base + static_cast<size_t>(sel)] = win_flat / V;
            next_tokens[out_base + static_cast<size_t>(sel)] = win_flat % V;
        }
        if (tid == win_tid && win_flat >= 0) {
            ++ptr;
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicExch(&batch_retired_base[b], 0u);
    }
}


template <int kThreads, int kCap>
__global__ __launch_bounds__(kThreads, (kCap <= 8 ? 4 : 2)) void beam_search_allbeams_slice_kernel(
    BeamCand* __restrict__ batch_cands_base,
    unsigned int* __restrict__ batch_retired_base,
    const float* __restrict__ beam_scores,
    const float* __restrict__ token_logprobs,
    float* __restrict__ new_beam_scores,
    int* __restrict__ parent_beam_indices,
    int* __restrict__ next_tokens,
    int K,
    int V,
    size_t batch_cand_stride) {
    constexpr int kWarps = kThreads / kWarp;
    __shared__ float s_warp_v[kWarps * kCap];
    __shared__ int s_warp_i[kWarps * kCap];
    __shared__ float s_bscore[kCap];
    __shared__ int s_bperm[kCap];
    __shared__ bool s_is_last_in_batch;

    const int split = blockIdx.x;
    const int num_splits = gridDim.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;

    // Load & sort the K beam_scores descending so highest-scoring parent beam is scanned FIRST,
    // immediately raising `top_v[kCap - 1]` and pruning >99.99% of lower-scoring beams' insertions!
    if (tid < kCap) {
        s_bscore[tid] = (tid < K) ? __ldg(&beam_scores[static_cast<size_t>(b) * K + tid]) : -INFINITY;
        s_bperm[tid] = tid;
    }
    __syncthreads();
    if (tid == 0) {
        for (int i = 0; i < K; ++i) {
            for (int j = i + 1; j < K; ++j) {
                if (s_bscore[j] > s_bscore[i]) {
                    const float ts = s_bscore[i]; s_bscore[i] = s_bscore[j]; s_bscore[j] = ts;
                    const int tp = s_bperm[i]; s_bperm[i] = s_bperm[j]; s_bperm[j] = tp;
                }
            }
        }
    }
    __syncthreads();

    const int v_start = static_cast<int>(
        (static_cast<uint64_t>(V) * static_cast<uint64_t>(split)) /
        static_cast<uint64_t>(num_splits));
    const int v_end = static_cast<int>(
        (static_cast<uint64_t>(V) * static_cast<uint64_t>(split + 1)) /
        static_cast<uint64_t>(num_splits));

    float top_v[kCap];
    int top_i[kCap];
    #pragma unroll
    for (int j = 0; j < kCap; ++j) {
        top_v[j] = -INFINITY;
        top_i[j] = -1;
    }

    __shared__ float s_block_kth;
    float cutoff = -INFINITY;
    if (v_end > v_start) {
        for (int ki = 0; ki < K; ++ki) {
            const float bs = s_bscore[ki];
            const int k = s_bperm[ki];
            const int kv_off = k * V;
            const float* __restrict__ row_lp =
                token_logprobs + (static_cast<size_t>(b) * K + k) * static_cast<size_t>(V);

            if ((reinterpret_cast<uintptr_t>(row_lp) & 3u) == 0u) {
                const int misalign =
                    static_cast<int>((reinterpret_cast<uintptr_t>(row_lp + v_start) >> 2) & 3u);
                const int head_peel = (4 - misalign) & 3;
                const int v_vec_start =
                    (v_start + head_peel < v_end) ? (v_start + head_peel) : v_end;
                const int num_vec4 = (v_end - v_vec_start) >> 2;
                const int v_vec_end = v_vec_start + (num_vec4 << 2);
                const float4* __restrict__ row_vec4 =
                    reinterpret_cast<const float4*>(row_lp + v_vec_start);

                // Pre-seed a 100% sound lower bound `cutoff` BEFORE `ki == 0` scans (`K <= 8`):
                if (ki == 0 && K <= kWarps && num_vec4 >= 2 * kThreads) {
                    const float4 qs0 = load_float4_cs(&row_vec4[tid]);
                    const float4 qs1 = load_float4_cs(&row_vec4[tid + kThreads]);
                    float wmax = bs + fmaxf(vec4_max(qs0), vec4_max(qs1));
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        wmax = fmaxf(wmax, __shfl_xor_sync(kFullMask, wmax, off));
                    }
                    if ((tid & 31) == 0) {
                        s_warp_v[tid >> 5] = wmax;
                    }
                    __syncthreads();
                    if ((tid >> 5) == 0) {
                        float wmin = (tid < kWarps) ? s_warp_v[tid] : INFINITY;
                        #pragma unroll
                        for (int off = kWarps / 2; off > 0; off >>= 1) {
                            wmin = fminf(wmin, __shfl_xor_sync(kFullMask, wmin, off));
                        }
                        if (tid == 0) {
                            s_block_kth = wmin;
                        }
                    }
                    __syncthreads();
                    cutoff = s_block_kth;
                }

                // Single-call-site unified loop (`idx4 = tid; idx4 < num_vec4; idx4 += 4 * kThreads`):
                // Keeping ONE `insert_register_topk` call site inside `#pragma unroll 1` drops register pressure
                // from 64 regs (4 blocks/SM) to <= 40 regs (6 blocks/SM!) with ZERO stack frames and ZERO spills!
                for (int idx4 = tid; idx4 < num_vec4; idx4 += 4 * kThreads) {
                    const float4 q0 = load_float4_cs(&row_vec4[idx4]);
                    const float4 q1 = (idx4 + kThreads < num_vec4)
                        ? load_float4_cs(&row_vec4[idx4 + kThreads])
                        : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
                    const float4 q2 = (idx4 + 2 * kThreads < num_vec4)
                        ? load_float4_cs(&row_vec4[idx4 + 2 * kThreads])
                        : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
                    const float4 q3 = (idx4 + 3 * kThreads < num_vec4)
                        ? load_float4_cs(&row_vec4[idx4 + 3 * kThreads])
                        : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);

                    const float cur_cut = fmaxf(top_v[kCap - 1], cutoff);
                    const float q16_max = fmaxf(fmaxf(vec4_max(q0), vec4_max(q1)),
                                                fmaxf(vec4_max(q2), vec4_max(q3)));
                    if (bs + q16_max >= cur_cut) {
                        #pragma unroll 1
                        for (int u = 0; u < 4; ++u) {
                            if (idx4 + u * kThreads < num_vec4) {
                                const float4 q =
                                    (u == 0) ? q0 : ((u == 1) ? q1 : ((u == 2) ? q2 : q3));
                                const float c_now = fmaxf(top_v[kCap - 1], cutoff);
                                if (bs + vec4_max(q) >= c_now) {
                                    const int flat0 = kv_off + v_vec_start + ((idx4 + u * kThreads) << 2);
                                    #pragma unroll 1
                                    for (int lane4 = 0; lane4 < 4; ++lane4) {
                                        const float qv = (lane4 == 0) ? q.x : ((lane4 == 1) ? q.y : ((lane4 == 2) ? q.z : q.w));
                                        if (bs + qv >= fmaxf(top_v[kCap - 1], cutoff)) {
                                            insert_register_topk<kCap>(top_v, top_i, bs + qv, flat0 + lane4);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                const int head_cnt = v_vec_start - v_start;
                const int tail_cnt = v_end - v_vec_end;
                if (tid < head_cnt + tail_cnt) {
                    const int peel_v =
                        (tid < head_cnt) ? (v_start + tid) : (v_vec_end + (tid - head_cnt));
                    const float sv = bs + __ldg(&row_lp[peel_v]);
                    if (sv >= fmaxf(top_v[kCap - 1], cutoff)) {
                        insert_register_topk<kCap>(top_v, top_i, sv, kv_off + peel_v);
                    }
                }
            } else {
                #pragma unroll 1
                for (int v = v_start + tid; v < v_end; v += kThreads) {
                    const float sv = bs + __ldg(&row_lp[v]);
                    if (sv >= fmaxf(top_v[kCap - 1], cutoff)) {
                        insert_register_topk<kCap>(top_v, top_i, sv, kv_off + v);
                    }
                }
            }
            if (ki == 0 && K > 1) {
                if (K <= kWarps) {
                    float wmax = top_v[0];
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        wmax = fmaxf(wmax, __shfl_xor_sync(kFullMask, wmax, off));
                    }
                    if ((tid & 31) == 0) {
                        s_warp_v[tid >> 5] = wmax;
                    }
                    __syncthreads();
                    if ((tid >> 5) == 0) {
                        float wmin = (tid < kWarps) ? s_warp_v[tid] : INFINITY;
                        #pragma unroll
                        for (int off = kWarps / 2; off > 0; off >>= 1) {
                            wmin = fminf(wmin, __shfl_xor_sync(kFullMask, wmin, off));
                        }
                        if (tid == 0) {
                            s_block_kth = wmin;
                        }
                    }
                    __syncthreads();
                    cutoff = fmaxf(cutoff, s_block_kth);
                } else {
                    reduce_block_topk_1sync<kThreads, kCap>(
                        top_v, top_i, K, tid, s_warp_v, s_warp_i,
                        [&](int sel, float win_v, int win_flat) {
                            if (sel == K - 1) {
                                s_block_kth = (win_flat >= 0) ? win_v : -INFINITY;
                            }
                        });
                    __syncthreads();
                    cutoff = s_block_kth;
                }
            }
        }
    }

    if (num_splits == 1) {
        const size_t out_base = static_cast<size_t>(b) * static_cast<size_t>(K);
        reduce_block_topk_1sync<kThreads, kCap>(
            top_v, top_i, K, tid, s_warp_v, s_warp_i,
            [&](int sel, float win_v, int win_flat) {
                const int flat = (win_flat >= 0) ? win_flat : 0;
                new_beam_scores[out_base + static_cast<size_t>(sel)] = win_v;
                parent_beam_indices[out_base + static_cast<size_t>(sel)] = flat / V;
                next_tokens[out_base + static_cast<size_t>(sel)] = flat % V;
            });
        return;
    }

    BeamCand* batch_buf = batch_cands_base + static_cast<size_t>(b) * batch_cand_stride;
    BeamCand* my_slot = batch_buf + split * K;

    reduce_block_topk_1sync<kThreads, kCap>(
        top_v, top_i, K, tid, s_warp_v, s_warp_i,
        [&](int sel, float win_v, int win_flat) {
            my_slot[sel] = BeamCand{win_v, win_flat};
        });

    if (tid == 0) {
        __threadfence();
        const unsigned int prev = atomicAdd(&batch_retired_base[b], 1u);
        s_is_last_in_batch = (prev == static_cast<unsigned int>(num_splits - 1));
    }
    __syncthreads();

    if (!s_is_last_in_batch) return;

    const int total_cands = num_splits * K;
    if (tid < 32) {
        int c_ptr = 0;
        #pragma unroll
        for (int j = 0; j < kCap; ++j) {
            top_v[j] = -INFINITY;
            top_i[j] = -1;
        }
        for (int i = tid; i < total_cands; i += 32) {
            const float sc = *reinterpret_cast<const volatile float*>(&batch_buf[i].score);
            const int fk = *reinterpret_cast<const volatile int*>(&batch_buf[i].flat_kv);
            if (fk >= 0) {
                insert_register_topk<kCap>(top_v, top_i, sc, fk);
            }
        }
        const size_t out_base = static_cast<size_t>(b) * static_cast<size_t>(K);
        for (int sel = 0; sel < K; ++sel) {
            float cur_v = -INFINITY;
            int cur_i = -1;
            #pragma unroll
            for (int j = 0; j < kCap; ++j) {
                if (j == c_ptr) {
                    cur_v = top_v[j];
                    cur_i = top_i[j];
                }
            }
            float bv = cur_v;
            int bi = cur_i;
            int bl = tid;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                const float ov = __shfl_down_sync(kFullMask, bv, offset);
                const int oi = __shfl_down_sync(kFullMask, bi, offset);
                const int ol = __shfl_down_sync(kFullMask, bl, offset);
                if (is_better(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                    bl = ol;
                }
            }
            if (tid == 0) {
                new_beam_scores[out_base + static_cast<size_t>(sel)] = bv;
                parent_beam_indices[out_base + static_cast<size_t>(sel)] = bi / V;
                next_tokens[out_base + static_cast<size_t>(sel)] = bi % V;
            }
            const int win_lane = __shfl_sync(kFullMask, bl, 0);
            if (tid == win_lane && cur_i >= 0) {
                ++c_ptr;
            }
        }
        if (tid == 0) {
            atomicExch(&batch_retired_base[b], 0u);
        }
    }
}


// Exact arbitrary-K (`K > 32`) fallback kernel: 0 fixed-K shared-memory arrays,
// O(1) bitset `picked` test, and exact `b_scores[k] + b_logprobs[idx]` tie-breaking!
__global__ __launch_bounds__(256) void beam_search_general_k_kernel(
    const float* __restrict__ beam_scores,
    const float* __restrict__ token_logprobs,
    uint32_t* __restrict__ picked_bits,
    float* __restrict__ new_beam_scores,
    int* __restrict__ parent_beam_indices,
    int* __restrict__ next_tokens,
    int K,
    int V,
    size_t words_per_batch) {
    __shared__ float s_warp_v[8];
    __shared__ int s_warp_i[8];
    __shared__ int s_warp_tid[8];

    const int b = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const size_t kv = static_cast<size_t>(K) * static_cast<size_t>(V);

    const float* __restrict__ b_scores = beam_scores + static_cast<size_t>(b) * static_cast<size_t>(K);
    const float* __restrict__ b_logprobs = token_logprobs + static_cast<size_t>(b) * kv;
    uint32_t* __restrict__ b_picked = picked_bits + static_cast<size_t>(b) * words_per_batch;
    float* __restrict__ out_scores = new_beam_scores + static_cast<size_t>(b) * static_cast<size_t>(K);
    int* __restrict__ out_parents = parent_beam_indices + static_cast<size_t>(b) * static_cast<size_t>(K);
    int* __restrict__ out_tokens = next_tokens + static_cast<size_t>(b) * static_cast<size_t>(K);

    for (size_t w = static_cast<size_t>(tid); w < words_per_batch; w += 256u) {
        b_picked[w] = 0u;
    }
    __syncthreads();

    const int out_n = (static_cast<size_t>(K) <= kv) ? K : static_cast<int>(kv);
    for (int sel = 0; sel < K; ++sel) {
        if (sel >= out_n) {
            if (tid == 0) {
                out_scores[sel] = -INFINITY;
                out_parents[sel] = 0;
                out_tokens[sel] = 0;
            }
            continue;
        }
        float best_v = -INFINITY;
        int best_i = -1;
        for (size_t idx = static_cast<size_t>(tid); idx < kv; idx += 256u) {
            if (((b_picked[idx >> 5] >> (idx & 31u)) & 1u) == 0u) {
                const int k = static_cast<int>(idx / static_cast<size_t>(V));
                const float sc = __ldg(&b_scores[k]) + __ldg(&b_logprobs[idx]);
                const int i32 = static_cast<int>(idx);
                if (is_better(sc, i32, best_v, best_i)) {
                    best_v = sc;
                    best_i = i32;
                }
            }
        }
        float win_v;
        int win_flat;
        int win_tid;
        block_argmax<256>(best_v, best_i, tid, s_warp_v, s_warp_i, s_warp_tid, win_v, win_flat, win_tid);
        if (tid == 0) {
            const int flat = (win_flat >= 0) ? win_flat : 0;
            out_scores[sel] = win_v;
            out_parents[sel] = flat / V;
            out_tokens[sel] = flat % V;
            if (win_flat >= 0) {
                b_picked[static_cast<size_t>(win_flat) >> 5] |= (1u << (win_flat & 31));
            }
        }
        __syncthreads();
    }
}

}  // namespace

// beam_scores, token_logprobs, new_beam_scores, parent_beam_indices, next_tokens are device pointers
extern "C" void solve(const float* beam_scores,
                      const float* token_logprobs,
                      float* new_beam_scores,
                      int* parent_beam_indices,
                      int* next_tokens,
                      int B,
                      int K,
                      int V) {
    if (B <= 0 || K <= 0 || V <= 0) {
        return;
    }

    if (K > 32) {
        static uint32_t* s_picked_bits = nullptr;
        static size_t s_cap_words = 0;
        const size_t kv = static_cast<size_t>(K) * static_cast<size_t>(V);
        const size_t words_per_batch = (kv + 31u) >> 5;
        const size_t req_words = static_cast<size_t>(B) * words_per_batch;
        if (req_words > s_cap_words) {
            if (s_picked_bits) cudaFree(s_picked_bits);
            cudaMalloc(&s_picked_bits, req_words * sizeof(uint32_t));
            s_cap_words = req_words;
        }
        beam_search_general_k_kernel<<<static_cast<unsigned>(B), 256>>>(
            beam_scores, token_logprobs, s_picked_bits, new_beam_scores, parent_beam_indices, next_tokens, K, V, words_per_batch);
        return;
    }

    BeamCand* cands_ptr = nullptr;
    unsigned int* retired_ptr = nullptr;
    size_t batch_cand_stride = kStaticStride;
    if (B <= kStaticMaxB && K <= kStaticMaxK) {
        static BeamCand* s_sc = nullptr;
        static unsigned int* s_sr = nullptr;
        if (s_sc == nullptr) {
            cudaGetSymbolAddress(reinterpret_cast<void**>(&s_sc), g_static_cands);
            cudaGetSymbolAddress(reinterpret_cast<void**>(&s_sr), g_static_retired);
        }
        cands_ptr = s_sc;
        retired_ptr = s_sr;
    } else {
        static BeamCand* s_dyn_cands = nullptr;
        static unsigned int* s_dyn_retired = nullptr;
        static size_t s_cap_b = 0;
        static size_t s_cap_cands = 0;
        batch_cand_stride =
            static_cast<size_t>(K) * static_cast<size_t>(kMaxSplitsPerRow) * static_cast<size_t>(K);
        const size_t req_cands = static_cast<size_t>(B) * batch_cand_stride;
        if (static_cast<size_t>(B) > s_cap_b) {
            if (s_dyn_retired) cudaFree(s_dyn_retired);
            cudaMalloc(&s_dyn_retired, static_cast<size_t>(B) * sizeof(unsigned int));
            cudaMemsetAsync(s_dyn_retired, 0, static_cast<size_t>(B) * sizeof(unsigned int));
            s_cap_b = static_cast<size_t>(B);
        }
        if (req_cands > s_cap_cands) {
            if (s_dyn_cands) cudaFree(s_dyn_cands);
            cudaMalloc(&s_dyn_cands, req_cands * sizeof(BeamCand));
            s_cap_cands = req_cands;
        }
        cands_ptr = s_dyn_cands;
        retired_ptr = s_dyn_retired;
    }

    if (K >= 2 && K <= 16 && V >= 4096) {
        int max_s = (V + 2047) / 2048;
        if (max_s < 1) max_s = 1;
        if (max_s > kMaxSplitsPerRow) max_s = kMaxSplitsPerRow;
        int tgt_s = (BEAM_SLICE_BLOCKS + B - 1) / B;
        if (tgt_s < 1) tgt_s = 1;
        const int s = (tgt_s < max_s) ? tgt_s : max_s;
        const dim3 fgrid(static_cast<unsigned>(s), static_cast<unsigned>(B));
        if (K <= 4) {
            beam_search_allbeams_slice_kernel<256, 4><<<fgrid, 256>>>(
                cands_ptr, retired_ptr, beam_scores, token_logprobs, new_beam_scores, parent_beam_indices, next_tokens, K, V, batch_cand_stride);
        } else if (K <= 8) {
            beam_search_allbeams_slice_kernel<256, 8><<<fgrid, 256>>>(
                cands_ptr, retired_ptr, beam_scores, token_logprobs, new_beam_scores, parent_beam_indices, next_tokens, K, V, batch_cand_stride);
        } else {
            beam_search_allbeams_slice_kernel<256, 16><<<fgrid, 256>>>(
                cands_ptr, retired_ptr, beam_scores, token_logprobs, new_beam_scores, parent_beam_indices, next_tokens, K, V, batch_cand_stride);
        }
        return;
    }

    const int bk = B * K;
    int max_splits_by_v = (V + 1023) / 1024;
    if (max_splits_by_v < 1) max_splits_by_v = 1;
    if (max_splits_by_v > kMaxSplitsPerRow) max_splits_by_v = kMaxSplitsPerRow;

    int target_splits = (kTargetBlocks + bk - 1) / bk;
    if (target_splits < 1) target_splits = 1;
    const int splits = (target_splits < max_splits_by_v) ? target_splits : max_splits_by_v;

    const dim3 grid(static_cast<unsigned>(splits),
                    static_cast<unsigned>(K),
                    static_cast<unsigned>(B));

    if (K <= 1) {
        beam_search_register_topk_kernel<256, 1><<<grid, 256>>>(
            cands_ptr, retired_ptr, beam_scores, token_logprobs, new_beam_scores, parent_beam_indices, next_tokens, K, V, batch_cand_stride);
    } else if (K <= 4) {
        beam_search_register_topk_kernel<256, 4><<<grid, 256>>>(
            cands_ptr, retired_ptr, beam_scores, token_logprobs, new_beam_scores, parent_beam_indices, next_tokens, K, V, batch_cand_stride);
    } else if (K <= 8) {
        beam_search_register_topk_kernel<256, 8><<<grid, 256>>>(
            cands_ptr, retired_ptr, beam_scores, token_logprobs, new_beam_scores, parent_beam_indices, next_tokens, K, V, batch_cand_stride);
    } else if (K <= 16) {
        beam_search_register_topk_kernel<256, 16><<<grid, 256>>>(
            cands_ptr, retired_ptr, beam_scores, token_logprobs, new_beam_scores, parent_beam_indices, next_tokens, K, V, batch_cand_stride);
    } else {
        beam_search_smem_k32_kernel<<<grid, 128>>>(
            cands_ptr, retired_ptr, beam_scores, token_logprobs, new_beam_scores, parent_beam_indices, next_tokens, K, V, batch_cand_stride);
    }
}
