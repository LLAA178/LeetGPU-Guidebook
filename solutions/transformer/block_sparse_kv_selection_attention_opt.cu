#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kMaxHeadDim = 128;
constexpr int kMaxSplits = 32;
constexpr float kLog2E = 1.4426950408889634074f;

struct Workspace {
  void* ptr = nullptr;
  size_t capacity = 0;

  bool ensure(size_t bytes) {
    if (bytes <= capacity && ptr != nullptr) return true;
    if (ptr != nullptr) {
      cudaFree(ptr);
      ptr = nullptr;
      capacity = 0;
    }
    if (cudaMalloc(&ptr, bytes) != cudaSuccess) {
      ptr = nullptr;
      capacity = 0;
      return false;
    }
    capacity = bytes;
    return true;
  }
};

Workspace& get_workspace() {
  static Workspace ws;
  return ws;
}

__host__ __device__ inline size_t align256(size_t n) {
  return (n + 255u) & ~static_cast<size_t>(255u);
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, offset);
  }
  return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, offset));
  }
  return val;
}

__device__ __forceinline__ bool score_better(float va, int ia, float vb, int ib) {
  return (va > vb) || (va == vb && ia < ib);
}

// Stage 1: Single-pass K read. Computes token_scores[h, t] = Q[h] . K[h, t]
// and block_scores[h, b] = mean_{t in b}(Q[h] . K[h, t]).
template <bool kVec4>
__global__ void score_keys_and_blocks_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    float* __restrict__ token_scores,
    float* __restrict__ block_scores,
    int num_heads,
    int seq_len,
    int head_dim,
    int block_size,
    int num_blocks) {
  int b = blockIdx.x;
  int h = blockIdx.y;
  if (b >= num_blocks || h >= num_heads) return;

  int tid = threadIdx.x;
  int warp_id = tid >> 5;
  int lane = tid & 31;

  int t_start = b * block_size;
  int t_end = t_start + block_size;
  if (t_end > seq_len) t_end = seq_len;
  int count = t_end - t_start;

  const float* q_ptr = Q + static_cast<size_t>(h) * head_dim;
  const float* k_head = K + static_cast<size_t>(h) * seq_len * head_dim;
  float* t_scores = token_scores + static_cast<size_t>(h) * seq_len;

  float warp_block_sum = 0.0f;

  if (kVec4) {
    int vec_dim = head_dim >> 2;
    float4 q4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (lane < vec_dim) {
      q4 = reinterpret_cast<const float4*>(q_ptr)[lane];
    }

    for (int t = t_start + warp_id; t < t_end; t += kWarps) {
      float dot = 0.0f;
      if (lane < vec_dim) {
        float4 k4 = reinterpret_cast<const float4*>(
            k_head + static_cast<size_t>(t) * head_dim)[lane];
        dot = fmaf(q4.x, k4.x, fmaf(q4.y, k4.y, fmaf(q4.z, k4.z, q4.w * k4.w)));
      }
      dot = warp_reduce_sum(dot);
      if (lane == 0) {
        t_scores[t] = dot;
        warp_block_sum += dot;
      }
    }
  } else {
    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int d = lane + i * 32;
      if (d < head_dim) q_reg[i] = q_ptr[d];
    }

    for (int t = t_start + warp_id; t < t_end; t += kWarps) {
      const float* k_row = k_head + static_cast<size_t>(t) * head_dim;
      float dot = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        int d = lane + i * 32;
        if (d < head_dim) {
          dot = fmaf(q_reg[i], k_row[d], dot);
        }
      }
      dot = warp_reduce_sum(dot);
      if (lane == 0) {
        t_scores[t] = dot;
        warp_block_sum += dot;
      }
    }
  }

  __shared__ float s_warp_sum[kWarps];
  if (lane == 0) {
    s_warp_sum[warp_id] = warp_block_sum;
  }
  __syncthreads();

  if (tid == 0) {
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      total += s_warp_sum[w];
    }
    block_scores[static_cast<size_t>(h) * num_blocks + b] =
        total / static_cast<float>(count);
  }
}

// Stage 2: Deterministic top-k block selection per head.
// Fast bitonic sort in shared memory when num_blocks <= 1024;
// iterative parallel argmax fallback for num_blocks > 1024.
__global__ void select_topk_blocks_kernel(
    float* __restrict__ block_scores,
    int* __restrict__ selected_blocks,
    int num_heads,
    int num_blocks,
    int k_sel) {
  int h = blockIdx.x;
  if (h >= num_heads) return;

  int tid = threadIdx.x;
  float* b_scores = block_scores + static_cast<size_t>(h) * num_blocks;
  int* sel = selected_blocks + static_cast<size_t>(h) * k_sel;

  if (num_blocks <= 1024) {
    __shared__ float s_val[1024];
    __shared__ int s_idx[1024];

    int n_pow2 = 1;
    while (n_pow2 < num_blocks) n_pow2 <<= 1;

    for (int i = tid; i < n_pow2; i += blockDim.x) {
      if (i < num_blocks) {
        s_val[i] = b_scores[i];
        s_idx[i] = i;
      } else {
        s_val[i] = -INFINITY;
        s_idx[i] = num_blocks + i;
      }
    }
    __syncthreads();

    for (int k = 2; k <= n_pow2; k <<= 1) {
      for (int j = k >> 1; j > 0; j >>= 1) {
        for (int i = tid; i < n_pow2; i += blockDim.x) {
          int ixj = i ^ j;
          if (ixj > i) {
            bool want_desc = ((i & k) == 0);
            float vi = s_val[i];
            int ii = s_idx[i];
            float vj = s_val[ixj];
            int ij = s_idx[ixj];
            bool do_swap = want_desc ? score_better(vj, ij, vi, ii)
                                     : score_better(vi, ii, vj, ij);
            if (do_swap) {
              s_val[i] = vj;
              s_idx[i] = ij;
              s_val[ixj] = vi;
              s_idx[ixj] = ii;
            }
          }
        }
        __syncthreads();
      }
    }

    for (int i = tid; i < k_sel; i += blockDim.x) {
      sel[i] = s_idx[i];
    }
    return;
  }

  // Fallback for num_blocks > 1024 (e.g., block_size = 1, seq_len = 8192)
  __shared__ float s_best_val[kWarps];
  __shared__ int s_best_idx[kWarps];
  int warp_id = tid >> 5;
  int lane = tid & 31;

  for (int out_i = 0; out_i < k_sel; ++out_i) {
    float best_v = -INFINITY;
    int best_id = num_blocks;
    for (int b = tid; b < num_blocks; b += blockDim.x) {
      float v = b_scores[b];
      if (score_better(v, b, best_v, best_id)) {
        best_v = v;
        best_id = b;
      }
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      float ov = __shfl_down_sync(0xffffffffu, best_v, offset);
      int oid = __shfl_down_sync(0xffffffffu, best_id, offset);
      if (score_better(ov, oid, best_v, best_id)) {
        best_v = ov;
        best_id = oid;
      }
    }

    if (lane == 0) {
      s_best_val[warp_id] = best_v;
      s_best_idx[warp_id] = best_id;
    }
    __syncthreads();

    if (tid == 0) {
      float gv = s_best_val[0];
      int gid = s_best_idx[0];
#pragma unroll
      for (int w = 1; w < kWarps; ++w) {
        if (score_better(s_best_val[w], s_best_idx[w], gv, gid)) {
          gv = s_best_val[w];
          gid = s_best_idx[w];
        }
      }
      sel[out_i] = gid;
      b_scores[gid] = -INFINITY;
    }
    __syncthreads();
  }
}

// Stage 3: Split-KV sparse V attention using cached token_scores.
// Reads ONLY selected V blocks (never re-reads K).
template <bool kVec4, bool kDense>
__global__ void sparse_v_attention_split_kernel(
    const float* __restrict__ token_scores,
    const float* __restrict__ V,
    const int* __restrict__ selected_blocks,
    float* __restrict__ split_m,
    float* __restrict__ split_l,
    float* __restrict__ split_o,
    float* __restrict__ output,
    int num_heads,
    int seq_len,
    int head_dim,
    int block_size,
    int k_sel,
    int num_splits,
    float inv_sqrt_d) {
  int split_id = blockIdx.x;
  int h = blockIdx.y;
  if (split_id >= num_splits || h >= num_heads) return;

  int tid = threadIdx.x;
  int warp_id = tid >> 5;
  int lane = tid & 31;

  int b_begin = (split_id * k_sel) / num_splits;
  int b_end = ((split_id + 1) * k_sel) / num_splits;

  const float* t_scores = token_scores + static_cast<size_t>(h) * seq_len;
  const float* v_head = V + static_cast<size_t>(h) * seq_len * head_dim;
  const int* sel = kDense ? nullptr : (selected_blocks + static_cast<size_t>(h) * k_sel);

  // Pass 3a: find max score in this split (reads only cached token_scores)
  float local_max = -FLT_MAX;
  for (int sb = b_begin; sb < b_end; ++sb) {
    int b = kDense ? sb : sel[sb];
    int t_start = b * block_size;
    int t_end = t_start + block_size;
    if (t_end > seq_len) t_end = seq_len;
    for (int t = t_start + tid; t < t_end; t += blockDim.x) {
      float s = t_scores[t] * inv_sqrt_d;
      if (s > local_max) local_max = s;
    }
  }

  local_max = warp_reduce_max(local_max);
  __shared__ float s_warp_max[kWarps];
  if (lane == 0) s_warp_max[warp_id] = local_max;
  __syncthreads();

  __shared__ float s_m_split;
  if (tid == 0) {
    float m = s_warp_max[0];
#pragma unroll
    for (int w = 1; w < kWarps; ++w) {
      m = fmaxf(m, s_warp_max[w]);
    }
    s_m_split = m;
  }
  __syncthreads();

  float m_split = s_m_split;
  float scale_log2e = inv_sqrt_d * kLog2E;
  float m_log2e = m_split * kLog2E;

  __shared__ float s_l[kWarps];
  __shared__ __align__(16) float s_o[kWarps][kMaxHeadDim];

  float l_acc = 0.0f;

  if (kVec4) {
    int vec_dim = head_dim >> 2;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int sb = b_begin; sb < b_end; ++sb) {
      int b = kDense ? sb : sel[sb];
      int t_start = b * block_size;
      int t_end = t_start + block_size;
      if (t_end > seq_len) t_end = seq_len;
      for (int t = t_start + warp_id; t < t_end; t += kWarps) {
        float w = exp2f(fmaf(t_scores[t], scale_log2e, -m_log2e));
        if (lane == 0) l_acc += w;
        if (lane < vec_dim) {
          float4 v4 = reinterpret_cast<const float4*>(
              v_head + static_cast<size_t>(t) * head_dim)[lane];
          acc.x = fmaf(w, v4.x, acc.x);
          acc.y = fmaf(w, v4.y, acc.y);
          acc.z = fmaf(w, v4.z, acc.z);
          acc.w = fmaf(w, v4.w, acc.w);
        }
      }
    }

    if (lane == 0) s_l[warp_id] = l_acc;
    if (lane < vec_dim) {
      reinterpret_cast<float4*>(s_o[warp_id])[lane] = acc;
    }
  } else {
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int sb = b_begin; sb < b_end; ++sb) {
      int b = kDense ? sb : sel[sb];
      int t_start = b * block_size;
      int t_end = t_start + block_size;
      if (t_end > seq_len) t_end = seq_len;
      for (int t = t_start + warp_id; t < t_end; t += kWarps) {
        float w = exp2f(fmaf(t_scores[t], scale_log2e, -m_log2e));
        if (lane == 0) l_acc += w;
        const float* v_row = v_head + static_cast<size_t>(t) * head_dim;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          int d = lane + i * 32;
          if (d < head_dim) {
            acc[i] = fmaf(w, v_row[d], acc[i]);
          }
        }
      }
    }

    if (lane == 0) s_l[warp_id] = l_acc;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int d = lane + i * 32;
      if (d < head_dim) {
        s_o[warp_id][d] = acc[i];
      }
    }
  }
  __syncthreads();

  __shared__ float s_l_total;
  if (tid == 0) {
    float lt = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      lt += s_l[w];
    }
    s_l_total = lt;
    if (num_splits > 1) {
      size_t idx = static_cast<size_t>(h) * num_splits + split_id;
      split_m[idx] = m_split;
      split_l[idx] = lt;
    }
  }
  __syncthreads();

  if (tid < head_dim) {
    float sum_d = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      sum_d += s_o[w][tid];
    }
    if (num_splits == 1) {
      output[static_cast<size_t>(h) * head_dim + tid] = sum_d / s_l_total;
    } else {
      size_t out_idx =
          (static_cast<size_t>(h) * num_splits + split_id) * head_dim + tid;
      split_o[out_idx] = sum_d;
    }
  }
}

// Stage 4: Merge Split-KV partial results into final output.
__global__ void reduce_splits_kernel(
    const float* __restrict__ split_m,
    const float* __restrict__ split_l,
    const float* __restrict__ split_o,
    float* __restrict__ output,
    int num_heads,
    int head_dim,
    int num_splits) {
  int h = blockIdx.x;
  if (h >= num_heads) return;

  int tid = threadIdx.x;
  const float* m_ptr = split_m + static_cast<size_t>(h) * num_splits;
  const float* l_ptr = split_l + static_cast<size_t>(h) * num_splits;
  const float* o_ptr = split_o + static_cast<size_t>(h) * num_splits * head_dim;

  __shared__ float s_scale[kMaxSplits];
  __shared__ float s_inv_l;

  if (tid == 0) {
    float m_global = -FLT_MAX;
    for (int s = 0; s < num_splits; ++s) {
      m_global = fmaxf(m_global, m_ptr[s]);
    }
    float l_global = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
      float sc = exp2f((m_ptr[s] - m_global) * kLog2E);
      s_scale[s] = sc;
      l_global += l_ptr[s] * sc;
    }
    s_inv_l = 1.0f / l_global;
  }
  __syncthreads();

  if (tid < head_dim) {
    float acc = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
      acc = fmaf(s_scale[s], o_ptr[static_cast<size_t>(s) * head_dim + tid], acc);
    }
    output[static_cast<size_t>(h) * head_dim + tid] = acc * s_inv_l;
  }
}

}  // namespace

extern "C" void solve(const float* Q, const float* K, const float* V, float* output, int num_heads,
                      int seq_len, int head_dim, int block_size, int num_selected) {
  if (num_heads <= 0 || seq_len <= 0 || head_dim <= 0 || block_size <= 0 || num_selected <= 0) {
    return;
  }

  int num_blocks = (seq_len + block_size - 1) / block_size;
  int k_sel = num_selected < num_blocks ? num_selected : num_blocks;
  bool is_dense = (k_sel >= num_blocks);

  // Choose Split-KV count so total CTAs saturate SMs while keeping >= 4 blocks/split.
  int num_splits = 1;
  if (k_sel >= 8) {
    int target_ctas = 256;
    num_splits = (target_ctas + num_heads - 1) / num_heads;
    int max_by_blocks = k_sel / 4;
    if (num_splits > max_by_blocks) num_splits = max_by_blocks;
    if (num_splits > kMaxSplits) num_splits = kMaxSplits;
    if (num_splits < 1) num_splits = 1;
  }

  size_t sz_token_scores = align256(static_cast<size_t>(num_heads) * seq_len * sizeof(float));
  size_t sz_block_scores = align256(static_cast<size_t>(num_heads) * num_blocks * sizeof(float));
  size_t sz_sel = align256(static_cast<size_t>(num_heads) * k_sel * sizeof(int));
  size_t sz_split_m = align256(static_cast<size_t>(num_heads) * num_splits * sizeof(float));
  size_t sz_split_l = align256(static_cast<size_t>(num_heads) * num_splits * sizeof(float));
  size_t sz_split_o = align256(static_cast<size_t>(num_heads) * num_splits * head_dim * sizeof(float));
  size_t total_bytes = sz_token_scores + sz_block_scores + sz_sel + sz_split_m + sz_split_l + sz_split_o;

  Workspace& ws = get_workspace();
  if (!ws.ensure(total_bytes)) return;

  char* base = static_cast<char*>(ws.ptr);
  float* d_token_scores = reinterpret_cast<float*>(base);
  base += sz_token_scores;
  float* d_block_scores = reinterpret_cast<float*>(base);
  base += sz_block_scores;
  int* d_selected = reinterpret_cast<int*>(base);
  base += sz_sel;
  float* d_split_m = reinterpret_cast<float*>(base);
  base += sz_split_m;
  float* d_split_l = reinterpret_cast<float*>(base);
  base += sz_split_l;
  float* d_split_o = reinterpret_cast<float*>(base);

  bool vec4_qk = ((head_dim & 3) == 0) &&
                 ((reinterpret_cast<uintptr_t>(Q) & 15u) == 0) &&
                 ((reinterpret_cast<uintptr_t>(K) & 15u) == 0);
  bool vec4_v = ((head_dim & 3) == 0) &&
                ((reinterpret_cast<uintptr_t>(V) & 15u) == 0);

  // Stage 1: Score all keys and compute block mean scores in a single K pass.
  dim3 grid_stage1(num_blocks, num_heads);
  if (vec4_qk) {
    score_keys_and_blocks_kernel<true><<<grid_stage1, kThreads>>>(
        Q, K, d_token_scores, d_block_scores, num_heads, seq_len, head_dim, block_size, num_blocks);
  } else {
    score_keys_and_blocks_kernel<false><<<grid_stage1, kThreads>>>(
        Q, K, d_token_scores, d_block_scores, num_heads, seq_len, head_dim, block_size, num_blocks);
  }

  // Stage 2: Select top-k blocks per head (skipped when dense).
  if (!is_dense) {
    select_topk_blocks_kernel<<<num_heads, kThreads>>>(
        d_block_scores, d_selected, num_heads, num_blocks, k_sel);
  }

  // Stage 3: Split-KV sparse V attention.
  float inv_sqrt_d = 1.0f / sqrtf(static_cast<float>(head_dim));
  dim3 grid_stage3(num_splits, num_heads);
  if (vec4_v) {
    if (is_dense) {
      sparse_v_attention_split_kernel<true, true><<<grid_stage3, kThreads>>>(
          d_token_scores, V, d_selected, d_split_m, d_split_l, d_split_o, output,
          num_heads, seq_len, head_dim, block_size, k_sel, num_splits, inv_sqrt_d);
    } else {
      sparse_v_attention_split_kernel<true, false><<<grid_stage3, kThreads>>>(
          d_token_scores, V, d_selected, d_split_m, d_split_l, d_split_o, output,
          num_heads, seq_len, head_dim, block_size, k_sel, num_splits, inv_sqrt_d);
    }
  } else {
    if (is_dense) {
      sparse_v_attention_split_kernel<false, true><<<grid_stage3, kThreads>>>(
          d_token_scores, V, d_selected, d_split_m, d_split_l, d_split_o, output,
          num_heads, seq_len, head_dim, block_size, k_sel, num_splits, inv_sqrt_d);
    } else {
      sparse_v_attention_split_kernel<false, false><<<grid_stage3, kThreads>>>(
          d_token_scores, V, d_selected, d_split_m, d_split_l, d_split_o, output,
          num_heads, seq_len, head_dim, block_size, k_sel, num_splits, inv_sqrt_d);
    }
  }

  // Stage 4: Merge Split-KV partial results.
  if (num_splits > 1) {
    reduce_splits_kernel<<<num_heads, kMaxHeadDim>>>(
        d_split_m, d_split_l, d_split_o, output, num_heads, head_dim, num_splits);
  }
}
