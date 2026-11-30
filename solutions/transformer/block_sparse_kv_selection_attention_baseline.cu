#include <cuda_runtime.h>
#include <math.h>
#include <float.h>

namespace {

constexpr int kBlockThreads = 256;

__global__ void compute_block_scores_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    float* __restrict__ block_scores,
    int num_heads,
    int seq_len,
    int head_dim,
    int block_size,
    int num_blocks) {
  int b = blockIdx.x;
  int h = blockIdx.y;
  if (b >= num_blocks || h >= num_heads) return;

  int t_start = b * block_size;
  int t_end = t_start + block_size;
  if (t_end > seq_len) t_end = seq_len;
  int count = t_end - t_start;
  float inv_count = 1.0f / static_cast<float>(count);

  const float* q_ptr = Q + static_cast<size_t>(h) * head_dim;
  const float* k_head = K + static_cast<size_t>(h) * seq_len * head_dim;

  float partial = 0.0f;
  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
    float k_sum = 0.0f;
    for (int t = t_start; t < t_end; ++t) {
      k_sum += k_head[static_cast<size_t>(t) * head_dim + d];
    }
    partial += q_ptr[d] * (k_sum * inv_count);
  }

  __shared__ float s_sum[kBlockThreads];
  s_sum[threadIdx.x] = partial;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      s_sum[threadIdx.x] += s_sum[threadIdx.x + stride];
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    block_scores[static_cast<size_t>(h) * num_blocks + b] = s_sum[0];
  }
}

__global__ void select_and_attend_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ block_scores,
    int* __restrict__ selected_blocks,
    float* __restrict__ output,
    int num_heads,
    int seq_len,
    int head_dim,
    int block_size,
    int num_blocks,
    int k_sel) {
  int h = blockIdx.x;
  if (h >= num_heads) return;

  float* b_scores = block_scores + static_cast<size_t>(h) * num_blocks;
  int* sel = selected_blocks + static_cast<size_t>(h) * k_sel;

  if (threadIdx.x == 0) {
    if (k_sel >= num_blocks) {
      for (int i = 0; i < num_blocks; ++i) {
        sel[i] = i;
      }
    } else {
      for (int i = 0; i < k_sel; ++i) {
        float best_val = -FLT_MAX;
        int best_idx = -1;
        for (int b = 0; b < num_blocks; ++b) {
          float val = b_scores[b];
          if (best_idx < 0 || val > best_val) {
            best_val = val;
            best_idx = b;
          }
        }
        sel[i] = best_idx;
        b_scores[best_idx] = -INFINITY;
      }
    }
  }
  __syncthreads();

  const float* q_ptr = Q + static_cast<size_t>(h) * head_dim;
  const float* k_head = K + static_cast<size_t>(h) * seq_len * head_dim;
  const float* v_head = V + static_cast<size_t>(h) * seq_len * head_dim;
  float* out_ptr = output + static_cast<size_t>(h) * head_dim;

  float inv_sqrt_d = rsqrtf(static_cast<float>(head_dim));

  __shared__ float s_max;
  __shared__ float s_sum_exp;

  if (threadIdx.x == 0) {
    float max_score = -FLT_MAX;
    for (int i = 0; i < k_sel; ++i) {
      int b = sel[i];
      int t_start = b * block_size;
      int t_end = t_start + block_size;
      if (t_end > seq_len) t_end = seq_len;
      for (int t = t_start; t < t_end; ++t) {
        const float* k_row = k_head + static_cast<size_t>(t) * head_dim;
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
          dot += q_ptr[d] * k_row[d];
        }
        float score = dot * inv_sqrt_d;
        if (score > max_score) max_score = score;
      }
    }
    s_max = max_score;

    float sum_exp = 0.0f;
    for (int i = 0; i < k_sel; ++i) {
      int b = sel[i];
      int t_start = b * block_size;
      int t_end = t_start + block_size;
      if (t_end > seq_len) t_end = seq_len;
      for (int t = t_start; t < t_end; ++t) {
        const float* k_row = k_head + static_cast<size_t>(t) * head_dim;
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
          dot += q_ptr[d] * k_row[d];
        }
        sum_exp += expf(dot * inv_sqrt_d - max_score);
      }
    }
    s_sum_exp = sum_exp;
  }
  __syncthreads();

  float max_score = s_max;
  float inv_sum_exp = 1.0f / s_sum_exp;

  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
    float acc = 0.0f;
    for (int i = 0; i < k_sel; ++i) {
      int b = sel[i];
      int t_start = b * block_size;
      int t_end = t_start + block_size;
      if (t_end > seq_len) t_end = seq_len;
      for (int t = t_start; t < t_end; ++t) {
        const float* k_row = k_head + static_cast<size_t>(t) * head_dim;
        float dot = 0.0f;
        for (int dd = 0; dd < head_dim; ++dd) {
          dot += q_ptr[dd] * k_row[dd];
        }
        float w = expf(dot * inv_sqrt_d - max_score) * inv_sum_exp;
        acc += w * v_head[static_cast<size_t>(t) * head_dim + d];
      }
    }
    out_ptr[d] = acc;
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

  float* d_block_scores = nullptr;
  int* d_selected_blocks = nullptr;
  cudaMalloc(&d_block_scores, static_cast<size_t>(num_heads) * num_blocks * sizeof(float));
  cudaMalloc(&d_selected_blocks, static_cast<size_t>(num_heads) * k_sel * sizeof(int));

  dim3 grid_score(num_blocks, num_heads);
  compute_block_scores_kernel<<<grid_score, kBlockThreads>>>(
      Q, K, d_block_scores, num_heads, seq_len, head_dim, block_size, num_blocks);

  select_and_attend_kernel<<<num_heads, kBlockThreads>>>(
      Q, K, V, d_block_scores, d_selected_blocks, output,
      num_heads, seq_len, head_dim, block_size, num_blocks, k_sel);

  cudaFree(d_block_scores);
  cudaFree(d_selected_blocks);
}
