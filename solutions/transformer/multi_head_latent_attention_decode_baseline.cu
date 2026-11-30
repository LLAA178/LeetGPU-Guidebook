#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>

namespace {

constexpr int kThreads = 256;

struct Workspace {
  float* buf = nullptr;
  size_t cap = 0;
};

float* get_workspace(size_t floats_needed) {
  static Workspace ws;
  if (floats_needed > ws.cap) {
    if (ws.buf != nullptr) {
      cudaFree(ws.buf);
    }
    cudaMalloc(&ws.buf, floats_needed * sizeof(float));
    ws.cap = floats_needed;
  }
  return ws.buf;
}

__global__ void absorb_q_kernel(const float* __restrict__ q,
                                const float* __restrict__ W_UK,
                                float* __restrict__ q_abs,
                                int num_heads,
                                int kv_lora_rank,
                                int head_dim,
                                int rope_dim) {
  int h = blockIdx.y;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int d_kv = kv_lora_rank + rope_dim;
  if (h >= num_heads || idx >= d_kv) return;

  const float* q_h = q + (size_t)h * (head_dim + rope_dim);
  if (idx < kv_lora_rank) {
    const float* w_h = W_UK + (size_t)h * head_dim * kv_lora_rank;
    float sum = 0.0f;
    for (int d = 0; d < head_dim; ++d) {
      sum += q_h[d] * w_h[(size_t)d * kv_lora_rank + idx];
    }
    q_abs[(size_t)h * d_kv + idx] = sum;
  } else {
    q_abs[(size_t)h * d_kv + idx] = q_h[head_dim + (idx - kv_lora_rank)];
  }
}

__global__ void scores_kernel(const float* __restrict__ q_abs,
                              const float* __restrict__ kv_cache,
                              float* __restrict__ scores,
                              int num_heads,
                              int seq_len,
                              int d_kv,
                              float scale) {
  int h = blockIdx.y;
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= num_heads || t >= seq_len) return;

  const float* q_h = q_abs + (size_t)h * d_kv;
  const float* kv_t = kv_cache + (size_t)t * d_kv;
  float dot = 0.0f;
  for (int k = 0; k < d_kv; ++k) {
    dot += q_h[k] * kv_t[k];
  }
  scores[(size_t)h * seq_len + t] = dot * scale;
}

__global__ void softmax_kernel(float* __restrict__ scores, int num_heads, int seq_len) {
  int h = blockIdx.x;
  if (h >= num_heads) return;

  float* row = scores + (size_t)h * seq_len;
  __shared__ float sdata[kThreads];

  float local_max = -INFINITY;
  for (int t = threadIdx.x; t < seq_len; t += blockDim.x) {
    float v = row[t];
    if (v > local_max) local_max = v;
  }
  sdata[threadIdx.x] = local_max;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride && sdata[threadIdx.x + stride] > sdata[threadIdx.x]) {
      sdata[threadIdx.x] = sdata[threadIdx.x + stride];
    }
    __syncthreads();
  }
  float max_val = sdata[0];

  float local_sum = 0.0f;
  for (int t = threadIdx.x; t < seq_len; t += blockDim.x) {
    float e = expf(row[t] - max_val);
    row[t] = e;
    local_sum += e;
  }
  sdata[threadIdx.x] = local_sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      sdata[threadIdx.x] += sdata[threadIdx.x + stride];
    }
    __syncthreads();
  }
  float inv_sum = 1.0f / sdata[0];

  for (int t = threadIdx.x; t < seq_len; t += blockDim.x) {
    row[t] *= inv_sum;
  }
}

__global__ void weighted_sum_kernel(const float* __restrict__ scores,
                                    const float* __restrict__ kv_cache,
                                    float* __restrict__ latent_out,
                                    int num_heads,
                                    int seq_len,
                                    int kv_lora_rank,
                                    int d_kv) {
  int h = blockIdx.y;
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= num_heads || r >= kv_lora_rank) return;

  const float* a_h = scores + (size_t)h * seq_len;
  float sum = 0.0f;
  for (int t = 0; t < seq_len; ++t) {
    sum += a_h[t] * kv_cache[(size_t)t * d_kv + r];
  }
  latent_out[(size_t)h * kv_lora_rank + r] = sum;
}

__global__ void project_uv_kernel(const float* __restrict__ latent_out,
                                  const float* __restrict__ W_UV,
                                  float* __restrict__ output,
                                  int num_heads,
                                  int kv_lora_rank,
                                  int head_dim) {
  int h = blockIdx.y;
  int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= num_heads || d >= head_dim) return;

  const float* l_h = latent_out + (size_t)h * kv_lora_rank;
  const float* w_h = W_UV + (size_t)h * kv_lora_rank * head_dim;
  float sum = 0.0f;
  for (int r = 0; r < kv_lora_rank; ++r) {
    sum += l_h[r] * w_h[(size_t)r * head_dim + d];
  }
  output[(size_t)h * head_dim + d] = sum;
}

}  // namespace

extern "C" void solve(const float* q,
                      const float* kv_cache,
                      const float* W_UK,
                      const float* W_UV,
                      float* output,
                      int num_heads,
                      int seq_len,
                      int kv_lora_rank,
                      int head_dim,
                      int rope_dim) {
  int d_kv = kv_lora_rank + rope_dim;
  size_t q_abs_elems = (size_t)num_heads * d_kv;
  size_t scores_elems = (size_t)num_heads * seq_len;
  size_t latent_elems = (size_t)num_heads * kv_lora_rank;

  float* ws = get_workspace(q_abs_elems + scores_elems + latent_elems);
  float* q_abs = ws;
  float* scores = q_abs + q_abs_elems;
  float* latent_out = scores + scores_elems;

  float scale = 1.0f / sqrtf((float)(head_dim + rope_dim));

  dim3 grid_q((d_kv + kThreads - 1) / kThreads, num_heads);
  absorb_q_kernel<<<grid_q, kThreads>>>(
      q, W_UK, q_abs, num_heads, kv_lora_rank, head_dim, rope_dim);

  dim3 grid_s((seq_len + kThreads - 1) / kThreads, num_heads);
  scores_kernel<<<grid_s, kThreads>>>(q_abs, kv_cache, scores, num_heads, seq_len, d_kv, scale);

  softmax_kernel<<<num_heads, kThreads>>>(scores, num_heads, seq_len);

  dim3 grid_l((kv_lora_rank + kThreads - 1) / kThreads, num_heads);
  weighted_sum_kernel<<<grid_l, kThreads>>>(
      scores, kv_cache, latent_out, num_heads, seq_len, kv_lora_rank, d_kv);

  dim3 grid_o((head_dim + kThreads - 1) / kThreads, num_heads);
  project_uv_kernel<<<grid_o, kThreads>>>(
      latent_out, W_UV, output, num_heads, kv_lora_rank, head_dim);
}
