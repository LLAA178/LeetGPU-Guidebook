#include <cuda_runtime.h>

namespace {

constexpr int kBlockThreads = 128;

__global__ void kimi_delta_attention_baseline_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    float* __restrict__ output,
    int seq_len,
    int d) {
  const int b = blockIdx.y;
  const int j = blockIdx.x;
  const int tid = threadIdx.x;
  if (j >= d) return;

  __shared__ float smem[kBlockThreads];

  float s = 0.0f;
  const int batch_seq_base = b * seq_len;

  for (int t = 0; t < seq_len; ++t) {
    const int row_offset = (batch_seq_base + t) * d;
    const float a_val = (tid < d) ? alpha[row_offset + tid] : 0.0f;
    const float k_val = (tid < d) ? K[row_offset + tid] : 0.0f;
    const float q_val = (tid < d) ? Q[row_offset + tid] : 0.0f;

    s *= a_val;

    smem[tid] = k_val * s;
    __syncthreads();
    for (int stride = kBlockThreads / 2; stride > 0; stride >>= 1) {
      if (tid < stride) {
        smem[tid] += smem[tid + stride];
      }
      __syncthreads();
    }
    const float kS = smem[0];
    __syncthreads();

    const float delta = beta[batch_seq_base + t] * (V[row_offset + j] - kS);
    if (tid < d) {
      s += k_val * delta;
    }

    smem[tid] = q_val * s;
    __syncthreads();
    for (int stride = kBlockThreads / 2; stride > 0; stride >>= 1) {
      if (tid < stride) {
        smem[tid] += smem[tid + stride];
      }
      __syncthreads();
    }

    if (tid == 0) {
      output[row_offset + j] = smem[0];
    }
    __syncthreads();
  }
}

}  // namespace

extern "C" void solve(const float* Q, const float* K, const float* V, const float* alpha,
                      const float* beta, float* output, int batch, int seq_len, int d) {
  if (batch <= 0 || seq_len <= 0 || d <= 0) return;
  dim3 grid(d, batch);
  dim3 block(kBlockThreads);
  kimi_delta_attention_baseline_kernel<<<grid, block>>>(
      Q, K, V, alpha, beta, output, seq_len, d);
}
