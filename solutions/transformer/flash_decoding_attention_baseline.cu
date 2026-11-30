#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>

namespace {

constexpr int kBlockThreads = 256;
constexpr int kMaxD = 256;

__global__ void flash_decoding_baseline_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ output,
    int T,
    int S,
    int H,
    int D,
    float scale) {
  const int h = blockIdx.x;
  const int t = blockIdx.y;
  const int tid = threadIdx.x;

  if (h >= H || t >= T) return;

  __shared__ float s_q[kMaxD];
  __shared__ float s_reduce[kBlockThreads];

  const int q_offset = (t * H + h) * D;
  if (tid < D) {
    s_q[tid] = Q[q_offset + tid];
  }
  __syncthreads();

  float m = -FLT_MAX;
  float l = 0.0f;
  float acc = 0.0f;

  for (int s = 0; s < S; ++s) {
    const int kv_offset = (s * H + h) * D;
    float prod = 0.0f;
    if (tid < D) {
      prod = s_q[tid] * K[kv_offset + tid];
    }
    s_reduce[tid] = prod;
    __syncthreads();

    for (int stride = kBlockThreads / 2; stride > 0; stride >>= 1) {
      if (tid < stride) {
        s_reduce[tid] += s_reduce[tid + stride];
      }
      __syncthreads();
    }

    const float score = s_reduce[0] * scale;
    const float new_m = fmaxf(m, score);
    const float alpha = expf(m - new_m);
    const float p = expf(score - new_m);
    l = l * alpha + p;
    m = new_m;

    if (tid < D) {
      acc = acc * alpha + p * V[kv_offset + tid];
    }
    __syncthreads();
  }

  if (tid < D) {
    output[q_offset + tid] = acc / l;
  }
}

}  // namespace

extern "C" void solve(const float* Q, const float* K, const float* V, float* output, int T, int S,
                      int H, int D) {
  if (T <= 0 || S <= 0 || H <= 0 || D <= 0) return;
  const float scale = rsqrtf(static_cast<float>(D));
  const dim3 grid(H, T);
  flash_decoding_baseline_kernel<<<grid, kBlockThreads>>>(Q, K, V, output, T, S, H, D, scale);
}
