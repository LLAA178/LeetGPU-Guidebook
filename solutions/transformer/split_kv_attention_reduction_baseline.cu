#include <cuda_runtime.h>
#include <float.h>
#include <math.h>

namespace {

constexpr int kThreads = 256;

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, offset));
  }
  return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, offset);
  }
  return val;
}

__global__ void split_kv_reduce_baseline_kernel(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_lse,
    float* __restrict__ output,
    int num_splits,
    int num_heads,
    int head_dim) {
  const int h = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;

  __shared__ float s_w[256];
  __shared__ float s_warp[8];
  __shared__ float s_max;
  __shared__ float s_inv_sum;

  // Step 1: load LSE and find max across splits for this head
  float lse = (tid < num_splits) ? partial_lse[tid * num_heads + h] : -FLT_MAX;
  float wmax = warp_reduce_max(lse);
  if (lane == 0) s_warp[warp] = wmax;
  __syncthreads();

  if (warp == 0) {
    float val = (lane < 8) ? s_warp[lane] : -FLT_MAX;
    val = warp_reduce_max(val);
    if (lane == 0) s_max = val;
  }
  __syncthreads();

  // Step 2: compute unnormalized weights exp(lse - m_h) and sum
  float w = (tid < num_splits) ? expf(lse - s_max) : 0.0f;
  if (tid < num_splits) s_w[tid] = w;
  float wsum = warp_reduce_sum(w);
  if (lane == 0) s_warp[warp] = wsum;
  __syncthreads();

  if (warp == 0) {
    float val = (lane < 8) ? s_warp[lane] : 0.0f;
    val = warp_reduce_sum(val);
    if (lane == 0) s_inv_sum = 1.0f / val;
  }
  __syncthreads();

  // Step 3: weighted sum across splits for each d
  if (tid < head_dim) {
    const int stride = num_heads * head_dim;
    const float* base = partial_out + h * head_dim + tid;
    float acc = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
      acc = fmaf(s_w[s], base[s * stride], acc);
    }
    output[h * head_dim + tid] = acc * s_inv_sum;
  }
}

}  // namespace

extern "C" void solve(const float* partial_out, const float* partial_lse, float* output,
                      int num_splits, int num_heads, int head_dim) {
  if (num_splits <= 0 || num_heads <= 0 || head_dim <= 0) return;
  split_kv_reduce_baseline_kernel<<<num_heads, kThreads>>>(
      partial_out, partial_lse, output, num_splits, num_heads, head_dim);
}
