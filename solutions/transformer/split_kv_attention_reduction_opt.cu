#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr float kLog2E = 1.44269504088896340736f;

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

// Optimized kernel for head_dim % 4 == 0 and 16-byte aligned pointers.
// 1 block per head, 4 warps (128 threads):
// - Warp 0 computes normalized weights w[s] = exp2((lse[s] - m_h) * log2(e)) / sum in registers
//   with zero __syncthreads() during LSE reduction, then publishes s_w[0..num_splits-1].
// - All 4 warps split num_splits in parallel, each warp issuing coalesced 512-byte float4 loads
//   across 32 lanes (128 floats per tile), then reduce partial float4 accumulators in shared memory.
template <int kWarps>
__global__ void __launch_bounds__(kWarps * 32)
split_kv_reduce_vec4_kernel(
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
  const int d_vec_total = head_dim >> 2;

  __shared__ float s_w[256];
  __shared__ float4 s_acc[kWarps][32];

  // Step 1: Warp 0 computes normalized weights for all splits (num_splits <= 256)
  if (warp == 0) {
    float lse[8];
    float local_max = -FLT_MAX;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int s = lane + k * 32;
      const float v = (s < num_splits) ? __ldg(partial_lse + s * num_heads + h) : -FLT_MAX;
      lse[k] = v;
      local_max = fmaxf(local_max, v);
    }
    const float m_h = __shfl_sync(0xffffffffu, warp_reduce_max(local_max), 0);

    float w[8];
    float local_sum = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int s = lane + k * 32;
      const float wk = (s < num_splits) ? exp2f((lse[k] - m_h) * kLog2E) : 0.0f;
      w[k] = wk;
      local_sum += wk;
    }
    const float inv_sum = 1.0f / __shfl_sync(0xffffffffu, warp_reduce_sum(local_sum), 0);

#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int s = lane + k * 32;
      if (s < num_splits) {
        s_w[s] = w[k] * inv_sum;
      }
    }
  }
  __syncthreads();

  // Step 2: All kWarps warps accumulate float4 tiles in parallel across splits
  const float4* __restrict__ out4 = reinterpret_cast<const float4*>(partial_out);
  const int stride4 = num_heads * d_vec_total;

  for (int d_base = 0; d_base < d_vec_total; d_base += 32) {
    const int d_vec = d_base + lane;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (d_vec < d_vec_total) {
      const float4* base = out4 + h * d_vec_total + d_vec;
#pragma unroll 4
      for (int s = warp; s < num_splits; s += kWarps) {
        const float w = s_w[s];
        const float4 v = __ldg(base + s * stride4);
        acc.x = fmaf(w, v.x, acc.x);
        acc.y = fmaf(w, v.y, acc.y);
        acc.z = fmaf(w, v.z, acc.z);
        acc.w = fmaf(w, v.w, acc.w);
      }
    }
    s_acc[warp][lane] = acc;
    __syncthreads();

    if (warp == 0 && d_vec < d_vec_total) {
      float4 sum = s_acc[0][lane];
#pragma unroll
      for (int w_idx = 1; w_idx < kWarps; ++w_idx) {
        const float4 v = s_acc[w_idx][lane];
        sum.x += v.x;
        sum.y += v.y;
        sum.z += v.z;
        sum.w += v.w;
      }
      reinterpret_cast<float4*>(output)[h * d_vec_total + d_vec] = sum;
    }
    if (d_base + 32 < d_vec_total) __syncthreads();
  }
}

// Generic scalar fallback for head_dim % 4 != 0 or unaligned pointers.
__global__ void split_kv_reduce_scalar_kernel(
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

  if (warp == 0) {
    float lse[8];
    float local_max = -FLT_MAX;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int s = lane + k * 32;
      const float v = (s < num_splits) ? __ldg(partial_lse + s * num_heads + h) : -FLT_MAX;
      lse[k] = v;
      local_max = fmaxf(local_max, v);
    }
    const float m_h = __shfl_sync(0xffffffffu, warp_reduce_max(local_max), 0);

    float w[8];
    float local_sum = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int s = lane + k * 32;
      const float wk = (s < num_splits) ? exp2f((lse[k] - m_h) * kLog2E) : 0.0f;
      w[k] = wk;
      local_sum += wk;
    }
    const float inv_sum = 1.0f / __shfl_sync(0xffffffffu, warp_reduce_sum(local_sum), 0);

#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int s = lane + k * 32;
      if (s < num_splits) {
        s_w[s] = w[k] * inv_sum;
      }
    }
  }
  __syncthreads();

  if (tid < head_dim) {
    const int stride = num_heads * head_dim;
    const float* base = partial_out + h * head_dim + tid;
    float acc = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
      acc = fmaf(s_w[s], __ldg(base + s * stride), acc);
    }
    output[h * head_dim + tid] = acc;
  }
}

}  // namespace

extern "C" void solve(const float* partial_out, const float* partial_lse, float* output,
                      int num_splits, int num_heads, int head_dim) {
  if (num_splits <= 0 || num_heads <= 0 || head_dim <= 0) return;

  const bool aligned16 =
      ((reinterpret_cast<uintptr_t>(partial_out) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(output) & 15u) == 0u);

  if ((head_dim & 3) == 0 && aligned16) {
    constexpr int kWarps = 4;
    split_kv_reduce_vec4_kernel<kWarps><<<num_heads, kWarps * 32>>>(
        partial_out, partial_lse, output, num_splits, num_heads, head_dim);
  } else {
    split_kv_reduce_scalar_kernel<<<num_heads, 256>>>(
        partial_out, partial_lse, output, num_splits, num_heads, head_dim);
  }
}
