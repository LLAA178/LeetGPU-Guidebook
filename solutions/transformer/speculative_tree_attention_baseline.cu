#include <cuda_runtime.h>
#include <math.h>

namespace {

constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = 4;
constexpr int kMaxElemsPerThread = 8;  // supports D <= 256

__device__ __forceinline__ float warp_reduce_sum(float val) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, offset);
  }
  return val;
}

__global__ void speculative_tree_attention_baseline_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K_cache,
    const float* __restrict__ V_cache,
    const float* __restrict__ K_tree,
    const float* __restrict__ V_tree,
    const int* __restrict__ parents,
    float* __restrict__ output,
    int P,
    int T,
    int H,
    int D) {
  int warp_id = blockIdx.x * kWarpsPerBlock + (threadIdx.x / kWarpSize);
  int lane = threadIdx.x & (kWarpSize - 1);
  if (warp_id >= T * H) return;

  int t = warp_id / H;
  int h = warp_id % H;
  float scale = rsqrtf(static_cast<float>(D));

  float q_reg[kMaxElemsPerThread];
  float acc[kMaxElemsPerThread];
  int num_elems = (D + kWarpSize - 1) / kWarpSize;

  const float* q_ptr = Q + (static_cast<size_t>(t) * H + h) * D;
  for (int i = 0; i < num_elems; ++i) {
    int d = lane + i * kWarpSize;
    q_reg[i] = (d < D) ? q_ptr[d] : 0.0f;
    acc[i] = 0.0f;
  }

  float m = -INFINITY;
  float l = 0.0f;

  // 1. Attend to all P context tokens in K_cache / V_cache
  for (int p = 0; p < P; ++p) {
    const float* k_ptr = K_cache + (static_cast<size_t>(p) * H + h) * D;
    const float* v_ptr = V_cache + (static_cast<size_t>(p) * H + h) * D;

    float dot = 0.0f;
    for (int i = 0; i < num_elems; ++i) {
      int d = lane + i * kWarpSize;
      if (d < D) {
        dot += q_reg[i] * k_ptr[d];
      }
    }
    dot = warp_reduce_sum(dot) * scale;
    dot = __shfl_sync(0xffffffffu, dot, 0);

    float m_new = fmaxf(m, dot);
    float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
    float w = expf(dot - m_new);
    l = l * alpha + w;
    m = m_new;

    for (int i = 0; i < num_elems; ++i) {
      int d = lane + i * kWarpSize;
      if (d < D) {
        acc[i] = acc[i] * alpha + w * v_ptr[d];
      }
    }
  }

  // 2. Attend to node t and all its ancestors in K_tree / V_tree
  int cur = t;
  while (cur != -1) {
    const float* k_ptr = K_tree + (static_cast<size_t>(cur) * H + h) * D;
    const float* v_ptr = V_tree + (static_cast<size_t>(cur) * H + h) * D;

    float dot = 0.0f;
    for (int i = 0; i < num_elems; ++i) {
      int d = lane + i * kWarpSize;
      if (d < D) {
        dot += q_reg[i] * k_ptr[d];
      }
    }
    dot = warp_reduce_sum(dot) * scale;
    dot = __shfl_sync(0xffffffffu, dot, 0);

    float m_new = fmaxf(m, dot);
    float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
    float w = expf(dot - m_new);
    l = l * alpha + w;
    m = m_new;

    for (int i = 0; i < num_elems; ++i) {
      int d = lane + i * kWarpSize;
      if (d < D) {
        acc[i] = acc[i] * alpha + w * v_ptr[d];
      }
    }
    cur = parents[cur];
  }

  float inv_l = 1.0f / l;
  float* out_ptr = output + (static_cast<size_t>(t) * H + h) * D;
  for (int i = 0; i < num_elems; ++i) {
    int d = lane + i * kWarpSize;
    if (d < D) {
      out_ptr[d] = acc[i] * inv_l;
    }
  }
}

}  // namespace

extern "C" void solve(const float* Q,
                      const float* K_cache,
                      const float* V_cache,
                      const float* K_tree,
                      const float* V_tree,
                      const int* parents,
                      float* output,
                      int P,
                      int T,
                      int H,
                      int D) {
  int total_warps = T * H;
  int blocks = (total_warps + kWarpsPerBlock - 1) / kWarpsPerBlock;
  speculative_tree_attention_baseline_kernel<<<blocks, kWarpsPerBlock * kWarpSize>>>(
      Q, K_cache, V_cache, K_tree, V_tree, parents, output, P, T, H, D);
}
