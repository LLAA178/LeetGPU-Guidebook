#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace {

constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = 8;
constexpr int kBlockThreads = kWarpsPerBlock * kWarpSize;
constexpr int kMaxSplits = 64;
constexpr float kLog2E = 1.4426950408889634f;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
  }
  return v;
}

// Fast path: D == 128, 16-byte aligned float4 loads.
// Each warp (32 lanes) owns 1 float4 per lane = 128 floats = full head_dim.
__global__ void flash_decode_split_d128_f4_kernel(
    const float4* __restrict__ Q4,
    const float4* __restrict__ K4,
    const float4* __restrict__ V4,
    float4* __restrict__ partial_out4,
    float* __restrict__ partial_lse,
    float4* __restrict__ output4,
    int T,
    int S,
    int H,
    int num_splits,
    float scale_log2e) {
  constexpr int kD4 = 32;
  const int split_id = blockIdx.x;
  const int h = blockIdx.y;
  const int t = blockIdx.z;

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  const int chunk = (S + num_splits - 1) / num_splits;
  const int s_start = split_id * chunk;
  const int s_end = min(s_start + chunk, S);

  const int q_idx = (t * H + h) * kD4 + lane;
  float4 q4 = __ldg(Q4 + q_idx);
  q4.x *= scale_log2e;
  q4.y *= scale_log2e;
  q4.z *= scale_log2e;
  q4.w *= scale_log2e;

  float m = -FLT_MAX;
  float l = 0.0f;
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  const size_t kv_stride4 = static_cast<size_t>(H) * kD4;
  const size_t head_offset4 = static_cast<size_t>(h) * kD4 + lane;

  for (int s = s_start + warp_id; s < s_end; s += kWarpsPerBlock) {
    const size_t idx4 = static_cast<size_t>(s) * kv_stride4 + head_offset4;
    const float4 k4 = __ldg(K4 + idx4);
    const float4 v4 = __ldg(V4 + idx4);

    float dot = q4.x * k4.x + q4.y * k4.y + q4.z * k4.z + q4.w * k4.w;
    dot = warp_sum(dot);

    const float new_m = fmaxf(m, dot);
    const float alpha = exp2f(m - new_m);
    const float p = exp2f(dot - new_m);
    l = l * alpha + p;
    m = new_m;

    acc.x = acc.x * alpha + p * v4.x;
    acc.y = acc.y * alpha + p * v4.y;
    acc.z = acc.z * alpha + p * v4.z;
    acc.w = acc.w * alpha + p * v4.w;
  }

  __shared__ float s_m[kWarpsPerBlock];
  __shared__ float s_l[kWarpsPerBlock];
  __shared__ float4 s_acc[kWarpsPerBlock][kD4];

  if (lane == 0) {
    s_m[warp_id] = m;
    s_l[warp_id] = l;
  }
  s_acc[warp_id][lane] = acc;
  __syncthreads();

  if (warp_id == 0) {
    float block_m = -FLT_MAX;
#pragma unroll
    for (int w = 0; w < kWarpsPerBlock; ++w) {
      if (s_l[w] > 0.0f) {
        block_m = fmaxf(block_m, s_m[w]);
      }
    }

    float block_l = 0.0f;
    float4 block_acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int w = 0; w < kWarpsPerBlock; ++w) {
      const float lw = s_l[w];
      if (lw > 0.0f) {
        const float sw = exp2f(s_m[w] - block_m);
        block_l += lw * sw;
        const float4 aw = s_acc[w][lane];
        block_acc.x += aw.x * sw;
        block_acc.y += aw.y * sw;
        block_acc.z += aw.z * sw;
        block_acc.w += aw.w * sw;
      }
    }

    const float inv_l = (block_l > 0.0f) ? (1.0f / block_l) : 0.0f;
    block_acc.x *= inv_l;
    block_acc.y *= inv_l;
    block_acc.z *= inv_l;
    block_acc.w *= inv_l;

    if (num_splits == 1) {
      output4[q_idx] = block_acc;
    } else {
      const int th = t * H + h;
      const size_t p_idx4 = (static_cast<size_t>(th) * num_splits + split_id) * kD4 + lane;
      partial_out4[p_idx4] = block_acc;
      if (lane == 0) {
        partial_lse[th * num_splits + split_id] =
            (block_l > 0.0f) ? (block_m + log2f(block_l)) : -FLT_MAX;
      }
    }
  }
}

// General scalar path for any 1 <= D <= 256 (or unaligned pointers).
__global__ void flash_decode_split_scalar_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ partial_out,
    float* __restrict__ partial_lse,
    float* __restrict__ output,
    int T,
    int S,
    int H,
    int D,
    int num_splits,
    float scale_log2e) {
  constexpr int kMaxRegs = 8;  // ceil(256 / 32) == 8
  const int split_id = blockIdx.x;
  const int h = blockIdx.y;
  const int t = blockIdx.z;

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  const int chunk = (S + num_splits - 1) / num_splits;
  const int s_start = split_id * chunk;
  const int s_end = min(s_start + chunk, S);

  const int q_base = (t * H + h) * D;
  float q_reg[kMaxRegs];
  float acc[kMaxRegs];
#pragma unroll
  for (int i = 0; i < kMaxRegs; ++i) {
    const int d = lane + i * kWarpSize;
    q_reg[i] = (d < D) ? (__ldg(Q + q_base + d) * scale_log2e) : 0.0f;
    acc[i] = 0.0f;
  }

  float m = -FLT_MAX;
  float l = 0.0f;

  const size_t kv_stride = static_cast<size_t>(H) * D;
  const size_t head_offset = static_cast<size_t>(h) * D;

  for (int s = s_start + warp_id; s < s_end; s += kWarpsPerBlock) {
    const size_t row_base = static_cast<size_t>(s) * kv_stride + head_offset;
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < kMaxRegs; ++i) {
      const int d = lane + i * kWarpSize;
      if (d < D) {
        dot += q_reg[i] * __ldg(K + row_base + d);
      }
    }
    dot = warp_sum(dot);

    const float new_m = fmaxf(m, dot);
    const float alpha = exp2f(m - new_m);
    const float p = exp2f(dot - new_m);
    l = l * alpha + p;
    m = new_m;

#pragma unroll
    for (int i = 0; i < kMaxRegs; ++i) {
      const int d = lane + i * kWarpSize;
      if (d < D) {
        acc[i] = acc[i] * alpha + p * __ldg(V + row_base + d);
      }
    }
  }

  __shared__ float s_m[kWarpsPerBlock];
  __shared__ float s_l[kWarpsPerBlock];
  __shared__ float s_acc[kWarpsPerBlock][256];

  if (lane == 0) {
    s_m[warp_id] = m;
    s_l[warp_id] = l;
  }
#pragma unroll
  for (int i = 0; i < kMaxRegs; ++i) {
    const int d = lane + i * kWarpSize;
    if (d < D) {
      s_acc[warp_id][d] = acc[i];
    }
  }
  __syncthreads();

  if (warp_id == 0) {
    float block_m = -FLT_MAX;
#pragma unroll
    for (int w = 0; w < kWarpsPerBlock; ++w) {
      if (s_l[w] > 0.0f) {
        block_m = fmaxf(block_m, s_m[w]);
      }
    }

    float block_l = 0.0f;
    float sw_arr[kWarpsPerBlock];
#pragma unroll
    for (int w = 0; w < kWarpsPerBlock; ++w) {
      const float lw = s_l[w];
      const float sw = (lw > 0.0f) ? exp2f(s_m[w] - block_m) : 0.0f;
      sw_arr[w] = sw;
      block_l += lw * sw;
    }

    const float inv_l = (block_l > 0.0f) ? (1.0f / block_l) : 0.0f;
    const int th = t * H + h;

#pragma unroll
    for (int i = 0; i < kMaxRegs; ++i) {
      const int d = lane + i * kWarpSize;
      if (d < D) {
        float sum_v = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarpsPerBlock; ++w) {
          sum_v += s_acc[w][d] * sw_arr[w];
        }
        const float out_v = sum_v * inv_l;
        if (num_splits == 1) {
          output[q_base + d] = out_v;
        } else {
          partial_out[(static_cast<size_t>(th) * num_splits + split_id) * D + d] = out_v;
        }
      }
    }

    if (num_splits > 1 && lane == 0) {
      partial_lse[th * num_splits + split_id] =
          (block_l > 0.0f) ? (block_m + log2f(block_l)) : -FLT_MAX;
    }
  }
}

// Stage 2: Combine partial outputs via Log-Sum-Exp reduction (float4 fast path for D == 128).
__global__ void flash_decode_combine_d128_f4_kernel(
    const float4* __restrict__ partial_out4,
    const float* __restrict__ partial_lse,
    float4* __restrict__ output4,
    int H,
    int num_splits) {
  constexpr int kD4 = 32;
  const int h = blockIdx.x;
  const int t = blockIdx.y;
  const int th = t * H + h;
  const int lane = threadIdx.x;

  __shared__ float s_w[kMaxSplits];

  float max_lse = -FLT_MAX;
  for (int sp = lane; sp < num_splits; sp += kWarpSize) {
    max_lse = fmaxf(max_lse, partial_lse[th * num_splits + sp]);
  }
  max_lse = warp_max(max_lse);

  float sum_w = 0.0f;
  for (int sp = lane; sp < num_splits; sp += kWarpSize) {
    const float lse = partial_lse[th * num_splits + sp];
    const float w = (lse > -FLT_MAX * 0.5f) ? exp2f(lse - max_lse) : 0.0f;
    s_w[sp] = w;
    sum_w += w;
  }
  sum_w = warp_sum(sum_w);
  const float inv_sum = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
  for (int sp = lane; sp < num_splits; sp += kWarpSize) {
    s_w[sp] *= inv_sum;
  }
  __syncwarp();

  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  const size_t base4 = static_cast<size_t>(th) * num_splits * kD4 + lane;
  for (int sp = 0; sp < num_splits; ++sp) {
    const float w = s_w[sp];
    const float4 v4 = __ldg(partial_out4 + base4 + static_cast<size_t>(sp) * kD4);
    acc.x += w * v4.x;
    acc.y += w * v4.y;
    acc.z += w * v4.z;
    acc.w += w * v4.w;
  }
  output4[static_cast<size_t>(th) * kD4 + lane] = acc;
}

// Stage 2: General scalar combine for any 1 <= D <= 256.
__global__ void flash_decode_combine_scalar_kernel(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_lse,
    float* __restrict__ output,
    int H,
    int D,
    int num_splits) {
  const int h = blockIdx.x;
  const int t = blockIdx.y;
  const int th = t * H + h;
  const int tid = threadIdx.x;

  __shared__ float s_w[kMaxSplits];

  if (tid < kWarpSize) {
    float max_lse = -FLT_MAX;
    for (int sp = tid; sp < num_splits; sp += kWarpSize) {
      max_lse = fmaxf(max_lse, partial_lse[th * num_splits + sp]);
    }
    max_lse = warp_max(max_lse);

    float sum_w = 0.0f;
    for (int sp = tid; sp < num_splits; sp += kWarpSize) {
      const float lse = partial_lse[th * num_splits + sp];
      const float w = (lse > -FLT_MAX * 0.5f) ? exp2f(lse - max_lse) : 0.0f;
      s_w[sp] = w;
      sum_w += w;
    }
    sum_w = warp_sum(sum_w);
    const float inv_sum = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
    for (int sp = tid; sp < num_splits; sp += kWarpSize) {
      s_w[sp] *= inv_sum;
    }
  }
  __syncthreads();

  if (tid < D) {
    float acc = 0.0f;
    const size_t base = static_cast<size_t>(th) * num_splits * D + tid;
    for (int sp = 0; sp < num_splits; ++sp) {
      acc += s_w[sp] * partial_out[base + static_cast<size_t>(sp) * D];
    }
    output[static_cast<size_t>(th) * D + tid] = acc;
  }
}

struct Workspace {
  float* partial_out = nullptr;
  float* partial_lse = nullptr;
  size_t out_cap = 0;
  size_t lse_cap = 0;

  void ensure(size_t out_elems, size_t lse_elems) {
    if (out_elems > out_cap) {
      if (partial_out) cudaFree(partial_out);
      cudaMalloc(&partial_out, out_elems * sizeof(float));
      out_cap = out_elems;
    }
    if (lse_elems > lse_cap) {
      if (partial_lse) cudaFree(partial_lse);
      cudaMalloc(&partial_lse, lse_elems * sizeof(float));
      lse_cap = lse_elems;
    }
  }
};

Workspace& get_workspace() {
  static Workspace ws;
  return ws;
}

inline bool is_aligned16(const void* ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

}  // namespace

extern "C" void solve(const float* Q, const float* K, const float* V, float* output, int T, int S,
                      int H, int D) {
  if (T <= 0 || S <= 0 || H <= 0 || D <= 0) return;

  const float scale_log2e = rsqrtf(static_cast<float>(D)) * kLog2E;

  // Choose num_splits to saturate GPU SMs while keeping each split substantial.
  constexpr int kMinChunk = 256;
  int num_splits = (S + kMinChunk - 1) / kMinChunk;
  if (num_splits < 1) num_splits = 1;
  if (num_splits > kMaxSplits) num_splits = kMaxSplits;
  // Cap total blocks when T*H is already large so partial buffer stays small.
  const int th_total = T * H;
  if (th_total >= 128 && num_splits > 16) {
    num_splits = 16;
  } else if (th_total >= 32 && num_splits > 32) {
    num_splits = 32;
  }

  float* partial_out = nullptr;
  float* partial_lse = nullptr;
  if (num_splits > 1) {
    Workspace& ws = get_workspace();
    const size_t out_elems = static_cast<size_t>(th_total) * num_splits * D;
    const size_t lse_elems = static_cast<size_t>(th_total) * num_splits;
    ws.ensure(out_elems, lse_elems);
    partial_out = ws.partial_out;
    partial_lse = ws.partial_lse;
  }

  const dim3 split_grid(num_splits, H, T);
  const dim3 combine_grid(H, T);

  const bool use_d128_f4 =
      (D == 128) && is_aligned16(Q) && is_aligned16(K) && is_aligned16(V) && is_aligned16(output);

  if (use_d128_f4) {
    flash_decode_split_d128_f4_kernel<<<split_grid, kBlockThreads>>>(
        reinterpret_cast<const float4*>(Q),
        reinterpret_cast<const float4*>(K),
        reinterpret_cast<const float4*>(V),
        reinterpret_cast<float4*>(partial_out),
        partial_lse,
        reinterpret_cast<float4*>(output),
        T,
        S,
        H,
        num_splits,
        scale_log2e);
    if (num_splits > 1) {
      flash_decode_combine_d128_f4_kernel<<<combine_grid, kWarpSize>>>(
          reinterpret_cast<const float4*>(partial_out),
          partial_lse,
          reinterpret_cast<float4*>(output),
          H,
          num_splits);
    }
  } else {
    flash_decode_split_scalar_kernel<<<split_grid, kBlockThreads>>>(
        Q, K, V, partial_out, partial_lse, output, T, S, H, D, num_splits, scale_log2e);
    if (num_splits > 1) {
      flash_decode_combine_scalar_kernel<<<combine_grid, 256>>>(
          partial_out, partial_lse, output, H, D, num_splits);
    }
  }
}
