#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kWarpSize = 32;
constexpr int kBM = 64;
constexpr int kWarpsPerBlock = 4;
constexpr int kBlockThreads = kWarpsPerBlock * kWarpSize;  // 128
constexpr int kMaxElemsPerThread = 8;  // supports D <= 256
constexpr float kLog2E = 1.44269504088896340736f;
constexpr float kLn2 = 0.69314718055994530942f;

__device__ __forceinline__ float warp_reduce_sum(float val) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, offset);
  }
  return val;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
constexpr int kBN = 32;

__device__ __forceinline__ float quad_reduce_max(float val) {
  val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, 1));
  val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, 2));
  return val;
}

__device__ __forceinline__ float quad_reduce_sum(float val) {
  val += __shfl_xor_sync(0xffffffffu, val, 1);
  val += __shfl_xor_sync(0xffffffffu, val, 2);
  return val;
}

__device__ __forceinline__ uint32_t pack_half2_bits(__half a, __half b) {
  __half2 h2 = __halves2half2(a, b);
  return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ void split_fp32_to_fp16_pair(float x, __half& hi, __half& lo) {
  hi = __float2half_rn(x);
  lo = __float2half_rn(x - __half2float(hi));
}

// XOR swizzle for 128-half rows: XOR bits [3..5] of half-col with (row & 7)
// Preserves 4-half (float4 -> 4 half) contiguity and eliminates bank conflicts.
__device__ __forceinline__ int swizzle_half_col(int row, int col) {
  return col ^ ((row & 7) << 3);
}

__device__ __forceinline__ void mma_m16n8k8_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t b0,
    float c0, float c1, float c2, float c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(b0),
        "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}
#endif

// General SIMT Split-KV context attention kernel (works for all P, T, H, D and all arches)
__global__ void split_kv_context_simt_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K_cache,
    const float* __restrict__ V_cache,
    float* __restrict__ partial_O,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int P,
    int T,
    int H,
    int D,
    int num_splits) {
  int split = blockIdx.x;
  int h = blockIdx.y;
  int t_base = blockIdx.z * kWarpsPerBlock;
  int warp_id = threadIdx.x / kWarpSize;
  int lane = threadIdx.x & (kWarpSize - 1);
  int t = t_base + warp_id;
  if (t >= T) return;

  int chunk = (P + num_splits - 1) / num_splits;
  int p_start = split * chunk;
  int p_end = min(P, p_start + chunk);

  float scale_log2 = rsqrtf(static_cast<float>(D)) * kLog2E;
  int num_elems = (D + kWarpSize - 1) / kWarpSize;

  float q_reg[kMaxElemsPerThread];
  float acc[kMaxElemsPerThread];
  const float* q_ptr = Q + (static_cast<size_t>(t) * H + h) * D;
  for (int i = 0; i < num_elems; ++i) {
    int d = lane + i * kWarpSize;
    q_reg[i] = (d < D) ? q_ptr[d] * scale_log2 : 0.0f;
    acc[i] = 0.0f;
  }

  float m = -INFINITY;
  float l = 0.0f;

  for (int p = p_start; p < p_end; ++p) {
    const float* k_ptr = K_cache + (static_cast<size_t>(p) * H + h) * D;
    const float* v_ptr = V_cache + (static_cast<size_t>(p) * H + h) * D;

    float dot = 0.0f;
    for (int i = 0; i < num_elems; ++i) {
      int d = lane + i * kWarpSize;
      if (d < D) {
        dot += q_reg[i] * k_ptr[d];
      }
    }
    dot = warp_reduce_sum(dot);
    dot = __shfl_sync(0xffffffffu, dot, 0);

    float m_new = fmaxf(m, dot);
    float alpha = (m == -INFINITY) ? 0.0f : exp2f(m - m_new);
    float w = exp2f(dot - m_new);
    l = l * alpha + w;
    m = m_new;

    for (int i = 0; i < num_elems; ++i) {
      int d = lane + i * kWarpSize;
      if (d < D) {
        acc[i] = acc[i] * alpha + w * v_ptr[d];
      }
    }
  }

  size_t slot = (static_cast<size_t>(split) * T + t) * H + h;
  if (lane == 0) {
    partial_m[slot] = (m == -INFINITY) ? -INFINITY : (m * kLn2);
    partial_l[slot] = l;
  }
  float* out_ptr = partial_O + slot * D;
  for (int i = 0; i < num_elems; ++i) {
    int d = lane + i * kWarpSize;
    if (d < D) {
      out_ptr[d] = acc[i];
    }
  }
}

// SM 7.5 Tensor Core 3-MMA Split-KV context attention kernel for D == 128
// Processes BM=64 queries per CTA so K_cache and V_cache are read ONCE for T<=64.
__global__ void __launch_bounds__(kBlockThreads, 1)
split_kv_context_tc128_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K_cache,
    const float* __restrict__ V_cache,
    float* __restrict__ partial_O,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int P,
    int T,
    int H,
    int num_splits) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  constexpr int kD = 128;
  int split = blockIdx.x;
  int h = blockIdx.y;
  int t_block = blockIdx.z * kBM;

  int tid = threadIdx.x;
  int warp_id = tid / kWarpSize;
  int lane = tid & (kWarpSize - 1);
  int g = lane >> 2;  // 0..7
  int t4 = lane & 3;  // 0..3

  int chunk = (P + num_splits - 1) / num_splits;
  int p_start = split * chunk;
  int p_end = min(P, p_start + chunk);

  // 48 KB shared memory: Q_hi (16KB) + Q_lo (16KB) + KV_hi (8KB) + KV_lo (8KB)
  __shared__ __half s_q_hi[kBM][kD];
  __shared__ __half s_q_lo[kBM][kD];
  __shared__ __half s_kv_hi[kBN][kD];
  __shared__ __half s_kv_lo[kBN][kD];

  float scale_log2 = rsqrtf(static_cast<float>(kD)) * kLog2E;

  // Load Q[t_block .. t_block+63, h, 0..127] with float4 and split into FP16 hi/lo
  // 64 * 32 = 2048 float4s, 128 threads -> 16 float4s per thread
  #pragma unroll
  for (int idx = tid; idx < kBM * (kD / 4); idx += kBlockThreads) {
    int r = idx >> 5;           // 0..63
    int c = (idx & 31) << 2;    // 0, 4, ..., 124
    int t_idx = t_block + r;
    float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (t_idx < T) {
      qv = *reinterpret_cast<const float4*>(
          Q + (static_cast<size_t>(t_idx) * H + h) * kD + c);
      qv.x *= scale_log2;
      qv.y *= scale_log2;
      qv.z *= scale_log2;
      qv.w *= scale_log2;
    }
    __half h0, l0, h1, l1, h2, l2, h3, l3;
    split_fp32_to_fp16_pair(qv.x, h0, l0);
    split_fp32_to_fp16_pair(qv.y, h1, l1);
    split_fp32_to_fp16_pair(qv.z, h2, l2);
    split_fp32_to_fp16_pair(qv.w, h3, l3);
    int sc = swizzle_half_col(r, c);
    *reinterpret_cast<uint32_t*>(&s_q_hi[r][sc]) = pack_half2_bits(h0, h1);
    *reinterpret_cast<uint32_t*>(&s_q_hi[r][sc + 2]) = pack_half2_bits(h2, h3);
    *reinterpret_cast<uint32_t*>(&s_q_lo[r][sc]) = pack_half2_bits(l0, l1);
    *reinterpret_cast<uint32_t*>(&s_q_lo[r][sc + 2]) = pack_half2_bits(l2, l3);
  }
  __syncthreads();

  // Accumulators for 16 x 128 output tile per warp (16 tiles of m16n8)
  float o[16][4];
  #pragma unroll
  for (int dt = 0; dt < 16; ++dt) {
    o[dt][0] = 0.0f;
    o[dt][1] = 0.0f;
    o[dt][2] = 0.0f;
    o[dt][3] = 0.0f;
  }
  float m0 = -INFINITY, m1 = -INFINITY;
  float l0 = 0.0f, l1 = 0.0f;

  int q_row0 = warp_id * 16 + g;
  int q_row1 = q_row0 + 8;

  for (int p_base = p_start; p_base < p_end; p_base += kBN) {
    int valid_n = min(kBN, p_end - p_base);

    // 1. Load K_cache[p_base .. p_base+31, h, 0..127] into s_kv_hi / s_kv_lo
    #pragma unroll
    for (int idx = tid; idx < kBN * (kD / 4); idx += kBlockThreads) {
      int r = idx >> 5;
      int c = (idx & 31) << 2;
      float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (r < valid_n) {
        kv = *reinterpret_cast<const float4*>(
            K_cache + (static_cast<size_t>(p_base + r) * H + h) * kD + c);
      }
      __half h0, lo0, h1, lo1, h2, lo2, h3, lo3;
      split_fp32_to_fp16_pair(kv.x, h0, lo0);
      split_fp32_to_fp16_pair(kv.y, h1, lo1);
      split_fp32_to_fp16_pair(kv.z, h2, lo2);
      split_fp32_to_fp16_pair(kv.w, h3, lo3);
      int sc = swizzle_half_col(r, c);
      *reinterpret_cast<uint32_t*>(&s_kv_hi[r][sc]) = pack_half2_bits(h0, h1);
      *reinterpret_cast<uint32_t*>(&s_kv_hi[r][sc + 2]) = pack_half2_bits(h2, h3);
      *reinterpret_cast<uint32_t*>(&s_kv_lo[r][sc]) = pack_half2_bits(lo0, lo1);
      *reinterpret_cast<uint32_t*>(&s_kv_lo[r][sc + 2]) = pack_half2_bits(lo2, lo3);
    }
    __syncthreads();

    // 2. Compute S = Q @ K^T (16 x 32 per warp = 4 tiles of m16n8) via 3-MMA
    float s[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      s[j][0] = 0.0f;
      s[j][1] = 0.0f;
      s[j][2] = 0.0f;
      s[j][3] = 0.0f;
    }

    #pragma unroll
    for (int k = 0; k < kD; k += 8) {
      int c_off = k + 2 * t4;
      int sc_q0 = swizzle_half_col(q_row0, c_off);
      int sc_q1 = swizzle_half_col(q_row1, c_off);
      uint32_t qa_hi0 = *reinterpret_cast<const uint32_t*>(&s_q_hi[q_row0][sc_q0]);
      uint32_t qa_hi1 = *reinterpret_cast<const uint32_t*>(&s_q_hi[q_row1][sc_q1]);
      uint32_t qa_lo0 = *reinterpret_cast<const uint32_t*>(&s_q_lo[q_row0][sc_q0]);
      uint32_t qa_lo1 = *reinterpret_cast<const uint32_t*>(&s_q_lo[q_row1][sc_q1]);

      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        int k_row = j * 8 + g;
        int sc_k = swizzle_half_col(k_row, c_off);
        uint32_t kb_hi = *reinterpret_cast<const uint32_t*>(&s_kv_hi[k_row][sc_k]);
        uint32_t kb_lo = *reinterpret_cast<const uint32_t*>(&s_kv_lo[k_row][sc_k]);

        mma_m16n8k8_f32_f16(s[j][0], s[j][1], s[j][2], s[j][3],
                            qa_hi0, qa_hi1, kb_hi,
                            s[j][0], s[j][1], s[j][2], s[j][3]);
        mma_m16n8k8_f32_f16(s[j][0], s[j][1], s[j][2], s[j][3],
                            qa_hi0, qa_hi1, kb_lo,
                            s[j][0], s[j][1], s[j][2], s[j][3]);
        mma_m16n8k8_f32_f16(s[j][0], s[j][1], s[j][2], s[j][3],
                            qa_lo0, qa_lo1, kb_hi,
                            s[j][0], s[j][1], s[j][2], s[j][3]);
      }
    }
    __syncthreads();

    // 3. Load V_cache[p_base .. p_base+31, h, 0..127] into s_kv_hi / s_kv_lo
    #pragma unroll
    for (int idx = tid; idx < kBN * (kD / 4); idx += kBlockThreads) {
      int r = idx >> 5;
      int c = (idx & 31) << 2;
      float4 vv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (r < valid_n) {
        vv = *reinterpret_cast<const float4*>(
            V_cache + (static_cast<size_t>(p_base + r) * H + h) * kD + c);
      }
      __half h0, lo0, h1, lo1, h2, lo2, h3, lo3;
      split_fp32_to_fp16_pair(vv.x, h0, lo0);
      split_fp32_to_fp16_pair(vv.y, h1, lo1);
      split_fp32_to_fp16_pair(vv.z, h2, lo2);
      split_fp32_to_fp16_pair(vv.w, h3, lo3);
      int sc = swizzle_half_col(r, c);
      *reinterpret_cast<uint32_t*>(&s_kv_hi[r][sc]) = pack_half2_bits(h0, h1);
      *reinterpret_cast<uint32_t*>(&s_kv_hi[r][sc + 2]) = pack_half2_bits(h2, h3);
      *reinterpret_cast<uint32_t*>(&s_kv_lo[r][sc]) = pack_half2_bits(lo0, lo1);
      *reinterpret_cast<uint32_t*>(&s_kv_lo[r][sc + 2]) = pack_half2_bits(lo2, lo3);
    }

    // 4. Online softmax in registers (overlaps with V load before syncthreads)
    if (valid_n < kBN) {
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        int col0 = j * 8 + 2 * t4;
        int col1 = col0 + 1;
        if (col0 >= valid_n) {
          s[j][0] = -INFINITY;
          s[j][2] = -INFINITY;
        }
        if (col1 >= valid_n) {
          s[j][1] = -INFINITY;
          s[j][3] = -INFINITY;
        }
      }
    }

    float rmax0 = -INFINITY;
    float rmax1 = -INFINITY;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      rmax0 = fmaxf(rmax0, fmaxf(s[j][0], s[j][1]));
      rmax1 = fmaxf(rmax1, fmaxf(s[j][2], s[j][3]));
    }
    rmax0 = quad_reduce_max(rmax0);
    rmax1 = quad_reduce_max(rmax1);

    float m0_new = fmaxf(m0, rmax0);
    float m1_new = fmaxf(m1, rmax1);
    float alpha0 = (m0 == -INFINITY) ? 0.0f : exp2f(m0 - m0_new);
    float alpha1 = (m1 == -INFINITY) ? 0.0f : exp2f(m1 - m1_new);
    l0 *= alpha0;
    l1 *= alpha1;
    m0 = m0_new;
    m1 = m1_new;

    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
      o[dt][0] *= alpha0;
      o[dt][1] *= alpha0;
      o[dt][2] *= alpha1;
      o[dt][3] *= alpha1;
    }

    uint32_t pa_hi[4][2];
    uint32_t pa_lo[4][2];
    float rsum0 = 0.0f;
    float rsum1 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      float p0 = exp2f(s[j][0] - m0);
      float p1 = exp2f(s[j][1] - m0);
      float p2 = exp2f(s[j][2] - m1);
      float p3 = exp2f(s[j][3] - m1);
      rsum0 += p0 + p1;
      rsum1 += p2 + p3;

      __half ph0, pl0, ph1, pl1, ph2, pl2, ph3, pl3;
      split_fp32_to_fp16_pair(p0, ph0, pl0);
      split_fp32_to_fp16_pair(p1, ph1, pl1);
      split_fp32_to_fp16_pair(p2, ph2, pl2);
      split_fp32_to_fp16_pair(p3, ph3, pl3);
      pa_hi[j][0] = pack_half2_bits(ph0, ph1);
      pa_hi[j][1] = pack_half2_bits(ph2, ph3);
      pa_lo[j][0] = pack_half2_bits(pl0, pl1);
      pa_lo[j][1] = pack_half2_bits(pl2, pl3);
    }
    l0 += quad_reduce_sum(rsum0);
    l1 += quad_reduce_sum(rsum1);

    __syncthreads();

    // 5. Compute O += P @ V via 3-MMA
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      int k_row0 = j * 8 + 2 * t4;
      int k_row1 = k_row0 + 1;
      #pragma unroll
      for (int dt = 0; dt < 16; ++dt) {
        int d_col = dt * 8 + g;
        int sc0 = swizzle_half_col(k_row0, d_col);
        int sc1 = swizzle_half_col(k_row1, d_col);
        uint32_t vb_hi = pack_half2_bits(s_kv_hi[k_row0][sc0], s_kv_hi[k_row1][sc1]);
        uint32_t vb_lo = pack_half2_bits(s_kv_lo[k_row0][sc0], s_kv_lo[k_row1][sc1]);

        mma_m16n8k8_f32_f16(o[dt][0], o[dt][1], o[dt][2], o[dt][3],
                            pa_hi[j][0], pa_hi[j][1], vb_hi,
                            o[dt][0], o[dt][1], o[dt][2], o[dt][3]);
        mma_m16n8k8_f32_f16(o[dt][0], o[dt][1], o[dt][2], o[dt][3],
                            pa_hi[j][0], pa_hi[j][1], vb_lo,
                            o[dt][0], o[dt][1], o[dt][2], o[dt][3]);
        mma_m16n8k8_f32_f16(o[dt][0], o[dt][1], o[dt][2], o[dt][3],
                            pa_lo[j][0], pa_lo[j][1], vb_hi,
                            o[dt][0], o[dt][1], o[dt][2], o[dt][3]);
      }
    }
    __syncthreads();
  }

  // Write partial_O, partial_m, partial_l
  int t_idx0 = t_block + q_row0;
  int t_idx1 = t_block + q_row1;

  if (t_idx0 < T) {
    size_t slot0 = (static_cast<size_t>(split) * T + t_idx0) * H + h;
    if (t4 == 0) {
      partial_m[slot0] = (m0 == -INFINITY) ? -INFINITY : (m0 * kLn2);
      partial_l[slot0] = l0;
    }
    float* out0 = partial_O + slot0 * kD;
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
      int d0 = dt * 8 + 2 * t4;
      *reinterpret_cast<float2*>(out0 + d0) = make_float2(o[dt][0], o[dt][1]);
    }
  }
  if (t_idx1 < T) {
    size_t slot1 = (static_cast<size_t>(split) * T + t_idx1) * H + h;
    if (t4 == 0) {
      partial_m[slot1] = (m1 == -INFINITY) ? -INFINITY : (m1 * kLn2);
      partial_l[slot1] = l1;
    }
    float* out1 = partial_O + slot1 * kD;
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
      int d0 = dt * 8 + 2 * t4;
      *reinterpret_cast<float2*>(out1 + d0) = make_float2(o[dt][2], o[dt][3]);
    }
  }
#else
  // Complete SIMT fallback for __CUDA_ARCH__ < 750
  constexpr int kD = 128;
  int split = blockIdx.x;
  int h = blockIdx.y;
  int t_block = blockIdx.z * kBM;
  int warp_id = threadIdx.x / kWarpSize;
  int lane = threadIdx.x & (kWarpSize - 1);

  int chunk = (P + num_splits - 1) / num_splits;
  int p_start = split * chunk;
  int p_end = min(P, p_start + chunk);
  float scale_log2 = rsqrtf(static_cast<float>(kD)) * kLog2E;

  for (int r = warp_id; r < kBM; r += kWarpsPerBlock) {
    int t = t_block + r;
    if (t >= T) continue;

    float q_reg[4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float* q_ptr = Q + (static_cast<size_t>(t) * H + h) * kD;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      q_reg[i] = q_ptr[lane + i * kWarpSize] * scale_log2;
    }

    float m = -INFINITY;
    float l = 0.0f;
    for (int p = p_start; p < p_end; ++p) {
      const float* k_ptr = K_cache + (static_cast<size_t>(p) * H + h) * kD;
      const float* v_ptr = V_cache + (static_cast<size_t>(p) * H + h) * kD;
      float dot = 0.0f;
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        dot += q_reg[i] * k_ptr[lane + i * kWarpSize];
      }
      dot = warp_reduce_sum(dot);
      dot = __shfl_sync(0xffffffffu, dot, 0);

      float m_new = fmaxf(m, dot);
      float alpha = (m == -INFINITY) ? 0.0f : exp2f(m - m_new);
      float w = exp2f(dot - m_new);
      l = l * alpha + w;
      m = m_new;

      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        acc[i] = acc[i] * alpha + w * v_ptr[lane + i * kWarpSize];
      }
    }

    size_t slot = (static_cast<size_t>(split) * T + t) * H + h;
    if (lane == 0) {
      partial_m[slot] = (m == -INFINITY) ? -INFINITY : (m * kLn2);
      partial_l[slot] = l;
    }
    float* out_ptr = partial_O + slot * kD;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      out_ptr[lane + i * kWarpSize] = acc[i];
    }
  }
#endif
}

// Fused Split-KV reduction + tree-ancestor attention kernel
// Each warp handles one (t, h): merges all context splits, then walks parents[]
// to attend only to node t and its ancestors in K_tree / V_tree.
__global__ void reduce_splits_and_tree_attention_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K_tree,
    const float* __restrict__ V_tree,
    const int* __restrict__ parents,
    const float* __restrict__ partial_O,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    float* __restrict__ output,
    int T,
    int H,
    int D,
    int num_splits) {
  int warp_id = blockIdx.x * kWarpsPerBlock + (threadIdx.x / kWarpSize);
  int lane = threadIdx.x & (kWarpSize - 1);
  if (warp_id >= T * H) return;

  int t = warp_id / H;
  int h = warp_id % H;
  int num_elems = (D + kWarpSize - 1) / kWarpSize;

  float acc[kMaxElemsPerThread];
  for (int i = 0; i < num_elems; ++i) {
    acc[i] = 0.0f;
  }

  // 1. Reduce context splits
  float m = -INFINITY;
  float l = 0.0f;
  for (int s = 0; s < num_splits; ++s) {
    size_t slot = (static_cast<size_t>(s) * T + t) * H + h;
    float ms = partial_m[slot];
    float ls = partial_l[slot];
    if (ls == 0.0f) continue;

    float m_new = fmaxf(m, ms);
    float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
    float beta = expf(ms - m_new);
    l = l * alpha + ls * beta;
    m = m_new;

    const float* po = partial_O + slot * D;
    for (int i = 0; i < num_elems; ++i) {
      int d = lane + i * kWarpSize;
      if (d < D) {
        acc[i] = acc[i] * alpha + po[d] * beta;
      }
    }
  }

  // 2. Attend to node t and its ancestors in K_tree / V_tree (skipping non-ancestors)
  float scale = rsqrtf(static_cast<float>(D));
  float q_reg[kMaxElemsPerThread];
  const float* q_ptr = Q + (static_cast<size_t>(t) * H + h) * D;
  for (int i = 0; i < num_elems; ++i) {
    int d = lane + i * kWarpSize;
    q_reg[i] = (d < D) ? q_ptr[d] * scale : 0.0f;
  }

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
    dot = warp_reduce_sum(dot);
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

float* get_workspace(size_t required_bytes) {
  static float* d_buf = nullptr;
  static size_t cap_bytes = 0;
  if (required_bytes > cap_bytes) {
    if (d_buf != nullptr) {
      cudaFree(d_buf);
    }
    cudaMalloc(&d_buf, required_bytes);
    cap_bytes = required_bytes;
  }
  return d_buf;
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
  int num_splits = 1;
  if (P >= 512) {
    num_splits = 5;
    if (P / num_splits < 64) {
      num_splits = P / 64;
    }
    if (num_splits < 1) num_splits = 1;
  }

  size_t total_slots = static_cast<size_t>(num_splits) * T * H;
  size_t o_floats = total_slots * D;
  size_t ml_floats = total_slots;
  size_t total_bytes = (o_floats + 2 * ml_floats) * sizeof(float);

  float* workspace = get_workspace(total_bytes);
  float* partial_O = workspace;
  float* partial_m = partial_O + o_floats;
  float* partial_l = partial_m + ml_floats;

  if (D == 128) {
    dim3 grid(num_splits, H, (T + kBM - 1) / kBM);
    split_kv_context_tc128_kernel<<<grid, kBlockThreads>>>(
        Q, K_cache, V_cache, partial_O, partial_m, partial_l, P, T, H, num_splits);
  } else {
    dim3 grid(num_splits, H, (T + kWarpsPerBlock - 1) / kWarpsPerBlock);
    split_kv_context_simt_kernel<<<grid, kBlockThreads>>>(
        Q, K_cache, V_cache, partial_O, partial_m, partial_l, P, T, H, D, num_splits);
  }

  int total_warps = T * H;
  int red_blocks = (total_warps + kWarpsPerBlock - 1) / kWarpsPerBlock;
  reduce_splits_and_tree_attention_kernel<<<red_blocks, kBlockThreads>>>(
      Q, K_tree, V_tree, parents, partial_O, partial_m, partial_l, output, T, H, D, num_splits);
}
