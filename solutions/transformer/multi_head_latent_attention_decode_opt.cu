#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

namespace {

constexpr float kLog2E = 1.4426950408889634074f;
constexpr int kSoftmaxThreads = 256;
constexpr int kBM = 64;
constexpr int kBN = 64;
constexpr int kBK = 16;
constexpr int kPad = 8;  // 16-byte padding to avoid shared-memory bank conflicts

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

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
  }
  return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

// Stage 1: q_abs[h] = scale_log2e * [q_nope[h] @ W_UK[h] | q_pe[h]]
// W_UK[h] is (head_dim, kv_lora_rank) row-major -> coalesced float4 along kv_lora_rank.
__global__ void __launch_bounds__(128)
    absorb_q_opt_kernel(const float* __restrict__ q,
                        const float* __restrict__ W_UK,
                        float* __restrict__ q_abs,
                        int num_heads,
                        int kv_lora_rank,
                        int head_dim,
                        int rope_dim,
                        float scale_log2e) {
  int h = blockIdx.y;
  if (h >= num_heads) return;

  __shared__ float s_q[128];
  const float* q_h = q + (size_t)h * (head_dim + rope_dim);
  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
    s_q[d] = q_h[d] * scale_log2e;
  }
  __syncthreads();

  int d_kv = kv_lora_rank + rope_dim;
  float* out_h = q_abs + (size_t)h * d_kv;
  const float* w_h = W_UK + (size_t)h * head_dim * kv_lora_rank;

  if (blockIdx.x == 0 && threadIdx.x < rope_dim) {
    out_h[kv_lora_rank + threadIdx.x] = q_h[head_dim + threadIdx.x] * scale_log2e;
  }

  if ((kv_lora_rank & 3) == 0) {
    int r4 = blockIdx.x * blockDim.x + threadIdx.x;
    int r = r4 * 4;
    if (r < kv_lora_rank) {
      float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      int d = 0;
      for (; d + 3 < head_dim; d += 4) {
        float q0 = s_q[d];
        float q1 = s_q[d + 1];
        float q2 = s_q[d + 2];
        float q3 = s_q[d + 3];
        float4 w0 = *reinterpret_cast<const float4*>(w_h + (size_t)d * kv_lora_rank + r);
        float4 w1 = *reinterpret_cast<const float4*>(w_h + (size_t)(d + 1) * kv_lora_rank + r);
        float4 w2 = *reinterpret_cast<const float4*>(w_h + (size_t)(d + 2) * kv_lora_rank + r);
        float4 w3 = *reinterpret_cast<const float4*>(w_h + (size_t)(d + 3) * kv_lora_rank + r);
        acc.x = fmaf(q0, w0.x, fmaf(q1, w1.x, fmaf(q2, w2.x, fmaf(q3, w3.x, acc.x))));
        acc.y = fmaf(q0, w0.y, fmaf(q1, w1.y, fmaf(q2, w2.y, fmaf(q3, w3.y, acc.y))));
        acc.z = fmaf(q0, w0.z, fmaf(q1, w1.z, fmaf(q2, w2.z, fmaf(q3, w3.z, acc.z))));
        acc.w = fmaf(q0, w0.w, fmaf(q1, w1.w, fmaf(q2, w2.w, fmaf(q3, w3.w, acc.w))));
      }
      for (; d < head_dim; ++d) {
        float qd = s_q[d];
        float4 wd = *reinterpret_cast<const float4*>(w_h + (size_t)d * kv_lora_rank + r);
        acc.x = fmaf(qd, wd.x, acc.x);
        acc.y = fmaf(qd, wd.y, acc.y);
        acc.z = fmaf(qd, wd.z, acc.z);
        acc.w = fmaf(qd, wd.w, acc.w);
      }
      if ((d_kv & 3) == 0) {
        *reinterpret_cast<float4*>(out_h + r) = acc;
      } else {
        out_h[r] = acc.x;
        out_h[r + 1] = acc.y;
        out_h[r + 2] = acc.z;
        out_h[r + 3] = acc.w;
      }
    }
  } else {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < kv_lora_rank) {
      float acc = 0.0f;
      for (int d = 0; d < head_dim; ++d) {
        acc = fmaf(s_q[d], w_h[(size_t)d * kv_lora_rank + r], acc);
      }
      out_h[r] = acc;
    }
  }
}

#if __CUDA_ARCH__ >= 750
__device__ __forceinline__ void mma_m16n8k8_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t b0,
    float c0, float c1, float c2, float c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(b0), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}
#endif

// Stage 2: S = Q_abs @ KV_cache^T
// Q_abs: (M, K) row-major, KV_cache: (N, K) row-major, S: (M, N) row-major.
// Uses SM 7.5 3-MMA FP16 Tensor Core decomposition (a = hi + lo) with full SIMT fallback.
__global__ void __launch_bounds__(128)
    qk_gemm_3mma_kernel(const float* __restrict__ A,
                        const float* __restrict__ B,
                        float* __restrict__ C,
                        int M,
                        int N,
                        int K) {
  int block_m = blockIdx.y * kBM;
  int block_n = blockIdx.x * kBN;
  int tid = threadIdx.x;

#if __CUDA_ARCH__ >= 750
  __shared__ __half sA_hi[kBM][kBK + kPad];
  __shared__ __half sA_lo[kBM][kBK + kPad];
  __shared__ __half sB_hi[kBN][kBK + kPad];
  __shared__ __half sB_lo[kBN][kBK + kPad];

  int warp_id = tid >> 5;
  int lane = tid & 31;
  int warp_m = (warp_id >> 1) * 32;
  int warp_n = (warp_id & 1) * 32;
  int group_id = lane >> 2;
  int tid_in_group = lane & 3;

  float acc[2][4][4];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e)
        acc[i][j][e] = 0.0f;

  for (int k0 = 0; k0 < K; k0 += kBK) {
    // Load A tile (64 x 16) and B tile (64 x 16): 1024 elems / 128 threads = 8 elems/thread
#pragma unroll
    for (int idx = tid; idx < kBM * kBK; idx += 128) {
      int r = idx / kBK;
      int c = idx % kBK;
      int gm = block_m + r;
      int gk = k0 + c;
      float val = (gm < M && gk < K) ? A[(size_t)gm * K + gk] : 0.0f;
      __half hi = __float2half_rn(val);
      __half lo = __float2half_rn(val - __half2float(hi));
      sA_hi[r][c] = hi;
      sA_lo[r][c] = lo;
    }
#pragma unroll
    for (int idx = tid; idx < kBN * kBK; idx += 128) {
      int r = idx / kBK;
      int c = idx % kBK;
      int gn = block_n + r;
      int gk = k0 + c;
      float val = (gn < N && gk < K) ? B[(size_t)gn * K + gk] : 0.0f;
      __half hi = __float2half_rn(val);
      __half lo = __float2half_rn(val - __half2float(hi));
      sB_hi[r][c] = hi;
      sB_lo[r][c] = lo;
    }
    __syncthreads();

#pragma unroll
    for (int ks = 0; ks < kBK; ks += 8) {
      int k_off = ks + tid_in_group * 2;
      uint32_t a_hi[2][2], a_lo[2][2];
      uint32_t b_hi[4], b_lo[4];

#pragma unroll
      for (int i = 0; i < 2; ++i) {
        int r0 = warp_m + i * 16 + group_id;
        int r1 = r0 + 8;
        a_hi[i][0] = *reinterpret_cast<const uint32_t*>(&sA_hi[r0][k_off]);
        a_hi[i][1] = *reinterpret_cast<const uint32_t*>(&sA_hi[r1][k_off]);
        a_lo[i][0] = *reinterpret_cast<const uint32_t*>(&sA_lo[r0][k_off]);
        a_lo[i][1] = *reinterpret_cast<const uint32_t*>(&sA_lo[r1][k_off]);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int r = warp_n + j * 8 + group_id;
        b_hi[j] = *reinterpret_cast<const uint32_t*>(&sB_hi[r][k_off]);
        b_lo[j] = *reinterpret_cast<const uint32_t*>(&sB_lo[r][k_off]);
      }

#pragma unroll
      for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          mma_m16n8k8_f32_f16(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3],
                              a_hi[i][0], a_hi[i][1], b_hi[j],
                              acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]);
          mma_m16n8k8_f32_f16(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3],
                              a_hi[i][0], a_hi[i][1], b_lo[j],
                              acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]);
          mma_m16n8k8_f32_f16(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3],
                              a_lo[i][0], a_lo[i][1], b_hi[j],
                              acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]);
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < 2; ++i) {
    int r0 = block_m + warp_m + i * 16 + group_id;
    int r1 = r0 + 8;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int c0 = block_n + warp_n + j * 8 + tid_in_group * 2;
      int c1 = c0 + 1;
      if (r0 < M) {
        if (c0 < N) C[(size_t)r0 * N + c0] = acc[i][j][0];
        if (c1 < N) C[(size_t)r0 * N + c1] = acc[i][j][1];
      }
      if (r1 < M) {
        if (c0 < N) C[(size_t)r1 * N + c0] = acc[i][j][2];
        if (c1 < N) C[(size_t)r1 * N + c1] = acc[i][j][3];
      }
    }
  }
#else
  // Complete SIMT fallback for __CUDA_ARCH__ < 750
  __shared__ float sA[kBM][kBK + 1];
  __shared__ float sB[kBN][kBK + 1];

  int tx = tid & 15;   // 0..15 -> 4 cols each (64 cols)
  int ty = tid >> 4;   // 0..7  -> 8 rows each (64 rows)
  float acc[8][4];
#pragma unroll
  for (int i = 0; i < 8; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
      acc[i][j] = 0.0f;

  for (int k0 = 0; k0 < K; k0 += kBK) {
    for (int idx = tid; idx < kBM * kBK; idx += 128) {
      int r = idx / kBK;
      int c = idx % kBK;
      int gm = block_m + r;
      int gk = k0 + c;
      sA[r][c] = (gm < M && gk < K) ? A[(size_t)gm * K + gk] : 0.0f;
    }
    for (int idx = tid; idx < kBN * kBK; idx += 128) {
      int r = idx / kBK;
      int c = idx % kBK;
      int gn = block_n + r;
      int gk = k0 + c;
      sB[r][c] = (gn < N && gk < K) ? B[(size_t)gn * K + gk] : 0.0f;
    }
    __syncthreads();

    for (int k = 0; k < kBK; ++k) {
      float breg[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) breg[j] = sB[tx * 4 + j][k];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float a = sA[ty * 8 + i][k];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          acc[i][j] = fmaf(a, breg[j], acc[i][j]);
        }
      }
    }
    __syncthreads();
  }

  for (int i = 0; i < 8; ++i) {
    int gm = block_m + ty * 8 + i;
    if (gm < M) {
      for (int j = 0; j < 4; ++j) {
        int gn = block_n + tx * 4 + j;
        if (gn < N) C[(size_t)gm * N + gn] = acc[i][j];
      }
    }
  }
#endif
}

// Stage 3: Row-wise softmax using exp2f (scores are already pre-multiplied by scale * log2(e))
__global__ void __launch_bounds__(kSoftmaxThreads)
    softmax_opt_kernel(float* __restrict__ scores, int num_heads, int seq_len) {
  int h = blockIdx.x;
  if (h >= num_heads) return;

  float* row = scores + (size_t)h * seq_len;
  int tid = threadIdx.x;
  int warp_id = tid >> 5;
  int lane = tid & 31;
  __shared__ float s_warp[kSoftmaxThreads / 32];

  float local_max = -INFINITY;
  if ((seq_len & 3) == 0 && (reinterpret_cast<uintptr_t>(row) & 15) == 0) {
    float4* row4 = reinterpret_cast<float4*>(row);
    int n4 = seq_len >> 2;
    for (int i = tid; i < n4; i += kSoftmaxThreads) {
      float4 v = row4[i];
      local_max = fmaxf(local_max, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
    }
  } else {
    for (int i = tid; i < seq_len; i += kSoftmaxThreads) {
      local_max = fmaxf(local_max, row[i]);
    }
  }

  local_max = warp_reduce_max(local_max);
  if (lane == 0) s_warp[warp_id] = local_max;
  __syncthreads();
  if (warp_id == 0) {
    float v = (lane < (kSoftmaxThreads / 32)) ? s_warp[lane] : -INFINITY;
    v = warp_reduce_max(v);
    if (lane == 0) s_warp[0] = v;
  }
  __syncthreads();
  float max_val = s_warp[0];

  float local_sum = 0.0f;
  if ((seq_len & 3) == 0 && (reinterpret_cast<uintptr_t>(row) & 15) == 0) {
    float4* row4 = reinterpret_cast<float4*>(row);
    int n4 = seq_len >> 2;
    for (int i = tid; i < n4; i += kSoftmaxThreads) {
      float4 v = row4[i];
      v.x = exp2f(v.x - max_val);
      v.y = exp2f(v.y - max_val);
      v.z = exp2f(v.z - max_val);
      v.w = exp2f(v.w - max_val);
      row4[i] = v;
      local_sum += (v.x + v.y) + (v.z + v.w);
    }
  } else {
    for (int i = tid; i < seq_len; i += kSoftmaxThreads) {
      float e = exp2f(row[i] - max_val);
      row[i] = e;
      local_sum += e;
    }
  }

  local_sum = warp_reduce_sum(local_sum);
  if (lane == 0) s_warp[warp_id] = local_sum;
  __syncthreads();
  if (warp_id == 0) {
    float v = (lane < (kSoftmaxThreads / 32)) ? s_warp[lane] : 0.0f;
    v = warp_reduce_sum(v);
    if (lane == 0) s_warp[0] = 1.0f / v;
  }
  __syncthreads();
  float inv_sum = s_warp[0];

  if ((seq_len & 3) == 0 && (reinterpret_cast<uintptr_t>(row) & 15) == 0) {
    float4* row4 = reinterpret_cast<float4*>(row);
    int n4 = seq_len >> 2;
    for (int i = tid; i < n4; i += kSoftmaxThreads) {
      float4 v = row4[i];
      v.x *= inv_sum;
      v.y *= inv_sum;
      v.z *= inv_sum;
      v.w *= inv_sum;
      row4[i] = v;
    }
  } else {
    for (int i = tid; i < seq_len; i += kSoftmaxThreads) {
      row[i] *= inv_sum;
    }
  }
}

// Stage 4: L = A @ C (with Split-K across seq_len to saturate all SMs)
// A: (M=H, K=S) row-major, C: (K=S, N=R) with row stride ldC = R + P, L: (M=H, N=R) row-major.
__global__ void __launch_bounds__(128)
    av_gemm_3mma_kernel(const float* __restrict__ A,
                        const float* __restrict__ C_mat,
                        float* __restrict__ Out,
                        int M,
                        int N,
                        int K,
                        int ldC,
                        int split_k) {
  int block_m = blockIdx.y * kBM;
  int block_n = blockIdx.x * kBN;
  int sk_id = blockIdx.z;
  int tid = threadIdx.x;

  int k_per_split = ((K + split_k - 1) / split_k + kBK - 1) / kBK * kBK;
  int k_start = sk_id * k_per_split;
  int k_end = min(k_start + k_per_split, K);
  if (k_start >= k_end) return;

#if __CUDA_ARCH__ >= 750
  __shared__ __half sA_hi[kBM][kBK + kPad];
  __shared__ __half sA_lo[kBM][kBK + kPad];
  __shared__ __half sB_hi[kBN][kBK + kPad];
  __shared__ __half sB_lo[kBN][kBK + kPad];

  int warp_id = tid >> 5;
  int lane = tid & 31;
  int warp_m = (warp_id >> 1) * 32;
  int warp_n = (warp_id & 1) * 32;
  int group_id = lane >> 2;
  int tid_in_group = lane & 3;

  float acc[2][4][4];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e)
        acc[i][j][e] = 0.0f;

  for (int k0 = k_start; k0 < k_end; k0 += kBK) {
#pragma unroll
    for (int idx = tid; idx < kBM * kBK; idx += 128) {
      int r = idx / kBK;
      int c = idx % kBK;
      int gm = block_m + r;
      int gk = k0 + c;
      float val = (gm < M && gk < k_end) ? A[(size_t)gm * K + gk] : 0.0f;
      __half hi = __float2half_rn(val);
      __half lo = __float2half_rn(val - __half2float(hi));
      sA_hi[r][c] = hi;
      sA_lo[r][c] = lo;
    }
    // Load C_mat tile (kBK x kBN) coalesced along N, transpose into sB[kBN][kBK]
#pragma unroll
    for (int idx = tid; idx < kBK * kBN; idx += 128) {
      int r = idx / kBN;  // k offset (0..15)
      int c = idx % kBN;  // n offset (0..63)
      int gk = k0 + r;
      int gn = block_n + c;
      float val = (gk < k_end && gn < N) ? C_mat[(size_t)gk * ldC + gn] : 0.0f;
      __half hi = __float2half_rn(val);
      __half lo = __float2half_rn(val - __half2float(hi));
      sB_hi[c][r] = hi;
      sB_lo[c][r] = lo;
    }
    __syncthreads();

#pragma unroll
    for (int ks = 0; ks < kBK; ks += 8) {
      int k_off = ks + tid_in_group * 2;
      uint32_t a_hi[2][2], a_lo[2][2];
      uint32_t b_hi[4], b_lo[4];

#pragma unroll
      for (int i = 0; i < 2; ++i) {
        int r0 = warp_m + i * 16 + group_id;
        int r1 = r0 + 8;
        a_hi[i][0] = *reinterpret_cast<const uint32_t*>(&sA_hi[r0][k_off]);
        a_hi[i][1] = *reinterpret_cast<const uint32_t*>(&sA_hi[r1][k_off]);
        a_lo[i][0] = *reinterpret_cast<const uint32_t*>(&sA_lo[r0][k_off]);
        a_lo[i][1] = *reinterpret_cast<const uint32_t*>(&sA_lo[r1][k_off]);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int r = warp_n + j * 8 + group_id;
        b_hi[j] = *reinterpret_cast<const uint32_t*>(&sB_hi[r][k_off]);
        b_lo[j] = *reinterpret_cast<const uint32_t*>(&sB_lo[r][k_off]);
      }

#pragma unroll
      for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          mma_m16n8k8_f32_f16(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3],
                              a_hi[i][0], a_hi[i][1], b_hi[j],
                              acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]);
          mma_m16n8k8_f32_f16(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3],
                              a_hi[i][0], a_hi[i][1], b_lo[j],
                              acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]);
          mma_m16n8k8_f32_f16(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3],
                              a_lo[i][0], a_lo[i][1], b_hi[j],
                              acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]);
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < 2; ++i) {
    int r0 = block_m + warp_m + i * 16 + group_id;
    int r1 = r0 + 8;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int c0 = block_n + warp_n + j * 8 + tid_in_group * 2;
      int c1 = c0 + 1;
      if (split_k == 1) {
        if (r0 < M) {
          if (c0 < N) Out[(size_t)r0 * N + c0] = acc[i][j][0];
          if (c1 < N) Out[(size_t)r0 * N + c1] = acc[i][j][1];
        }
        if (r1 < M) {
          if (c0 < N) Out[(size_t)r1 * N + c0] = acc[i][j][2];
          if (c1 < N) Out[(size_t)r1 * N + c1] = acc[i][j][3];
        }
      } else {
        if (r0 < M) {
          if (c0 < N) atomicAdd(&Out[(size_t)r0 * N + c0], acc[i][j][0]);
          if (c1 < N) atomicAdd(&Out[(size_t)r0 * N + c1], acc[i][j][1]);
        }
        if (r1 < M) {
          if (c0 < N) atomicAdd(&Out[(size_t)r1 * N + c0], acc[i][j][2]);
          if (c1 < N) atomicAdd(&Out[(size_t)r1 * N + c1], acc[i][j][3]);
        }
      }
    }
  }
#else
  // Complete SIMT fallback for __CUDA_ARCH__ < 750
  __shared__ float sA[kBM][kBK + 1];
  __shared__ float sB[kBN][kBK + 1];

  int tx = tid & 15;
  int ty = tid >> 4;
  float acc[8][4];
#pragma unroll
  for (int i = 0; i < 8; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
      acc[i][j] = 0.0f;

  for (int k0 = k_start; k0 < k_end; k0 += kBK) {
    for (int idx = tid; idx < kBM * kBK; idx += 128) {
      int r = idx / kBK;
      int c = idx % kBK;
      int gm = block_m + r;
      int gk = k0 + c;
      sA[r][c] = (gm < M && gk < k_end) ? A[(size_t)gm * K + gk] : 0.0f;
    }
    for (int idx = tid; idx < kBK * kBN; idx += 128) {
      int r = idx / kBN;
      int c = idx % kBN;
      int gk = k0 + r;
      int gn = block_n + c;
      sB[c][r] = (gk < k_end && gn < N) ? C_mat[(size_t)gk * ldC + gn] : 0.0f;
    }
    __syncthreads();

    for (int k = 0; k < kBK; ++k) {
      float breg[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) breg[j] = sB[tx * 4 + j][k];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float a = sA[ty * 8 + i][k];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          acc[i][j] = fmaf(a, breg[j], acc[i][j]);
        }
      }
    }
    __syncthreads();
  }

  for (int i = 0; i < 8; ++i) {
    int gm = block_m + ty * 8 + i;
    if (gm < M) {
      for (int j = 0; j < 4; ++j) {
        int gn = block_n + tx * 4 + j;
        if (gn < N) {
          if (split_k == 1) {
            Out[(size_t)gm * N + gn] = acc[i][j];
          } else {
            atomicAdd(&Out[(size_t)gm * N + gn], acc[i][j]);
          }
        }
      }
    }
  }
#endif
}

// Stage 5: output[h] = L[h] @ W_UV[h]
// W_UV[h] is (kv_lora_rank, head_dim) row-major -> 4 warps split kv_lora_rank, coalesced float4 along head_dim.
__global__ void __launch_bounds__(128)
    project_uv_opt_kernel(const float* __restrict__ latent_out,
                          const float* __restrict__ W_UV,
                          float* __restrict__ output,
                          int num_heads,
                          int kv_lora_rank,
                          int head_dim) {
  int h = blockIdx.x;
  if (h >= num_heads) return;

  __shared__ float s_l[512];
  __shared__ float s_partial[4][128];

  const float* l_h = latent_out + (size_t)h * kv_lora_rank;
  for (int r = threadIdx.x; r < kv_lora_rank; r += blockDim.x) {
    s_l[r] = l_h[r];
  }
  __syncthreads();

  int warp_id = threadIdx.x >> 5;  // 0..3
  int lane = threadIdx.x & 31;     // 0..31
  const float* w_h = W_UV + (size_t)h * kv_lora_rank * head_dim;
  float* out_h = output + (size_t)h * head_dim;

  if ((head_dim & 3) == 0) {
    int d = lane * 4;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (d < head_dim) {
      int r = warp_id;
      for (; r + 12 < kv_lora_rank; r += 16) {
        float l0 = s_l[r];
        float l1 = s_l[r + 4];
        float l2 = s_l[r + 8];
        float l3 = s_l[r + 12];
        float4 w0 = *reinterpret_cast<const float4*>(w_h + (size_t)r * head_dim + d);
        float4 w1 = *reinterpret_cast<const float4*>(w_h + (size_t)(r + 4) * head_dim + d);
        float4 w2 = *reinterpret_cast<const float4*>(w_h + (size_t)(r + 8) * head_dim + d);
        float4 w3 = *reinterpret_cast<const float4*>(w_h + (size_t)(r + 12) * head_dim + d);
        acc.x = fmaf(l0, w0.x, fmaf(l1, w1.x, fmaf(l2, w2.x, fmaf(l3, w3.x, acc.x))));
        acc.y = fmaf(l0, w0.y, fmaf(l1, w1.y, fmaf(l2, w2.y, fmaf(l3, w3.y, acc.y))));
        acc.z = fmaf(l0, w0.z, fmaf(l1, w1.z, fmaf(l2, w2.z, fmaf(l3, w3.z, acc.z))));
        acc.w = fmaf(l0, w0.w, fmaf(l1, w1.w, fmaf(l2, w2.w, fmaf(l3, w3.w, acc.w))));
      }
      for (; r < kv_lora_rank; r += 4) {
        float lr = s_l[r];
        float4 wr = *reinterpret_cast<const float4*>(w_h + (size_t)r * head_dim + d);
        acc.x = fmaf(lr, wr.x, acc.x);
        acc.y = fmaf(lr, wr.y, acc.y);
        acc.z = fmaf(lr, wr.z, acc.z);
        acc.w = fmaf(lr, wr.w, acc.w);
      }
      s_partial[warp_id][d] = acc.x;
      s_partial[warp_id][d + 1] = acc.y;
      s_partial[warp_id][d + 2] = acc.z;
      s_partial[warp_id][d + 3] = acc.w;
    }
    __syncthreads();
    if (threadIdx.x < head_dim) {
      int dd = threadIdx.x;
      out_h[dd] = s_partial[0][dd] + s_partial[1][dd] + s_partial[2][dd] + s_partial[3][dd];
    }
  } else {
    int d = threadIdx.x;
    if (d < head_dim) {
      float acc = 0.0f;
      for (int r = 0; r < kv_lora_rank; ++r) {
        acc = fmaf(s_l[r], w_h[(size_t)r * head_dim + d], acc);
      }
      out_h[d] = acc;
    }
  }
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

  float scale_log2e = (1.0f / sqrtf((float)(head_dim + rope_dim))) * kLog2E;

  // Stage 1: Absorb W_UK into q_nope and append q_pe
  int q_blocks_x = ((kv_lora_rank & 3) == 0)
                       ? ((kv_lora_rank / 4) + 127) / 128
                       : (kv_lora_rank + 127) / 128;
  dim3 grid_q(q_blocks_x, num_heads);
  absorb_q_opt_kernel<<<grid_q, 128>>>(
      q, W_UK, q_abs, num_heads, kv_lora_rank, head_dim, rope_dim, scale_log2e);

  // Stage 2: S = Q_abs @ KV_cache^T
  dim3 grid_qk((seq_len + kBN - 1) / kBN, (num_heads + kBM - 1) / kBM);
  qk_gemm_3mma_kernel<<<grid_qk, 128>>>(q_abs, kv_cache, scores, num_heads, seq_len, d_kv);

  // Stage 3: Softmax over seq_len
  softmax_opt_kernel<<<num_heads, kSoftmaxThreads>>>(scores, num_heads, seq_len);

  // Stage 4: L = A @ C (Split-K across seq_len when grid is small)
  int av_bx = (kv_lora_rank + kBN - 1) / kBN;
  int av_by = (num_heads + kBM - 1) / kBM;
  int split_k = 1;
  if (seq_len >= 512 && av_bx * av_by < 40) {
    split_k = 4;
  }
  if (split_k > 1) {
    cudaMemsetAsync(latent_out, 0, latent_elems * sizeof(float));
  }
  dim3 grid_av(av_bx, av_by, split_k);
  av_gemm_3mma_kernel<<<grid_av, 128>>>(
      scores, kv_cache, latent_out, num_heads, kv_lora_rank, seq_len, d_kv, split_k);

  // Stage 5: output = L @ W_UV
  project_uv_opt_kernel<<<num_heads, 128>>>(
      latent_out, W_UV, output, num_heads, kv_lora_rank, head_dim);
}
