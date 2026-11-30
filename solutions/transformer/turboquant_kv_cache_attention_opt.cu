#include <cuda_runtime.h>

#include <cstdint>

namespace {

constexpr float kSqrtPiOver2 = 1.2533141373155002512f;

constexpr int kMaxStaticB = 32;
constexpr int kMaxStaticD = 256;

__device__ float g_Q_pi[kMaxStaticB * kMaxStaticD];
__device__ float g_Q_s[kMaxStaticB * kMaxStaticD];

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, offset);
  }
  return val;
}

__global__ void project_q_kernel(const float* __restrict__ Q,
                                 const float* __restrict__ Pi,
                                 const float* __restrict__ S_mat,
                                 float* __restrict__ Q_pi_ext,
                                 float* __restrict__ Q_s_ext,
                                 int B,
                                 int D) {
  int k = blockIdx.x;
  if (k >= D) return;

  float* Q_pi = (Q_pi_ext != nullptr) ? Q_pi_ext : g_Q_pi;
  float* Q_s = (Q_s_ext != nullptr) ? Q_s_ext : g_Q_s;

  __shared__ float s_pi[kMaxStaticD];
  __shared__ float s_smat[kMaxStaticD];

  int tid = threadIdx.x;
  int warp_id = tid >> 5;
  int lane = tid & 31;
  int num_warps = blockDim.x >> 5;

  float scale = kSqrtPiOver2 / static_cast<float>(D);

  if (D <= kMaxStaticD) {
    for (int d = tid; d < D; d += blockDim.x) {
      s_pi[d] = __ldg(&Pi[static_cast<size_t>(k) * D + d]);
      s_smat[d] = __ldg(&S_mat[static_cast<size_t>(k) * D + d]);
    }
    __syncthreads();

    for (int b = warp_id; b < B; b += num_warps) {
      const float* q_row = Q + static_cast<size_t>(b) * D;
      float sum_pi = 0.0f;
      float sum_s = 0.0f;
      for (int d = lane; d < D; d += 32) {
        float qv = __ldg(&q_row[d]);
        sum_pi = fmaf(qv, s_pi[d], sum_pi);
        sum_s = fmaf(qv, s_smat[d], sum_s);
      }
      sum_pi = warp_reduce_sum(sum_pi);
      sum_s = warp_reduce_sum(sum_s);
      if (lane == 0) {
        Q_pi[static_cast<size_t>(b) * D + k] = sum_pi;
        Q_s[static_cast<size_t>(b) * D + k] = sum_s * scale;
      }
    }
  } else {
    for (int b = warp_id; b < B; b += num_warps) {
      const float* q_row = Q + static_cast<size_t>(b) * D;
      const float* pi_row = Pi + static_cast<size_t>(k) * D;
      const float* sm_row = S_mat + static_cast<size_t>(k) * D;
      float sum_pi = 0.0f;
      float sum_s = 0.0f;
      for (int d = lane; d < D; d += 32) {
        float qv = __ldg(&q_row[d]);
        sum_pi = fmaf(qv, __ldg(&pi_row[d]), sum_pi);
        sum_s = fmaf(qv, __ldg(&sm_row[d]), sum_s);
      }
      sum_pi = warp_reduce_sum(sum_pi);
      sum_s = warp_reduce_sum(sum_s);
      if (lane == 0) {
        Q_pi[static_cast<size_t>(b) * D + k] = sum_pi;
        Q_s[static_cast<size_t>(b) * D + k] = sum_s * scale;
      }
    }
  }
}

constexpr int kBM = 32;
constexpr int kBN = 64;
constexpr int kBK = 16;

__global__ void __launch_bounds__(128, 4)
turboquant_score_tiled_kernel(const unsigned char* __restrict__ K_idx,
                              const signed char* __restrict__ qjl_signs,
                              const float* __restrict__ gamma,
                              const float* __restrict__ codebook,
                              const float* __restrict__ Q_pi_ext,
                              const float* __restrict__ Q_s_ext,
                              float* __restrict__ scores,
                              int B,
                              int S,
                              int D,
                              int C) {
  const float* Q_pi = (Q_pi_ext != nullptr) ? Q_pi_ext : g_Q_pi;
  const float* Q_s = (Q_s_ext != nullptr) ? Q_s_ext : g_Q_s;

  int s_base = blockIdx.x * kBN;
  int b_base = blockIdx.y * kBM;

  int tid = threadIdx.x;
  int tx = tid & 15;
  int ty = tid >> 4;

  __shared__ float s_cb[256];
  __shared__ float s_gamma[kBN];
  __shared__ __align__(16) float s_Y[kBK][kBN + 4];
  __shared__ __align__(16) float s_Sig[kBK][kBN + 4];
  __shared__ __align__(16) float s_Qpi[kBK][kBM + 4];
  __shared__ __align__(16) float s_Qs[kBK][kBM + 4];

  for (int i = tid; i < C; i += 128) {
    s_cb[i] = __ldg(&codebook[i]);
  }
  if (tid < kBN) {
    int s = s_base + tid;
    s_gamma[tid] = (s < S) ? __ldg(&gamma[s]) : 0.0f;
  }
  __syncthreads();

  float acc[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      acc[i][j] = 0.0f;
    }
  }

  bool d_aligned8 = ((D & 7) == 0);
  bool d_aligned4 = ((D & 3) == 0);

  int ls = tid >> 1;
  int lk_k = (tid & 1) << 3;
  int s_load = s_base + ls;
  float g_val = s_gamma[ls];

  int lb = tid >> 2;
  int lk_q = (tid & 3) << 2;
  int b_load = b_base + lb;

  for (int k_base = 0; k_base < D; k_base += kBK) {
    if (s_load < S && d_aligned8 && (k_base + lk_k + 8 <= D)) {
      size_t off = static_cast<size_t>(s_load) * D + k_base + lk_k;
      uint2 k8 = __ldg(reinterpret_cast<const uint2*>(K_idx + off));
      uint2 s8 = __ldg(reinterpret_cast<const uint2*>(qjl_signs + off));

      uint32_t kx = k8.x;
      uint32_t ky = k8.y;
      uint32_t sx = s8.x;
      uint32_t sy = s8.y;

      s_Y[lk_k + 0][ls] = s_cb[(kx >> 0) & 0xFFu];
      s_Y[lk_k + 1][ls] = s_cb[(kx >> 8) & 0xFFu];
      s_Y[lk_k + 2][ls] = s_cb[(kx >> 16) & 0xFFu];
      s_Y[lk_k + 3][ls] = s_cb[(kx >> 24) & 0xFFu];
      s_Y[lk_k + 4][ls] = s_cb[(ky >> 0) & 0xFFu];
      s_Y[lk_k + 5][ls] = s_cb[(ky >> 8) & 0xFFu];
      s_Y[lk_k + 6][ls] = s_cb[(ky >> 16) & 0xFFu];
      s_Y[lk_k + 7][ls] = s_cb[(ky >> 24) & 0xFFu];

      s_Sig[lk_k + 0][ls] = g_val * static_cast<float>(static_cast<signed char>((sx >> 0) & 0xFFu));
      s_Sig[lk_k + 1][ls] = g_val * static_cast<float>(static_cast<signed char>((sx >> 8) & 0xFFu));
      s_Sig[lk_k + 2][ls] = g_val * static_cast<float>(static_cast<signed char>((sx >> 16) & 0xFFu));
      s_Sig[lk_k + 3][ls] = g_val * static_cast<float>(static_cast<signed char>((sx >> 24) & 0xFFu));
      s_Sig[lk_k + 4][ls] = g_val * static_cast<float>(static_cast<signed char>((sy >> 0) & 0xFFu));
      s_Sig[lk_k + 5][ls] = g_val * static_cast<float>(static_cast<signed char>((sy >> 8) & 0xFFu));
      s_Sig[lk_k + 6][ls] = g_val * static_cast<float>(static_cast<signed char>((sy >> 16) & 0xFFu));
      s_Sig[lk_k + 7][ls] = g_val * static_cast<float>(static_cast<signed char>((sy >> 24) & 0xFFu));
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        int k = k_base + lk_k + i;
        if (s_load < S && k < D) {
          size_t off = static_cast<size_t>(s_load) * D + k;
          unsigned char idx = __ldg(&K_idx[off]);
          signed char sg = __ldg(&qjl_signs[off]);
          s_Y[lk_k + i][ls] = s_cb[idx];
          s_Sig[lk_k + i][ls] = g_val * static_cast<float>(sg);
        } else {
          s_Y[lk_k + i][ls] = 0.0f;
          s_Sig[lk_k + i][ls] = 0.0f;
        }
      }
    }

    if (b_load < B && d_aligned4 && (k_base + lk_q + 4 <= D)) {
      size_t off = static_cast<size_t>(b_load) * D + k_base + lk_q;
      float4 qp = __ldg(reinterpret_cast<const float4*>(Q_pi + off));
      float4 qs = __ldg(reinterpret_cast<const float4*>(Q_s + off));
      s_Qpi[lk_q + 0][lb] = qp.x;
      s_Qpi[lk_q + 1][lb] = qp.y;
      s_Qpi[lk_q + 2][lb] = qp.z;
      s_Qpi[lk_q + 3][lb] = qp.w;
      s_Qs[lk_q + 0][lb] = qs.x;
      s_Qs[lk_q + 1][lb] = qs.y;
      s_Qs[lk_q + 2][lb] = qs.z;
      s_Qs[lk_q + 3][lb] = qs.w;
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        int k = k_base + lk_q + i;
        if (b_load < B && k < D) {
          size_t off = static_cast<size_t>(b_load) * D + k;
          s_Qpi[lk_q + i][lb] = __ldg(&Q_pi[off]);
          s_Qs[lk_q + i][lb] = __ldg(&Q_s[off]);
        } else {
          s_Qpi[lk_q + i][lb] = 0.0f;
          s_Qs[lk_q + i][lb] = 0.0f;
        }
      }
    }

    __syncthreads();

#pragma unroll
    for (int k = 0; k < kBK; ++k) {
      float4 qpi4 = *reinterpret_cast<const float4*>(&s_Qpi[k][ty * 4]);
      float4 qs4 = *reinterpret_cast<const float4*>(&s_Qs[k][ty * 4]);
      float4 y4 = *reinterpret_cast<const float4*>(&s_Y[k][tx * 4]);
      float4 sig4 = *reinterpret_cast<const float4*>(&s_Sig[k][tx * 4]);

      float qpi[4] = {qpi4.x, qpi4.y, qpi4.z, qpi4.w};
      float qs[4] = {qs4.x, qs4.y, qs4.z, qs4.w};
      float y[4] = {y4.x, y4.y, y4.z, y4.w};
      float sig[4] = {sig4.x, sig4.y, sig4.z, sig4.w};

#pragma unroll
      for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          acc[i][j] = fmaf(qpi[i], y[j], acc[i][j]);
          acc[i][j] = fmaf(qs[i], sig[j], acc[i][j]);
        }
      }
    }

    __syncthreads();
  }

  int s0 = s_base + tx * 4;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int b = b_base + ty * 4 + i;
    if (b < B) {
      float* out_row = scores + static_cast<size_t>(b) * S;
      if (s0 + 4 <= S && ((reinterpret_cast<uintptr_t>(out_row + s0) & 15u) == 0u)) {
        float4 v = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
        *reinterpret_cast<float4*>(out_row + s0) = v;
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          int s = s0 + j;
          if (s < S) {
            out_row[s] = acc[i][j];
          }
        }
      }
    }
  }
}

}  // namespace

extern "C" void solve(const float* Q,
                      const unsigned char* K_idx,
                      const signed char* qjl_signs,
                      const float* gamma,
                      const float* Pi,
                      const float* S_mat,
                      const float* codebook,
                      float* scores,
                      int B,
                      int S,
                      int D,
                      int C) {
  if (B <= 0 || S <= 0 || D <= 0) return;

  float* Q_pi_ext = nullptr;
  float* Q_s_ext = nullptr;
  bool use_ext = (B > kMaxStaticB || D > kMaxStaticD);
  if (use_ext) {
    size_t bytes = static_cast<size_t>(B) * D * sizeof(float);
    cudaMalloc(&Q_pi_ext, bytes);
    cudaMalloc(&Q_s_ext, bytes);
  }

  project_q_kernel<<<D, 256>>>(Q, Pi, S_mat, Q_pi_ext, Q_s_ext, B, D);

  dim3 grid((S + kBN - 1) / kBN, (B + kBM - 1) / kBM);
  turboquant_score_tiled_kernel<<<grid, 128>>>(
      K_idx, qjl_signs, gamma, codebook, Q_pi_ext, Q_s_ext, scores, B, S, D, C);

  if (use_ext) {
    cudaFree(Q_pi_ext);
    cudaFree(Q_s_ext);
  }
}
