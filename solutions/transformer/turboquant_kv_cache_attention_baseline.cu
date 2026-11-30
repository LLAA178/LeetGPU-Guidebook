#include <cuda_runtime.h>

#include <cmath>

namespace {

constexpr int kBlockSize = 256;
constexpr float kSqrtPiOver2 = 1.2533141373155002512f;

__global__ void dequantize_k_kernel(const unsigned char* __restrict__ K_idx,
                                    const signed char* __restrict__ qjl_signs,
                                    const float* __restrict__ gamma,
                                    const float* __restrict__ Pi,
                                    const float* __restrict__ S_mat,
                                    const float* __restrict__ codebook,
                                    float* __restrict__ K_tilde,
                                    int S,
                                    int D) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = S * D;
  if (idx >= total) return;

  int s = idx / D;
  int d = idx % D;

  const unsigned char* k_row = K_idx + static_cast<size_t>(s) * D;
  const signed char* sig_row = qjl_signs + static_cast<size_t>(s) * D;

  float mse = 0.0f;
  float res = 0.0f;
  for (int k = 0; k < D; ++k) {
    float c = codebook[k_row[k]];
    float sig = static_cast<float>(sig_row[k]);
    mse += c * Pi[k * D + d];
    res += sig * S_mat[k * D + d];
  }

  float scale = (kSqrtPiOver2 / static_cast<float>(D)) * gamma[s];
  K_tilde[static_cast<size_t>(s) * D + d] = mse + scale * res;
}

__global__ void score_dot_kernel(const float* __restrict__ Q,
                                 const float* __restrict__ K_tilde,
                                 float* __restrict__ scores,
                                 int B,
                                 int S,
                                 int D) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = B * S;
  if (idx >= total) return;

  int b = idx / S;
  int s = idx % S;

  const float* q_row = Q + static_cast<size_t>(b) * D;
  const float* k_row = K_tilde + static_cast<size_t>(s) * D;

  float acc = 0.0f;
  for (int d = 0; d < D; ++d) {
    acc += q_row[d] * k_row[d];
  }
  scores[static_cast<size_t>(b) * S + s] = acc;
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
  (void)C;
  if (B <= 0 || S <= 0 || D <= 0) return;

  float* K_tilde = nullptr;
  cudaMalloc(&K_tilde, static_cast<size_t>(S) * D * sizeof(float));

  int deq_total = S * D;
  int deq_blocks = (deq_total + kBlockSize - 1) / kBlockSize;
  dequantize_k_kernel<<<deq_blocks, kBlockSize>>>(
      K_idx, qjl_signs, gamma, Pi, S_mat, codebook, K_tilde, S, D);

  int score_total = B * S;
  int score_blocks = (score_total + kBlockSize - 1) / kBlockSize;
  score_dot_kernel<<<score_blocks, kBlockSize>>>(Q, K_tilde, scores, B, S, D);

  cudaFree(K_tilde);
}
