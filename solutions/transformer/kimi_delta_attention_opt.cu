#include <cuda_runtime.h>

namespace {

constexpr int kTileT = 16;

__device__ __forceinline__ float quarter_warp_sum(float val) {
  val += __shfl_xor_sync(0xffffffffu, val, 4, 8);
  val += __shfl_xor_sync(0xffffffffu, val, 2, 8);
  val += __shfl_xor_sync(0xffffffffu, val, 1, 8);
  return val;
}

__device__ __forceinline__ float warp_sum(float val) {
  val += __shfl_xor_sync(0xffffffffu, val, 16);
  val += __shfl_xor_sync(0xffffffffu, val, 8);
  val += __shfl_xor_sync(0xffffffffu, val, 4);
  val += __shfl_xor_sync(0xffffffffu, val, 2);
  val += __shfl_xor_sync(0xffffffffu, val, 1);
  return val;
}

// Fast path for d == 128:
// 128 threads = 16 quarter-warps (8 threads/column), 16 columns per block.
// Each thread holds 16 elements of S[:, j] in four float4 registers.
// Only 3 warp-shuffle steps per reduction and kTileT=16 steps per sync.
__global__ void kimi_delta_attention_d128_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    float* __restrict__ output,
    int seq_len) {
  constexpr int kD = 128;
  constexpr int kCols = 16;

  const int b = blockIdx.y;
  const int col_base = blockIdx.x * kCols;
  const int tid = threadIdx.x;  // 0..127
  const int g = tid >> 3;       // 0..15 (column index within block)
  const int lane = tid & 7;     // 0..7 (quarter-warp lane)

  __shared__ float4 Q_smem[kTileT][32];
  __shared__ float4 K_smem[kTileT][32];
  __shared__ float4 A_smem[kTileT][32];
  __shared__ float V_smem[kTileT][kCols];
  __shared__ float O_smem[kTileT][kCols];
  __shared__ float B_smem[kTileT];

  float4 s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 s1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 s2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 s3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  const int batch_seq_base = b * seq_len;
  const float4* Q4 = reinterpret_cast<const float4*>(Q);
  const float4* K4 = reinterpret_cast<const float4*>(K);
  const float4* A4 = reinterpret_cast<const float4*>(alpha);

  for (int t0 = 0; t0 < seq_len; t0 += kTileT) {
    const int steps = (t0 + kTileT <= seq_len) ? kTileT : (seq_len - t0);

    // Cooperative float4 loads of Q, K, alpha: 16 * 32 = 512 float4s across 128 threads.
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int idx = tid + p * 128;
      const int dt = idx >> 5;   // 0..15
      const int f4 = idx & 31;   // 0..31
      if (dt < steps) {
        const size_t row4 = (size_t)(batch_seq_base + t0 + dt) * 32 + f4;
        Q_smem[dt][f4] = Q4[row4];
        K_smem[dt][f4] = K4[row4];
        A_smem[dt][f4] = A4[row4];
      }
    }

    if (tid < steps) {
      B_smem[tid] = beta[batch_seq_base + t0 + tid];
    }

    // 16 * 16 = 256 floats of V across 128 threads.
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int idx = tid + p * 128;
      const int dt = idx >> 4;
      const int c = idx & 15;
      if (dt < steps) {
        V_smem[dt][c] = V[(size_t)(batch_seq_base + t0 + dt) * kD + col_base + c];
      }
    }

    __syncthreads();

    for (int dt = 0; dt < steps; ++dt) {
      const float4 a0 = A_smem[dt][lane];
      const float4 a1 = A_smem[dt][lane + 8];
      const float4 a2 = A_smem[dt][lane + 16];
      const float4 a3 = A_smem[dt][lane + 24];

      const float4 k0 = K_smem[dt][lane];
      const float4 k1 = K_smem[dt][lane + 8];
      const float4 k2 = K_smem[dt][lane + 16];
      const float4 k3 = K_smem[dt][lane + 24];

      const float4 q0 = Q_smem[dt][lane];
      const float4 q1 = Q_smem[dt][lane + 8];
      const float4 q2 = Q_smem[dt][lane + 16];
      const float4 q3 = Q_smem[dt][lane + 24];

      s0.x *= a0.x; s0.y *= a0.y; s0.z *= a0.z; s0.w *= a0.w;
      s1.x *= a1.x; s1.y *= a1.y; s1.z *= a1.z; s1.w *= a1.w;
      s2.x *= a2.x; s2.y *= a2.y; s2.z *= a2.z; s2.w *= a2.w;
      s3.x *= a3.x; s3.y *= a3.y; s3.z *= a3.z; s3.w *= a3.w;

      float kS = k0.x * s0.x + k0.y * s0.y + k0.z * s0.z + k0.w * s0.w +
                 k1.x * s1.x + k1.y * s1.y + k1.z * s1.z + k1.w * s1.w +
                 k2.x * s2.x + k2.y * s2.y + k2.z * s2.z + k2.w * s2.w +
                 k3.x * s3.x + k3.y * s3.y + k3.z * s3.z + k3.w * s3.w;
      kS = quarter_warp_sum(kS);

      const float delta = B_smem[dt] * (V_smem[dt][g] - kS);

      s0.x = fmaf(k0.x, delta, s0.x); s0.y = fmaf(k0.y, delta, s0.y);
      s0.z = fmaf(k0.z, delta, s0.z); s0.w = fmaf(k0.w, delta, s0.w);
      s1.x = fmaf(k1.x, delta, s1.x); s1.y = fmaf(k1.y, delta, s1.y);
      s1.z = fmaf(k1.z, delta, s1.z); s1.w = fmaf(k1.w, delta, s1.w);
      s2.x = fmaf(k2.x, delta, s2.x); s2.y = fmaf(k2.y, delta, s2.y);
      s2.z = fmaf(k2.z, delta, s2.z); s2.w = fmaf(k2.w, delta, s2.w);
      s3.x = fmaf(k3.x, delta, s3.x); s3.y = fmaf(k3.y, delta, s3.y);
      s3.z = fmaf(k3.z, delta, s3.z); s3.w = fmaf(k3.w, delta, s3.w);

      float o = q0.x * s0.x + q0.y * s0.y + q0.z * s0.z + q0.w * s0.w +
                q1.x * s1.x + q1.y * s1.y + q1.z * s1.z + q1.w * s1.w +
                q2.x * s2.x + q2.y * s2.y + q2.z * s2.z + q2.w * s2.w +
                q3.x * s3.x + q3.y * s3.y + q3.z * s3.z + q3.w * s3.w;
      o = quarter_warp_sum(o);

      if (lane == 0) {
        O_smem[dt][g] = o;
      }
    }

    __syncthreads();

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int idx = tid + p * 128;
      const int dt = idx >> 4;
      const int c = idx & 15;
      if (dt < steps) {
        output[(size_t)(batch_seq_base + t0 + dt) * kD + col_base + c] = O_smem[dt][c];
      }
    }
  }
}

// General path for any 1 <= d <= 128:
// 128 threads = 4 warps (32 threads/column), 4 columns per block.
__global__ void kimi_delta_attention_general_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    float* __restrict__ output,
    int seq_len,
    int d) {
  constexpr int kCols = 4;

  const int b = blockIdx.y;
  const int col_base = blockIdx.x * kCols;
  const int tid = threadIdx.x;  // 0..127
  const int warp_id = tid >> 5; // 0..3
  const int lane = tid & 31;    // 0..31
  const int j = col_base + warp_id;

  __shared__ float Q_smem[kTileT][128];
  __shared__ float K_smem[kTileT][128];
  __shared__ float A_smem[kTileT][128];
  __shared__ float V_smem[kTileT][kCols];
  __shared__ float O_smem[kTileT][kCols];
  __shared__ float B_smem[kTileT];

  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  const int batch_seq_base = b * seq_len;

  for (int t0 = 0; t0 < seq_len; t0 += kTileT) {
    const int steps = (t0 + kTileT <= seq_len) ? kTileT : (seq_len - t0);

    for (int dt = 0; dt < steps; ++dt) {
      const size_t row = (size_t)(batch_seq_base + t0 + dt) * d;
      if (tid < d) {
        Q_smem[dt][tid] = Q[row + tid];
        K_smem[dt][tid] = K[row + tid];
        A_smem[dt][tid] = alpha[row + tid];
      } else {
        Q_smem[dt][tid] = 0.0f;
        K_smem[dt][tid] = 0.0f;
        A_smem[dt][tid] = 0.0f;
      }
    }

    if (tid < steps) {
      B_smem[tid] = beta[batch_seq_base + t0 + tid];
    }

    if (tid < steps * kCols) {
      const int dt = tid >> 2;
      const int c = tid & 3;
      const int col = col_base + c;
      V_smem[dt][c] = (col < d) ? V[(size_t)(batch_seq_base + t0 + dt) * d + col] : 0.0f;
    }

    __syncthreads();

    if (j < d) {
      for (int dt = 0; dt < steps; ++dt) {
        const float a0 = A_smem[dt][lane];
        const float a1 = A_smem[dt][lane + 32];
        const float a2 = A_smem[dt][lane + 64];
        const float a3 = A_smem[dt][lane + 96];

        const float k0 = K_smem[dt][lane];
        const float k1 = K_smem[dt][lane + 32];
        const float k2 = K_smem[dt][lane + 64];
        const float k3 = K_smem[dt][lane + 96];

        const float q0 = Q_smem[dt][lane];
        const float q1 = Q_smem[dt][lane + 32];
        const float q2 = Q_smem[dt][lane + 64];
        const float q3 = Q_smem[dt][lane + 96];

        s0 *= a0;
        s1 *= a1;
        s2 *= a2;
        s3 *= a3;

        float kS = k0 * s0 + k1 * s1 + k2 * s2 + k3 * s3;
        kS = warp_sum(kS);

        const float delta = B_smem[dt] * (V_smem[dt][warp_id] - kS);

        s0 = fmaf(k0, delta, s0);
        s1 = fmaf(k1, delta, s1);
        s2 = fmaf(k2, delta, s2);
        s3 = fmaf(k3, delta, s3);

        float o = q0 * s0 + q1 * s1 + q2 * s2 + q3 * s3;
        o = warp_sum(o);

        if (lane == 0) {
          O_smem[dt][warp_id] = o;
        }
      }
    }

    __syncthreads();

    if (tid < steps * kCols) {
      const int dt = tid >> 2;
      const int c = tid & 3;
      const int col = col_base + c;
      if (col < d) {
        output[(size_t)(batch_seq_base + t0 + dt) * d + col] = O_smem[dt][c];
      }
    }
  }
}

}  // namespace

extern "C" void solve(const float* Q, const float* K, const float* V, const float* alpha,
                      const float* beta, float* output, int batch, int seq_len, int d) {
  if (batch <= 0 || seq_len <= 0 || d <= 0) return;
  if (d == 128) {
    dim3 grid(8, batch);
    dim3 block(128);
    kimi_delta_attention_d128_kernel<<<grid, block>>>(
        Q, K, V, alpha, beta, output, seq_len);
  } else {
    dim3 grid((d + 3) / 4, batch);
    dim3 block(128);
    kimi_delta_attention_general_kernel<<<grid, block>>>(
        Q, K, V, alpha, beta, output, seq_len, d);
  }
}
