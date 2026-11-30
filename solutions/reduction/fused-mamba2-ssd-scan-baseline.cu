#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>

namespace {

constexpr int kThreads = 256;
constexpr int kMaxStateDim = 128;

__device__ __forceinline__ float softplus_f32(float u) {
    if (u > 20.0f) return u;
    if (u < -20.0f) return expf(u);
    return log1pf(expf(u));
}

__device__ __forceinline__ float silu_f32(float z) {
    return z / (1.0f + expf(-z));
}

// Baseline: 1 thread per independent (batch, head, head_dim_row) channel sequence
__global__ __launch_bounds__(kThreads) void fused_mamba2_ssd_baseline_kernel(
    const float* __restrict__ x,
    const float* __restrict__ dt,
    const float* __restrict__ dt_bias,
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* __restrict__ C,
    const float* __restrict__ D,
    const float* __restrict__ z,
    float* __restrict__ y,
    int batch,
    int seq_len,
    int num_heads,
    int head_dim,
    int num_groups,
    int state_dim) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_channels = batch * num_heads * head_dim;
    if (idx >= total_channels) {
        return;
    }

    const int p = idx % head_dim;
    const int bh = idx / head_dim;
    const int h = bh % num_heads;
    const int bi = bh / num_heads;

    const int heads_per_group = num_heads / num_groups;
    const int g = h / heads_per_group;

    const float bias_h = dt_bias[h];
    const float a_h = A[h];
    const float d_h = D[h];

    float state[kMaxStateDim];
    for (int n = 0; n < state_dim; ++n) {
        state[n] = 0.0f;
    }

    for (int t = 0; t < seq_len; ++t) {
        const size_t bth = (static_cast<size_t>(bi) * seq_len + t) * num_heads + h;
        const size_t x_idx = bth * static_cast<size_t>(head_dim) + p;
        const size_t bc_base =
            ((static_cast<size_t>(bi) * seq_len + t) * num_groups + g) *
            static_cast<size_t>(state_dim);

        const float delta = softplus_f32(dt[bth] + bias_h);
        const float decay = expf(delta * a_h);
        const float x_val = x[x_idx];
        const float xd = delta * x_val;

        float ssm = 0.0f;
        for (int n = 0; n < state_dim; ++n) {
            const float st = fmaf(decay, state[n], xd * B[bc_base + n]);
            state[n] = st;
            ssm = fmaf(st, C[bc_base + n], ssm);
        }

        const float z_val = z[x_idx];
        y[x_idx] = fmaf(d_h, x_val, ssm) * silu_f32(z_val);
    }
}

}  // namespace

// x, dt, dt_bias, A, B, C, D, z, y are device pointers
extern "C" void solve(const float* x, const float* dt, const float* dt_bias, const float* A,
                      const float* B, const float* C, const float* D, const float* z, float* y,
                      int batch, int seq_len, int num_heads, int head_dim, int num_groups,
                      int state_dim) {
    if (batch <= 0 || seq_len <= 0 || num_heads <= 0 || head_dim <= 0 || num_groups <= 0 ||
        state_dim <= 0) {
        return;
    }

    const int total_channels = batch * num_heads * head_dim;
    const int blocks = (total_channels + kThreads - 1) / kThreads;
    fused_mamba2_ssd_baseline_kernel<<<static_cast<unsigned>(blocks), kThreads>>>(
        x, dt, dt_bias, A, B, C, D, z, y, batch, seq_len, num_heads, head_dim, num_groups,
        state_dim);
}
