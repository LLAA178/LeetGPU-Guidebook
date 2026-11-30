#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace {

// Official constraints: 1 <= n_samples <= 100,000; 1 <= n_features <= 1,000.
// Packed lower-triangle Hessian + work vectors = ~4.82 MB static .bss (<= 10 MB limit).
constexpr int kMaxSamples = 100000;
constexpr int kMaxFeatures = 1000;
constexpr int kMaxPackedH = (kMaxFeatures * (kMaxFeatures + 1)) / 2;
constexpr int kBaseIters = 45;

constexpr double kL2Reg = 1.0e-6;
constexpr double kMinW = 1.0e-8;

__device__ double g_base_beta[kMaxFeatures];
__device__ double g_base_grad[kMaxFeatures];
__device__ double g_base_u[kMaxFeatures];
__device__ double g_base_H[kMaxPackedH];
__device__ double g_base_diff[kMaxSamples];
__device__ double g_base_w[kMaxSamples];

__device__ __forceinline__ int lt_idx(int r, int c) {
    return (r * (r + 1)) / 2 + c;
}

__device__ __forceinline__ double stable_sigmoid(double z) {
    if (z >= 0.0) {
        return 1.0 / (1.0 + exp(-z));
    }
    const double ez = exp(z);
    return ez / (1.0 + ez);
}

__global__ __launch_bounds__(256) void base_init_beta_kernel(int F) {
    const int j = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (j < F) {
        g_base_beta[j] = 0.0;
    }
}

__global__ __launch_bounds__(256) void base_forward_samples_kernel(
    const float* __restrict__ X,
    const float* __restrict__ y,
    int N,
    int F) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i >= N) {
        return;
    }
    double z = 0.0;
    const float* row = X + static_cast<size_t>(i) * static_cast<size_t>(F);
    for (int j = 0; j < F; ++j) {
        z += static_cast<double>(row[j]) * g_base_beta[j];
    }
    const double p = stable_sigmoid(z);
    const double w = fmax(p * (1.0 - p), kMinW);
    g_base_diff[i] = p - static_cast<double>(y[i]);
    g_base_w[i] = w;
}

__global__ __launch_bounds__(256) void base_grad_kernel(
    const float* __restrict__ X,
    int N,
    int F) {
    const int j = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (j >= F) {
        return;
    }
    double sum = 0.0;
    for (int i = 0; i < N; ++i) {
        sum += static_cast<double>(X[static_cast<size_t>(i) * F + j]) * g_base_diff[i];
    }
    g_base_grad[j] = sum + kL2Reg * g_base_beta[j];
}

__global__ __launch_bounds__(256) void base_hessian_kernel(
    const float* __restrict__ X,
    int N,
    int F,
    int num_lower) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= num_lower) {
        return;
    }
    // Invert triangular index `idx = r*(r+1)/2 + c` (`0 <= c <= r < F`)
    int r = static_cast<int>((sqrt(8.0 * static_cast<double>(idx) + 1.0) - 1.0) * 0.5);
    while ((r * (r + 1)) / 2 > idx) --r;
    while (((r + 1) * (r + 2)) / 2 <= idx) ++r;
    const int c = idx - (r * (r + 1)) / 2;

    double sum = 0.0;
    for (int i = 0; i < N; ++i) {
        const double xr = static_cast<double>(X[static_cast<size_t>(i) * F + r]);
        const double xc = static_cast<double>(X[static_cast<size_t>(i) * F + c]);
        sum += xr * xc * g_base_w[i];
    }
    if (r == c) {
        sum += kL2Reg;
    }
    g_base_H[idx] = sum;
}

__global__ __launch_bounds__(256) void base_cholesky_update_kernel(
    float* __restrict__ beta_out,
    int F,
    bool write_out) {
    __shared__ double s_inv_diag;
    __shared__ double s_sum[256];
    const int tid = static_cast<int>(threadIdx.x);

    for (int k = 0; k < F; ++k) {
        if (tid == 0) {
            const double diag = fmax(g_base_H[lt_idx(k, k)], 1.0e-18);
            const double lkk = sqrt(diag);
            g_base_H[lt_idx(k, k)] = lkk;
            s_inv_diag = 1.0 / lkk;
        }
        __syncthreads();

        const double inv_d = s_inv_diag;
        for (int i = k + 1 + tid; i < F; i += 256) {
            g_base_H[lt_idx(i, k)] *= inv_d;
        }
        __syncthreads();

        const int rem = F - (k + 1);
        const int rem_pairs = (rem * (rem + 1)) / 2;
        for (int p = tid; p < rem_pairs; p += 256) {
            int rl = static_cast<int>((sqrt(8.0 * static_cast<double>(p) + 1.0) - 1.0) * 0.5);
            while ((rl * (rl + 1)) / 2 > p) --rl;
            while (((rl + 1) * (rl + 2)) / 2 <= p) ++rl;
            const int cl = p - (rl * (rl + 1)) / 2;
            const int r = k + 1 + rl;
            const int c = k + 1 + cl;
            g_base_H[lt_idx(r, c)] -= g_base_H[lt_idx(r, k)] * g_base_H[lt_idx(c, k)];
        }
        __syncthreads();
    }

    // Forward substitution: L * u = grad
    for (int i = 0; i < F; ++i) {
        double part = 0.0;
        for (int j = tid; j < i; j += 256) {
            part += g_base_H[lt_idx(i, j)] * g_base_u[j];
        }
        s_sum[tid] = part;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off) s_sum[tid] += s_sum[tid + off];
            __syncthreads();
        }
        if (tid == 0) {
            g_base_u[i] = (g_base_grad[i] - s_sum[0]) / g_base_H[lt_idx(i, i)];
        }
        __syncthreads();
    }

    // Backward substitution: L^T * delta = u (store delta into g_base_u)
    for (int i = F - 1; i >= 0; --i) {
        double part = 0.0;
        for (int j = i + 1 + tid; j < F; j += 256) {
            part += g_base_H[lt_idx(j, i)] * g_base_u[j];
        }
        s_sum[tid] = part;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off) s_sum[tid] += s_sum[tid + off];
            __syncthreads();
        }
        if (tid == 0) {
            const double delta_i = (g_base_u[i] - s_sum[0]) / g_base_H[lt_idx(i, i)];
            g_base_u[i] = delta_i;
            g_base_beta[i] -= delta_i;
        }
        __syncthreads();
    }

    if (write_out) {
        for (int j = tid; j < F; j += 256) {
            beta_out[j] = static_cast<float>(g_base_beta[j]);
        }
    }
}

}  // namespace

extern "C" void solve(const float* X, const float* y, float* beta,
                      int n_samples, int n_features) {
    if (n_samples <= 0 || n_features <= 0) {
        return;
    }

    const unsigned int f_blocks = static_cast<unsigned int>((n_features + 255) / 256);
    const unsigned int n_blocks = static_cast<unsigned int>((n_samples + 255) / 256);
    const int num_lower = (n_features * (n_features + 1)) / 2;
    const unsigned int h_blocks = static_cast<unsigned int>((num_lower + 255) / 256);

    base_init_beta_kernel<<<f_blocks, 256>>>(n_features);

    for (int it = 0; it < kBaseIters; ++it) {
        base_forward_samples_kernel<<<n_blocks, 256>>>(X, y, n_samples, n_features);
        base_grad_kernel<<<f_blocks, 256>>>(X, n_samples, n_features);
        base_hessian_kernel<<<h_blocks, 256>>>(X, n_samples, n_features, num_lower);
        base_cholesky_update_kernel<<<1, 256>>>(beta, n_features, it + 1 == kBaseIters);
    }
}
