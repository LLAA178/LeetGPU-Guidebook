#include <cuda_runtime.h>

#include <cmath>

namespace {

constexpr int kThreads = 256;

__global__ __launch_bounds__(kThreads) void adamw_weight_decay_kernel(
    float* __restrict__ params,
    int N,
    float decay_mul) {
    const int idx = blockIdx.x * kThreads + threadIdx.x;
    if (idx < N) {
        params[idx] *= decay_mul;
    }
}

__global__ __launch_bounds__(kThreads) void adamw_update_m_kernel(
    const float* __restrict__ grad,
    float* __restrict__ m,
    int N,
    float beta1,
    float one_minus_beta1) {
    const int idx = blockIdx.x * kThreads + threadIdx.x;
    if (idx < N) {
        m[idx] = beta1 * m[idx] + one_minus_beta1 * grad[idx];
    }
}

__global__ __launch_bounds__(kThreads) void adamw_update_v_kernel(
    const float* __restrict__ grad,
    float* __restrict__ v,
    int N,
    float beta2,
    float one_minus_beta2) {
    const int idx = blockIdx.x * kThreads + threadIdx.x;
    if (idx < N) {
        const float g = grad[idx];
        v[idx] = beta2 * v[idx] + one_minus_beta2 * (g * g);
    }
}

__global__ __launch_bounds__(kThreads) void adamw_apply_step_kernel(
    float* __restrict__ params,
    const float* __restrict__ m,
    const float* __restrict__ v,
    int N,
    float lr,
    float bc1,
    float bc2,
    float eps) {
    const int idx = blockIdx.x * kThreads + threadIdx.x;
    if (idx < N) {
        const float m_hat = m[idx] / bc1;
        const float v_hat = v[idx] / bc2;
        params[idx] -= lr * m_hat / (sqrtf(v_hat) + eps);
    }
}

}  // namespace

extern "C" void solve(float* params, const float* grad, float* m, float* v, int N, float lr,
                      float beta1, float beta2, float eps, float weight_decay, int t) {
    if (N <= 0 || t <= 0) {
        return;
    }

    const int blocks = (N + kThreads - 1) / kThreads;
    const float decay_mul = static_cast<float>(
        1.0 - static_cast<double>(lr) * static_cast<double>(weight_decay));
    const float one_minus_beta1 = static_cast<float>(1.0 - static_cast<double>(beta1));
    const float one_minus_beta2 = static_cast<float>(1.0 - static_cast<double>(beta2));
    const float bc1 = static_cast<float>(
        1.0 - std::pow(static_cast<double>(beta1), static_cast<double>(t)));
    const float bc2 = static_cast<float>(
        1.0 - std::pow(static_cast<double>(beta2), static_cast<double>(t)));

    adamw_weight_decay_kernel<<<blocks, kThreads>>>(params, N, decay_mul);
    adamw_update_m_kernel<<<blocks, kThreads>>>(grad, m, N, beta1, one_minus_beta1);
    adamw_update_v_kernel<<<blocks, kThreads>>>(grad, v, N, beta2, one_minus_beta2);
    adamw_apply_step_kernel<<<blocks, kThreads>>>(params, m, v, N, lr, bc1, bc2, eps);
}
