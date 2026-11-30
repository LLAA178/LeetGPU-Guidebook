#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {

constexpr int kThreads = 256;
constexpr int kMaxN = 262144;
constexpr double kTwoPi = 6.283185307179586476925286766559;

// 4.0 MiB static .bss for ping-pong Stockham stages
__device__ __align__(16) float2 g_ping[kMaxN];
__device__ __align__(16) float2 g_pong[kMaxN];

__global__ __launch_bounds__(kThreads) void load_interleaved_kernel(
    const float* __restrict__ signal,
    int n) {
    const int idx = blockIdx.x * kThreads + threadIdx.x;
    if (idx < n) {
        g_ping[idx] = make_float2(signal[2 * idx], signal[2 * idx + 1]);
    }
}

__global__ __launch_bounds__(kThreads) void store_interleaved_kernel(
    float* __restrict__ spectrum,
    int n,
    int final_slot) {
    const int idx = blockIdx.x * kThreads + threadIdx.x;
    if (idx < n) {
        const float2 v = (final_slot == 0) ? g_ping[idx] : g_pong[idx];
        spectrum[2 * idx] = v.x;
        spectrum[2 * idx + 1] = v.y;
    }
}

// Unblocked Stockham radix-2 stage (`half_n = N / 2` butterflies per stage)
__global__ __launch_bounds__(kThreads) void stockham_radix2_stage_kernel(int n,
                                                                         int m,
                                                                         int parity) {
    const int half_n = n >> 1;
    const int tid = blockIdx.x * kThreads + threadIdx.x;
    if (tid >= half_n) {
        return;
    }

    const float2* __restrict__ src = (parity == 0) ? g_ping : g_pong;
    float2* __restrict__ dst = (parity == 0) ? g_pong : g_ping;

    const int j = tid & (m - 1);
    const int p = tid / m;

    const float2 a = src[p * m + j];
    const float2 b = src[p * m + half_n + j];

    const float angle = static_cast<float>(-kTwoPi * static_cast<double>(j) /
                                           static_cast<double>(m << 1));
    float s, c;
    sincosf(angle, &s, &c);
    const float2 bw = make_float2(b.x * c - b.y * s, b.x * s + b.y * c);

    const int dst_base = p * (m << 1) + j;
    dst[dst_base] = make_float2(a.x + bw.x, a.y + bw.y);
    dst[dst_base + m] = make_float2(a.x - bw.x, a.y - bw.y);
}

// Direct O(N^2) DFT fallback for non-power-of-2 lengths in baseline
__global__ __launch_bounds__(kThreads) void direct_dft_baseline_kernel(
    const float* __restrict__ signal,
    float* __restrict__ spectrum,
    int n) {
    const int k = blockIdx.x * kThreads + threadIdx.x;
    if (k >= n) {
        return;
    }

    double sum_re = 0.0;
    double sum_im = 0.0;
    const long long two_n = 2LL * static_cast<long long>(n);
    const double inv_n = -kTwoPi / static_cast<double>(n);

    for (int t = 0; t < n; ++t) {
        const long long prod_mod = (static_cast<long long>(k) * static_cast<long long>(t)) % two_n;
        const float angle = static_cast<float>(static_cast<double>(prod_mod) * inv_n);
        float s, c;
        sincosf(angle, &s, &c);
        const double xr = static_cast<double>(signal[2 * t]);
        const double xi = static_cast<double>(signal[2 * t + 1]);
        sum_re += xr * static_cast<double>(c) - xi * static_cast<double>(s);
        sum_im += xr * static_cast<double>(s) + xi * static_cast<double>(c);
    }

    spectrum[2 * k] = static_cast<float>(sum_re);
    spectrum[2 * k + 1] = static_cast<float>(sum_im);
}

}  // namespace

// signal and spectrum are device pointers
extern "C" void solve(const float* signal, float* spectrum, int N) {
    if (N <= 0) {
        return;
    }

    if (N == 1) {
        cudaMemcpyAsync(spectrum, signal, 2 * sizeof(float), cudaMemcpyDeviceToDevice);
        return;
    }

    if ((N & (N - 1)) == 0) {
        const unsigned full_blocks = static_cast<unsigned>((N + kThreads - 1) / kThreads);
        const unsigned half_blocks = static_cast<unsigned>(((N >> 1) + kThreads - 1) / kThreads);

        load_interleaved_kernel<<<full_blocks, kThreads>>>(signal, N);
        int parity = 0;
        for (int m = 1; m < N; m <<= 1) {
            stockham_radix2_stage_kernel<<<half_blocks, kThreads>>>(N, m, parity);
            parity ^= 1;
        }
        store_interleaved_kernel<<<full_blocks, kThreads>>>(spectrum, N, parity);
        return;
    }

    const unsigned blocks = static_cast<unsigned>((N + kThreads - 1) / kThreads);
    direct_dft_baseline_kernel<<<blocks, kThreads>>>(signal, spectrum, N);
}
