#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {

constexpr int kThreads = 256;
constexpr int kMaxLen = 4096;
constexpr float kTwoPi = 6.28318530717958647692f;

__device__ __forceinline__ bool is_pow2_dev(int x) {
    return x > 0 && (x & (x - 1)) == 0;
}

__device__ __forceinline__ float2 cpx_add(float2 a, float2 b) {
    return make_float2(a.x + b.x, a.y + b.y);
}

__device__ __forceinline__ float2 cpx_sub(float2 a, float2 b) {
    return make_float2(a.x - b.x, a.y - b.y);
}

__device__ __forceinline__ float2 cpx_mul(float2 a, float2 b) {
    return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// Shared-memory Radix-2 Cooley-Tukey FFT for power-of-2 `L <= 4096`
__device__ void radix2_fft_smem(float2* s_data, int L) {
    const int tid = threadIdx.x;
    int log_l = 0;
    while ((1 << log_l) < L) {
        ++log_l;
    }

    // Bit-reversal permutation
    for (int i = tid; i < L; i += kThreads) {
        unsigned int rev = 0;
        unsigned int x = static_cast<unsigned int>(i);
        for (int b = 0; b < log_l; ++b) {
            rev = (rev << 1) | (x & 1u);
            x >>= 1;
        }
        if (static_cast<int>(rev) > i) {
            const float2 tmp = s_data[i];
            s_data[i] = s_data[rev];
            s_data[rev] = tmp;
        }
    }
    __syncthreads();

    for (int len = 2; len <= L; len <<= 1) {
        const int half = len >> 1;
        const int total_bfly = L >> 1;
        const float base_ang = -kTwoPi / static_cast<float>(len);
        for (int b = tid; b < total_bfly; b += kThreads) {
            const int group = b / half;
            const int j = b - group * half;
            const int idx0 = group * len + j;
            const int idx1 = idx0 + half;
            float s_ang = 0.0f;
            float c_ang = 1.0f;
            sincosf(base_ang * static_cast<float>(j), &s_ang, &c_ang);
            const float2 w = make_float2(c_ang, s_ang);
            const float2 u = s_data[idx0];
            const float2 v = cpx_mul(s_data[idx1], w);
            s_data[idx0] = cpx_add(u, v);
            s_data[idx1] = cpx_sub(u, v);
        }
        __syncthreads();
    }
}

// Direct O(L^2) shared-memory DFT fallback for non-power-of-2 `L` in baseline
__device__ void direct_dft_smem(float2* s_buf, int L) {
    const int tid = threadIdx.x;
    const double scale = -6.283185307179586476925286766559 / static_cast<double>(L);

    float2 local_out[16];
    int count = 0;
    for (int k = tid; k < L; k += kThreads) {
        double re = 0.0;
        double im = 0.0;
        for (int n = 0; n < L; ++n) {
            const int64_t prod = (static_cast<int64_t>(k) * static_cast<int64_t>(n)) % L;
            const float ang = static_cast<float>(scale * static_cast<double>(prod));
            float sn = 0.0f;
            float cs = 1.0f;
            sincosf(ang, &sn, &cs);
            const float2 x = s_buf[n];
            re += static_cast<double>(x.x * cs - x.y * sn);
            im += static_cast<double>(x.x * sn + x.y * cs);
        }
        local_out[count++] = make_float2(static_cast<float>(re), static_cast<float>(im));
    }
    __syncthreads();

    int idx = 0;
    for (int k = tid; k < L; k += kThreads) {
        s_buf[k] = local_out[idx++];
    }
    __syncthreads();
}

__global__ __launch_bounds__(kThreads) void fft2d_base_rows_kernel(
    const float* __restrict__ signal,
    float* __restrict__ spectrum,
    int M,
    int N) {
    __shared__ float2 s_buf[kMaxLen];

    const int row = blockIdx.x;
    if (row >= M) {
        return;
    }
    const int tid = threadIdx.x;
    const size_t row_base = static_cast<size_t>(row) * static_cast<size_t>(N) * 2u;

    for (int c = tid; c < N; c += kThreads) {
        s_buf[c] = make_float2(signal[row_base + 2 * c], signal[row_base + 2 * c + 1]);
    }
    __syncthreads();

    if (N > 1) {
        if (is_pow2_dev(N)) {
            radix2_fft_smem(s_buf, N);
        } else {
            direct_dft_smem(s_buf, N);
        }
    }

    for (int c = tid; c < N; c += kThreads) {
        spectrum[row_base + 2 * c] = s_buf[c].x;
        spectrum[row_base + 2 * c + 1] = s_buf[c].y;
    }
}

__global__ __launch_bounds__(kThreads) void fft2d_base_cols_kernel(
    float* __restrict__ spectrum,
    int M,
    int N) {
    __shared__ float2 s_buf[kMaxLen];

    const int col = blockIdx.x;
    if (col >= N) {
        return;
    }
    const int tid = threadIdx.x;

    for (int r = tid; r < M; r += kThreads) {
        const size_t idx = (static_cast<size_t>(r) * static_cast<size_t>(N) + col) * 2u;
        s_buf[r] = make_float2(spectrum[idx], spectrum[idx + 1]);
    }
    __syncthreads();

    if (is_pow2_dev(M)) {
        radix2_fft_smem(s_buf, M);
    } else {
        direct_dft_smem(s_buf, M);
    }

    for (int r = tid; r < M; r += kThreads) {
        const size_t idx = (static_cast<size_t>(r) * static_cast<size_t>(N) + col) * 2u;
        spectrum[idx] = s_buf[r].x;
        spectrum[idx + 1] = s_buf[r].y;
    }
}

}  // namespace

// signal, spectrum are device pointers
extern "C" void solve(const float* signal, float* spectrum, int M, int N) {
    if (M <= 0 || N <= 0 || M > kMaxLen || N > kMaxLen) {
        return;
    }

    fft2d_base_rows_kernel<<<M, kThreads>>>(signal, spectrum, M, N);
    if (M > 1) {
        fft2d_base_cols_kernel<<<N, kThreads>>>(spectrum, M, N);
    }
}
