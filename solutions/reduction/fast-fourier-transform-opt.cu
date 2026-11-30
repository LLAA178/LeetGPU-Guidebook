#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {

constexpr int kThreads = 256;
constexpr int kMaxPadM = 524288;  // Max next_pow2(2 * N - 1) for N <= 262,144
constexpr float kPiF = 3.14159265358979323846f;
constexpr float kTwoPiF = 6.28318530717958647692f;
constexpr float kInvSqrt2 = 0.70710678118654752440f;

// Compact static .bss: 2 * 524,288 * 8 B = 8.00 MiB (<< 16 MB sandbox limit, zero dynamic allocation!)
__device__ __align__(16) float2 g_buf_a[kMaxPadM];
__device__ __align__(16) float2 g_buf_b[kMaxPadM];

__host__ __device__ __forceinline__ bool is_aligned_8b(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u;
}

__device__ __forceinline__ float2 cmul(float2 a, float2 b) {
    return make_float2(fmaf(-a.y, b.y, a.x * b.x), fmaf(a.x, b.y, a.y * b.x));
}

__device__ __forceinline__ float2 cadd(float2 a, float2 b) {
    return make_float2(a.x + b.x, a.y + b.y);
}

__device__ __forceinline__ float2 csub(float2 a, float2 b) {
    return make_float2(a.x - b.x, a.y - b.y);
}

__device__ __forceinline__ float2 mul_neg_i(float2 z) {
    return make_float2(z.y, -z.x);
}

// Pure-FP32 folded `[-pi, pi]` twiddle (zero FP64 ops, zero Payne-Hanek slow path!)
// Note: `|signed_rem| <= period/2 <= 262,144 < 2^24`, so `static_cast<float>(signed_rem)` is 0-ULP exact!
__device__ __forceinline__ float2 twiddle_neg_pow2(int prod_mod, int period_pow2, float inv_period) {
    int srem = prod_mod & (period_pow2 - 1);
    if (srem > (period_pow2 >> 1)) {
        srem -= period_pow2;
    }
    const float ang = -kTwoPiF * (static_cast<float>(srem) * inv_period);
    float s, c;
    sincosf(ang, &s, &c);
    return make_float2(c, s);
}

// Exact forward 8-point DFT butterfly in registers (zero trig calls!)
__device__ __forceinline__ void radix8_butterfly(float2 (&v)[8]) {
    const float2 e0 = cadd(v[0], v[4]);
    const float2 e1 = csub(v[0], v[4]);
    const float2 e2 = cadd(v[2], v[6]);
    const float2 e3 = mul_neg_i(csub(v[2], v[6]));

    const float2 X0 = cadd(e0, e2);
    const float2 X2 = csub(e0, e2);
    const float2 X1 = cadd(e1, e3);
    const float2 X3 = csub(e1, e3);

    const float2 o0 = cadd(v[1], v[5]);
    const float2 o1 = csub(v[1], v[5]);
    const float2 o2 = cadd(v[3], v[7]);
    const float2 o3 = mul_neg_i(csub(v[3], v[7]));

    const float2 Y0 = cadd(o0, o2);
    const float2 Y2 = mul_neg_i(csub(o0, o2));
    const float2 t1 = cadd(o1, o3);
    const float2 t3 = csub(o1, o3);

    const float2 Y1 = make_float2((t1.x + t1.y) * kInvSqrt2, (t1.y - t1.x) * kInvSqrt2);
    const float2 Y3 = make_float2((t3.y - t3.x) * kInvSqrt2, (-t3.x - t3.y) * kInvSqrt2);

    v[0] = cadd(X0, Y0);
    v[4] = csub(X0, Y0);
    v[1] = cadd(X1, Y1);
    v[5] = csub(X1, Y1);
    v[2] = cadd(X2, Y2);
    v[6] = csub(X2, Y2);
    v[3] = cadd(X3, Y3);
    v[7] = csub(X3, Y3);
}

// Precompute all 512 roots of unity in shared memory using just 1 `sincosf` per thread!
__device__ __forceinline__ void init_w512_smem(float2 s_w512[512]) {
    const int tid = static_cast<int>(threadIdx.x);  // 0..255
    const float ang = -kPiF * (static_cast<float>(tid) * (1.0f / 256.0f));
    float s, c;
    sincosf(ang, &s, &c);
    s_w512[tid] = make_float2(c, s);
    s_w512[tid + 256] = make_float2(-c, -s);
}

// ============================================================================
// Execute 4 independent 512-point forward FFTs in `s_fft[4][520]` (`16.25 KiB`)
// using `256` threads (`4` groups of `64` threads) + `s_w512[512]` (`4.0 KiB`)!
// - Zero `sincosf` calls and zero FP64 inside all 3 radix-8 stages!
// - `20.25 KiB` total shared memory -> 3 blocks (`768` threads = 75% occupancy)
//   per SM on T4 with zero register spills under `sm_52` PTX JIT!
// ============================================================================
__device__ __forceinline__ void fft512_4x_smem(float2 s_fft[4][520],
                                               const float2 s_w512[512]) {
    const int tid = static_cast<int>(threadIdx.x);
    const int grp = tid >> 6;  // 0..3
    const int t = tid & 63;    // 0..63

    // Stage 0: m = 1
    {
        float2 v[8];
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            v[q] = s_fft[grp][t + q * 64];
        }
        radix8_butterfly(v);
        __syncthreads();
        const int dst0 = t * 8;
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            s_fft[grp][dst0 + q] = v[q];
        }
        __syncthreads();
    }

    // Stage 1: m = 8 (`W_64^(q*j) = W_512^(8*q*j)`)
    {
        const int j = t & 7;
        const int p = t >> 3;
        float2 v[8];
        v[0] = s_fft[grp][p * 8 + j];
        #pragma unroll
        for (int q = 1; q < 8; ++q) {
            const float2 raw = s_fft[grp][p * 8 + q * 64 + j];
            v[q] = cmul(raw, s_w512[(q * j) << 3]);
        }
        radix8_butterfly(v);
        __syncthreads();
        const int dst1 = p * 64 + j;
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            s_fft[grp][dst1 + q * 8] = v[q];
        }
        __syncthreads();
    }

    // Stage 2: m = 64 (`W_512^(q*t)`)
    {
        float2 v[8];
        v[0] = s_fft[grp][t];
        #pragma unroll
        for (int q = 1; q < 8; ++q) {
            const float2 raw = s_fft[grp][q * 64 + t];
            v[q] = cmul(raw, s_w512[(q * t) & 511]);
        }
        radix8_butterfly(v);
        __syncthreads();
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            s_fft[grp][q * 64 + t] = v[q];
        }
        __syncthreads();
    }
}

// ============================================================================
// 1. Speed-of-Light 2-Launch Bailey 512x512 Radix-8 FFT for N == 262,144
// - Launch 1 (`<<<128, 256>>>`): 32-byte sector-aligned load of 4 cols x 512 rows
//   -> shared-twiddle 3-stage radix-8 512-FFT -> recurrent Bailey twiddle -> `g_buf_a`
//   (cuts `sincosf` calls per thread from 22 + FP64 down to 3 + zero FP64!).
// - Launch 2 (`<<<128, 256>>>`): coalesced load of 4 rows x 512 cols from `g_buf_a`
//   -> shared-twiddle 512-FFT (`1` `sincosf` per thread!) -> 32B-aligned write!
// ============================================================================
__global__ __launch_bounds__(kThreads) void fft_262k_bailey_pass1_kernel(
    const float* __restrict__ signal,
    bool aligned_sig) {
    __shared__ float2 s_fft[4][520];
    __shared__ float2 s_w512[512];

    init_w512_smem(s_w512);

    const int tid = static_cast<int>(threadIdx.x);
    const int col_base = static_cast<int>(blockIdx.x) * 4;
    const int load_r = tid >> 2;  // 0..63
    const int load_c = tid & 3;   // 0..3

    if (aligned_sig) {
        const float2* __restrict__ sig2 = reinterpret_cast<const float2*>(signal);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int n1 = u * 64 + load_r;
            s_fft[load_c][n1] = __ldg(&sig2[(n1 << 9) + col_base + load_c]);
        }
    } else {
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int n1 = u * 64 + load_r;
            const size_t base = (static_cast<size_t>(n1 << 9) + col_base + load_c) << 1;
            s_fft[load_c][n1] = make_float2(__ldg(&signal[base]), __ldg(&signal[base + 1]));
        }
    }
    __syncthreads();

    fft512_4x_smem(s_fft, s_w512);

    // `k1 = u * 64 + load_r`, `n0 = col_base + load_c`:
    // `load_r * n0 <= 63 * 511 = 32,193`, so `ang0` and `ang_step` are both in `(-0.79, 0]`!
    const int n0 = col_base + load_c;
    const float ang0 = -kTwoPiF * (static_cast<float>(load_r * n0) * (1.0f / 262144.0f));
    const float ang_step = -kTwoPiF * (static_cast<float>(n0) * (1.0f / 4096.0f));
    float s0, c0, ss, cs;
    sincosf(ang0, &s0, &c0);
    sincosf(ang_step, &ss, &cs);
    float2 tw = make_float2(c0, s0);
    const float2 step_tw = make_float2(cs, ss);

    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int k1 = u * 64 + load_r;
        g_buf_a[(k1 << 9) + n0] = cmul(s_fft[load_c][k1], tw);
        tw = cmul(tw, step_tw);
    }
}

__global__ __launch_bounds__(kThreads) void fft_262k_bailey_pass2_kernel(
    float* __restrict__ spectrum,
    bool aligned_spec) {
    __shared__ float2 s_fft[4][520];
    __shared__ float2 s_w512[512];

    init_w512_smem(s_w512);

    const int tid = static_cast<int>(threadIdx.x);
    const int row_base = static_cast<int>(blockIdx.x) * 4;

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        s_fft[r][tid] = g_buf_a[((row_base + r) << 9) + tid];
        s_fft[r][tid + 256] = g_buf_a[((row_base + r) << 9) + tid + 256];
    }
    __syncthreads();

    fft512_4x_smem(s_fft, s_w512);

    const int wr_k0_off = tid >> 2;  // 0..63
    const int wr_r = tid & 3;        // 0..3
    if (aligned_spec) {
        float2* __restrict__ spec2 = reinterpret_cast<float2*>(spectrum);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int k0 = u * 64 + wr_k0_off;
            spec2[(k0 << 9) + row_base + wr_r] = s_fft[wr_r][k0];
        }
    } else {
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int k0 = u * 64 + wr_k0_off;
            const float2 v = s_fft[wr_r][k0];
            const size_t base = (static_cast<size_t>(k0 << 9) + row_base + wr_r) << 1;
            spectrum[base] = v.x;
            spectrum[base + 1] = v.y;
        }
    }
}

// ============================================================================
// 2. Single-Block Shared-Memory Stockham Radix-2 FFT for Power-of-2 `2 <= N <= 1024`
// ============================================================================
__global__ __launch_bounds__(kThreads) void fft_pow2_le1024_single_block_kernel(
    const float* __restrict__ ext_in,
    float* __restrict__ ext_out,
    int n,
    int src_mode,
    int dst_mode) {
    __shared__ float2 s_buf[2][1024];
    __shared__ float2 s_w512[512];

    init_w512_smem(s_w512);

    const int tid = static_cast<int>(threadIdx.x);
    const int half_n = n >> 1;

    for (int i = tid; i < n; i += kThreads) {
        if (src_mode == 0) {
            s_buf[0][i] = make_float2(__ldg(&ext_in[2 * i]), __ldg(&ext_in[2 * i + 1]));
        } else if (src_mode == 1) {
            s_buf[0][i] = g_buf_a[i];
        } else {
            s_buf[0][i] = g_buf_b[i];
        }
    }
    __syncthreads();

    int cur = 0;
    for (int m = 1; m < n; m <<= 1) {
        const int nxt = cur ^ 1;
        const int tw_shift = 512 / m;  // `W_(2m)^j = W_1024^(j * (512/m))`
        for (int idx = tid; idx < half_n; idx += kThreads) {
            const int j = idx & (m - 1);
            const int p = idx / m;
            const float2 a = s_buf[cur][p * m + j];
            const float2 b = s_buf[cur][p * m + half_n + j];
            float2 w;
            if (m < 512) {
                w = s_w512[(j * (tw_shift >> 1)) & 511];
            } else {
                // m == 512 (`n == 1024`): angle = -pi * j / 512
                const float ang = -kPiF * (static_cast<float>(j) * (1.0f / 512.0f));
                float s, c;
                sincosf(ang, &s, &c);
                w = make_float2(c, s);
            }
            const float2 bw = cmul(b, w);
            const int dst_idx = p * (m << 1) + j;
            s_buf[nxt][dst_idx] = cadd(a, bw);
            s_buf[nxt][dst_idx + m] = csub(a, bw);
        }
        cur = nxt;
        __syncthreads();
    }

    for (int i = tid; i < n; i += kThreads) {
        const float2 v = s_buf[cur][i];
        if (dst_mode == 0) {
            ext_out[2 * i] = v.x;
            ext_out[2 * i + 1] = v.y;
        } else if (dst_mode == 1) {
            g_buf_a[i] = v;
        } else {
            g_buf_b[i] = v;
        }
    }
}

// ============================================================================
// 3. General 2-Step Bailey Power-of-2 FFT for `2048 <= M <= 524,288` (`M = R * 512`)
// ============================================================================
__global__ __launch_bounds__(kThreads) void bailey_general_col_pass1_kernel(
    const float* __restrict__ ext_in,
    int m_total,
    float inv_m_total,
    int rows_r,
    int src_mode,
    int dst_buf) {
    __shared__ float2 s_col[2][1024];
    __shared__ float2 s_w512[512];

    init_w512_smem(s_w512);

    const int tid = static_cast<int>(threadIdx.x);
    const int n0 = static_cast<int>(blockIdx.x);
    const int half_r = rows_r >> 1;
    const float2* __restrict__ src_arr = (src_mode == 1) ? g_buf_a : g_buf_b;
    float2* __restrict__ dst_arr = (dst_buf == 1) ? g_buf_a : g_buf_b;

    for (int r = tid; r < rows_r; r += kThreads) {
        const int idx = (r << 9) + n0;
        if (src_mode == 0) {
            s_col[0][r] = make_float2(__ldg(&ext_in[2 * idx]), __ldg(&ext_in[2 * idx + 1]));
        } else {
            s_col[0][r] = src_arr[idx];
        }
    }
    __syncthreads();

    int cur = 0;
    for (int m = 1; m < rows_r; m <<= 1) {
        const int nxt = cur ^ 1;
        const int tw_step = 256 / m;
        for (int idx = tid; idx < half_r; idx += kThreads) {
            const int j = idx & (m - 1);
            const int p = idx / m;
            const float2 a = s_col[cur][p * m + j];
            const float2 b = s_col[cur][p * m + half_r + j];
            float2 w;
            if (m < 512) {
                w = s_w512[(j * tw_step) & 511];
            } else {
                const float ang = -kPiF * (static_cast<float>(j) * (1.0f / 512.0f));
                float s, c;
                sincosf(ang, &s, &c);
                w = make_float2(c, s);
            }
            const float2 bw = cmul(b, w);
            const int dst_idx = p * (m << 1) + j;
            s_col[nxt][dst_idx] = cadd(a, bw);
            s_col[nxt][dst_idx + m] = csub(a, bw);
        }
        cur = nxt;
        __syncthreads();
    }

    for (int k1 = tid; k1 < rows_r; k1 += kThreads) {
        const float2 tw = twiddle_neg_pow2(k1 * n0, m_total, inv_m_total);
        dst_arr[(k1 << 9) + n0] = cmul(s_col[cur][k1], tw);
    }
}

__global__ __launch_bounds__(kThreads) void bailey_general_row512_pass2_kernel(
    float* __restrict__ ext_out,
    int rows_r,
    int src_buf,
    int dst_mode,
    bool do_transpose) {
    __shared__ float2 s_fft[4][520];
    __shared__ float2 s_w512[512];

    init_w512_smem(s_w512);

    const int tid = static_cast<int>(threadIdx.x);
    const int row_base = static_cast<int>(blockIdx.x) * 4;
    const float2* __restrict__ src_arr = (src_buf == 1) ? g_buf_a : g_buf_b;
    float2* __restrict__ dst_arr = (dst_mode == 1) ? g_buf_a : g_buf_b;

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int k1 = row_base + r;
        if (k1 < rows_r) {
            s_fft[r][tid] = src_arr[(k1 << 9) + tid];
            s_fft[r][tid + 256] = src_arr[(k1 << 9) + tid + 256];
        } else {
            s_fft[r][tid] = make_float2(0.0f, 0.0f);
            s_fft[r][tid + 256] = make_float2(0.0f, 0.0f);
        }
    }
    __syncthreads();

    fft512_4x_smem(s_fft, s_w512);

    if (!do_transpose) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int k1 = row_base + r;
            if (k1 < rows_r) {
                dst_arr[(k1 << 9) + tid] = s_fft[r][tid];
                dst_arr[(k1 << 9) + tid + 256] = s_fft[r][tid + 256];
            }
        }
        return;
    }

    const int wr_k0_off = tid >> 2;
    const int wr_r = tid & 3;
    const int k1 = row_base + wr_r;
    if (k1 < rows_r) {
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int k0 = u * 64 + wr_k0_off;
            const size_t out_idx = static_cast<size_t>(k0) * static_cast<size_t>(rows_r) + k1;
            const float2 v = s_fft[wr_r][k0];
            if (dst_mode == 0) {
                ext_out[2 * out_idx] = v.x;
                ext_out[2 * out_idx + 1] = v.y;
            } else {
                dst_arr[out_idx] = v;
            }
        }
    }
}

void run_pow2_dft_internal(const float* ext_in,
                           float* ext_out,
                           int m_len,
                           int src_mode,
                           int dst_mode,
                           bool do_transpose) {
    if (m_len <= 1024) {
        fft_pow2_le1024_single_block_kernel<<<1, kThreads>>>(
            ext_in, ext_out, m_len, src_mode, dst_mode);
        return;
    }

    const int rows_r = m_len >> 9;
    const int work_buf = (dst_mode == 2 && !do_transpose) ? 2 : 1;
    const float inv_m = 1.0f / static_cast<float>(m_len);
    bailey_general_col_pass1_kernel<<<512, kThreads>>>(
        ext_in, m_len, inv_m, rows_r, src_mode, work_buf);
    const unsigned row_blocks = static_cast<unsigned>((rows_r + 3) / 4);
    bailey_general_row512_pass2_kernel<<<row_blocks, kThreads>>>(
        ext_out, rows_r, work_buf, dst_mode, do_transpose);
}

// ============================================================================
// 4. Bluestein Chirp-Z Kernels for Arbitrary Non-Power-of-2 `N` (`3 <= N <= 262,143`)
// Folded `[-n, n]` integer modulo -> pure FP32 `[-pi, pi]` `sincosf` (`< 2e-7` err!)
// ============================================================================
__device__ __forceinline__ float2 bluestein_chirp_neg(int idx, int n) {
    const long long two_n = 2LL * static_cast<long long>(n);
    long long sq_mod = (static_cast<long long>(idx) * static_cast<long long>(idx)) % two_n;
    if (sq_mod > static_cast<long long>(n)) {
        sq_mod -= two_n;
    }
    const float ang = -kPiF * (static_cast<float>(static_cast<int>(sq_mod)) / static_cast<float>(n));
    float s, c;
    sincosf(ang, &s, &c);
    return make_float2(c, s);
}

__global__ __launch_bounds__(kThreads) void bluestein_init_ab_kernel(
    const float* __restrict__ signal,
    int n,
    int m_pad) {
    const int idx = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
    if (idx >= m_pad) {
        return;
    }

    if (idx < n) {
        const float2 w = bluestein_chirp_neg(idx, n);
        const float2 x = make_float2(__ldg(&signal[2 * idx]), __ldg(&signal[2 * idx + 1]));
        g_buf_a[idx] = cmul(x, w);
        g_buf_b[idx] = make_float2(w.x, -w.y);
    } else {
        g_buf_a[idx] = make_float2(0.0f, 0.0f);
        const int mirror = m_pad - idx;
        if (mirror < n) {
            const float2 w = bluestein_chirp_neg(mirror, n);
            g_buf_b[idx] = make_float2(w.x, -w.y);
        } else {
            g_buf_b[idx] = make_float2(0.0f, 0.0f);
        }
    }
}

__global__ __launch_bounds__(kThreads) void bluestein_pointwise_conj_prod_kernel(int m_pad,
                                                                                 float inv_m) {
    const int idx = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
    if (idx < m_pad) {
        const float2 p = cmul(g_buf_a[idx], g_buf_b[idx]);
        g_buf_a[idx] = make_float2(p.x * inv_m, -p.y * inv_m);
    }
}

__global__ __launch_bounds__(kThreads) void bluestein_untranspose_to_b_kernel(int m_pad,
                                                                              int rows_r) {
    const int idx = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
    if (idx < m_pad) {
        const int k1 = idx >> 9;
        const int k0 = idx & 511;
        g_buf_b[k0 * rows_r + k1] = g_buf_a[idx];
    }
}

__global__ __launch_bounds__(kThreads) void bluestein_finalize_kernel(
    float* __restrict__ spectrum,
    int n,
    int src_buf) {
    const int k = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
    if (k < n) {
        const float2 r = (src_buf == 1) ? g_buf_a[k] : g_buf_b[k];
        const float2 conv_k = make_float2(r.x, -r.y);
        const float2 out = cmul(conv_k, bluestein_chirp_neg(k, n));
        spectrum[2 * k] = out.x;
        spectrum[2 * k + 1] = out.y;
    }
}

}  // namespace

// signal and spectrum are device pointers
extern "C" void solve(const float* signal, float* spectrum, int N) {
    if (N <= 0) {
        return;
    }

    if (N == 1) {
        if (signal != spectrum) {
            cudaMemcpyAsync(spectrum, signal, 2 * sizeof(float), cudaMemcpyDeviceToDevice);
        }
        return;
    }

    if (N == 262144) {
        fft_262k_bailey_pass1_kernel<<<128, kThreads>>>(signal, is_aligned_8b(signal));
        fft_262k_bailey_pass2_kernel<<<128, kThreads>>>(spectrum, is_aligned_8b(spectrum));
        return;
    }

    if ((N & (N - 1)) == 0) {
        run_pow2_dft_internal(signal, spectrum, N, 0, 0, true);
        return;
    }

    int m_pad = 1;
    while (m_pad < 2 * N - 1) {
        m_pad <<= 1;
    }
    const unsigned m_blocks = static_cast<unsigned>((m_pad + 255) / 256);
    const unsigned n_blocks = static_cast<unsigned>((N + 255) / 256);
    const float inv_m = 1.0f / static_cast<float>(m_pad);

    bluestein_init_ab_kernel<<<m_blocks, kThreads>>>(signal, N, m_pad);

    if (m_pad <= 1024) {
        run_pow2_dft_internal(nullptr, nullptr, m_pad, 1, 1, true);
        run_pow2_dft_internal(nullptr, nullptr, m_pad, 2, 2, true);
        bluestein_pointwise_conj_prod_kernel<<<m_blocks, kThreads>>>(m_pad, inv_m);
        run_pow2_dft_internal(nullptr, nullptr, m_pad, 1, 1, true);
        bluestein_finalize_kernel<<<n_blocks, kThreads>>>(spectrum, N, 1);
    } else {
        run_pow2_dft_internal(nullptr, nullptr, m_pad, 1, 1, false);
        run_pow2_dft_internal(nullptr, nullptr, m_pad, 2, 2, false);
        bluestein_pointwise_conj_prod_kernel<<<m_blocks, kThreads>>>(m_pad, inv_m);
        const int rows_r = m_pad >> 9;
        bluestein_untranspose_to_b_kernel<<<m_blocks, kThreads>>>(m_pad, rows_r);
        bailey_general_col_pass1_kernel<<<512, kThreads>>>(nullptr, m_pad, inv_m, rows_r, 2, 1);
        bailey_general_row512_pass2_kernel<<<static_cast<unsigned>((rows_r + 3) / 4), kThreads>>>(
            nullptr, rows_r, 1, 2, true);
        bluestein_finalize_kernel<<<n_blocks, kThreads>>>(spectrum, N, 2);
    }
}
