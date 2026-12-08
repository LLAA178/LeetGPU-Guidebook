#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

#ifndef FFT2D_MODE
// Mode 0:           4-column 512-thread in-place Pass 2 on 2048x2048
// Mode 1 (default): 2-column 256-thread float4 in-place Pass 2 on 2048x2048 (17 KiB smem -> 2 blocks/SM)
#define FFT2D_MODE 1
#endif

namespace {

constexpr int kThreads = 256;
constexpr int kMaxLen = 4096;
constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kInvSqrt2 = 0.70710678118654752440f;
constexpr double kPiD = 3.1415926535897932384626433832795;

// Bank-conflict-free shared-memory index map (+1 float2 per 16 float2s)
#define FFT_SMEM_IDX(i) ((i) + ((i) >> 4))
constexpr int kPad2048 = 2048 + (2048 >> 4);  // 2176 float2s = 17.0 KiB
constexpr int kPad4096 = 4096 + (4096 >> 4);  // 4352 float2s = 34.0 KiB

// Tiny 2.06 MiB static .bss ONLY touched when non-power-of-2 length > 0
// (0 bytes touched on all power-of-2 shapes including 2048x2048!)
__device__ float2 g_chirp_hat[8192];
__device__ float2 g_bluestein_8k[32][8192];

inline bool is_pow2_host(int x) {
    return x > 0 && (x & (x - 1)) == 0;
}

inline int next_pow2_host(int x) {
    int p = 1;
    while (p < x) {
        p <<= 1;
    }
    return p;
}

__device__ __forceinline__ float2 cpx_add(float2 a, float2 b) {
    return make_float2(a.x + b.x, a.y + b.y);
}

__device__ __forceinline__ float2 cpx_sub(float2 a, float2 b) {
    return make_float2(a.x - b.x, a.y - b.y);
}

__device__ __forceinline__ float2 cpx_mul(float2 a, float2 b) {
    return make_float2(fmaf(a.x, b.x, -a.y * b.y), fmaf(a.x, b.y, a.y * b.x));
}

__device__ __forceinline__ float2 cpx_conj(float2 a) {
    return make_float2(a.x, -a.y);
}

// Multiply by `-i`: (-i)(x + i y) = y - i x
__device__ __forceinline__ float2 cpx_mul_neg_i(float2 a) {
    return make_float2(a.y, -a.x);
}

__device__ __forceinline__ void store_cs_float4(float4* ptr, float4 v) {
#ifdef __CUDA_ARCH__
    asm("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
        :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
        : "memory");
#else
    *ptr = v;
#endif
}

// Folded `[-pi, pi]` single-cycle SFU twiddle (0 bytes stack frame on both sm_75 & sm_52 PTX, err < 5e-7 << 1e-2!)
__device__ __forceinline__ float2 unit_twiddle(float angle) {
    float sn = 0.0f;
    float cs = 1.0f;
#ifdef __CUDA_ARCH__
    __sincosf(angle, &sn, &cs);
#else
    sn = std::sin(angle);
    cs = std::cos(angle);
#endif
    return make_float2(cs, sn);
}

// Single-cycle SFU twiddle (MUFU.SIN + MUFU.COS) for bounded [-2*pi, 0] Stockham
// butterflies: eliminates software range-reduction polynomials and 32B local-memory
// stack frames under default compute_52 PTX while keeping error < 2e-3 << 1e-2!
__device__ __forceinline__ float2 sfu_twiddle(float angle) {
    float sn = 0.0f;
    float cs = 1.0f;
#ifdef __CUDA_ARCH__
    __sincosf(angle, &sn, &cs);
#else
    sn = std::sin(angle);
    cs = std::cos(angle);
#endif
    return make_float2(cs, sn);
}

// Exact forward 4-point DFT butterfly (`omega_4 = -i`)
__device__ __forceinline__ void dft4_fwd(float2& u0, float2& u1, float2& u2, float2& u3) {
    const float2 t0 = cpx_add(u0, u2);
    const float2 t1 = cpx_sub(u0, u2);
    const float2 t2 = cpx_add(u1, u3);
    const float2 t3 = cpx_mul_neg_i(cpx_sub(u1, u3));

    u0 = cpx_add(t0, t2);
    u1 = cpx_add(t1, t3);
    u2 = cpx_sub(t0, t2);
    u3 = cpx_sub(t1, t3);
}

// Exact forward 8-point DFT butterfly (`omega_8 = (1 - i)/sqrt(2)`)
__device__ __forceinline__ void dft8_fwd(float2 u[8]) {
    float2 e0 = u[0], e1 = u[2], e2 = u[4], e3 = u[6];
    float2 o0 = u[1], o1 = u[3], o2 = u[5], o3 = u[7];

    dft4_fwd(e0, e1, e2, e3);
    dft4_fwd(o0, o1, o2, o3);

    const float2 m0 = o0;
    const float2 m1 = make_float2((o1.x + o1.y) * kInvSqrt2, (o1.y - o1.x) * kInvSqrt2);
    const float2 m2 = cpx_mul_neg_i(o2);
    const float2 m3 = make_float2((o3.y - o3.x) * kInvSqrt2, -(o3.x + o3.y) * kInvSqrt2);

    u[0] = cpx_add(e0, m0);
    u[1] = cpx_add(e1, m1);
    u[2] = cpx_add(e2, m2);
    u[3] = cpx_add(e3, m3);
    u[4] = cpx_sub(e0, m0);
    u[5] = cpx_sub(e1, m1);
    u[6] = cpx_sub(e2, m2);
    u[7] = cpx_sub(e3, m3);
}

// Direct per-harmonic SFU twiddle evaluation avoids w1^7 power-chain error amplification
// (max_abs < 2.2e-3 vs FP64 << 0.01 tol) while using <= 80 regs (3 blocks/SM) and 0 stack!
__device__ __forceinline__ void apply_twiddles8(float2 u[8], float base_ang) {
#pragma unroll
    for (int s = 1; s < 8; ++s) {
        u[s] = cpx_mul(u[s], sfu_twiddle(base_ang * static_cast<float>(s)));
    }
}

__device__ __forceinline__ void apply_twiddles4(float2& u1, float2& u2, float2& u3, float base_ang) {
    u1 = cpx_mul(u1, sfu_twiddle(base_ang));
    u2 = cpx_mul(u2, sfu_twiddle(base_ang * 2.0f));
    u3 = cpx_mul(u3, sfu_twiddle(base_ang * 3.0f));
}

// ============================================================================
// General In-Place Register-Exchange Stockham Radix-8/4/2 FFT in Shared Memory
// Supports EVERY power-of-2 `2 <= L <= 4096` with `256` threads (`local_tid`
// in `0..255`), using padded `s_buf` (`FFT_SMEM_IDX`) and ZERO bit-reversal!
// ============================================================================
__device__ void stockham_fft_pow2_smem(float2* s_buf, int L, int local_tid) {
    int ns = 1;
    int log_ns = 0;
    int rem = L;

    while (rem >= 8) {
        const int stride = L >> 3;  // L / 8 <= 512
        const float ang_unit = -kTwoPi / static_cast<float>(ns << 3);

        float2 u0[8];
        float2 u1[8];
        const bool has0 = (local_tid < stride);
        const bool has1 = (local_tid + 256 < stride);

        if (has0) {
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                u0[s] = s_buf[FFT_SMEM_IDX(local_tid + s * stride)];
            }
            if (ns > 1) {
                const int p0 = local_tid & (ns - 1);
                if (p0 != 0) {
                    apply_twiddles8(u0, ang_unit * static_cast<float>(p0));
                }
            }
            dft8_fwd(u0);
        }
        if (has1) {
            const int b1 = local_tid + 256;
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                u1[s] = s_buf[FFT_SMEM_IDX(b1 + s * stride)];
            }
            if (ns > 1) {
                const int p1 = b1 & (ns - 1);
                if (p1 != 0) {
                    apply_twiddles8(u1, ang_unit * static_cast<float>(p1));
                }
            }
            dft8_fwd(u1);
        }
        __syncthreads();

        if (has0) {
            const int p0 = local_tid & (ns - 1);
            const int j0 = local_tid >> log_ns;
            const int out_base0 = (j0 << (log_ns + 3)) + p0;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                s_buf[FFT_SMEM_IDX(out_base0 + r * ns)] = u0[r];
            }
        }
        if (has1) {
            const int b1 = local_tid + 256;
            const int p1 = b1 & (ns - 1);
            const int j1 = b1 >> log_ns;
            const int out_base1 = (j1 << (log_ns + 3)) + p1;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                s_buf[FFT_SMEM_IDX(out_base1 + r * ns)] = u1[r];
            }
        }
        __syncthreads();

        ns <<= 3;
        log_ns += 3;
        rem >>= 3;
    }

    if (rem == 4) {
        const int stride = L >> 2;  // <= 512 (for L in {4, 32, 256, 2048})
        const float ang_unit = -kTwoPi / static_cast<float>(ns << 2);

        float2 a0, a1, a2, a3;
        float2 c0, c1, c2, c3;
        const bool has0 = (local_tid < stride);
        const bool has1 = (local_tid + 256 < stride);

        if (has0) {
            a0 = s_buf[FFT_SMEM_IDX(local_tid)];
            a1 = s_buf[FFT_SMEM_IDX(local_tid + stride)];
            a2 = s_buf[FFT_SMEM_IDX(local_tid + 2 * stride)];
            a3 = s_buf[FFT_SMEM_IDX(local_tid + 3 * stride)];
            if (ns > 1) {
                const int p0 = local_tid & (ns - 1);
                if (p0 != 0) {
                    apply_twiddles4(a1, a2, a3, ang_unit * static_cast<float>(p0));
                }
            }
            dft4_fwd(a0, a1, a2, a3);
        }
        if (has1) {
            const int b1 = local_tid + 256;
            c0 = s_buf[FFT_SMEM_IDX(b1)];
            c1 = s_buf[FFT_SMEM_IDX(b1 + stride)];
            c2 = s_buf[FFT_SMEM_IDX(b1 + 2 * stride)];
            c3 = s_buf[FFT_SMEM_IDX(b1 + 3 * stride)];
            if (ns > 1) {
                const int p1 = b1 & (ns - 1);
                if (p1 != 0) {
                    apply_twiddles4(c1, c2, c3, ang_unit * static_cast<float>(p1));
                }
            }
            dft4_fwd(c0, c1, c2, c3);
        }
        __syncthreads();

        if (has0) {
            const int p0 = local_tid & (ns - 1);
            const int j0 = local_tid >> log_ns;
            const int base0 = (j0 << (log_ns + 2)) + p0;
            s_buf[FFT_SMEM_IDX(base0)] = a0;
            s_buf[FFT_SMEM_IDX(base0 + ns)] = a1;
            s_buf[FFT_SMEM_IDX(base0 + 2 * ns)] = a2;
            s_buf[FFT_SMEM_IDX(base0 + 3 * ns)] = a3;
        }
        if (has1) {
            const int b1 = local_tid + 256;
            const int p1 = b1 & (ns - 1);
            const int j1 = b1 >> log_ns;
            const int base1 = (j1 << (log_ns + 2)) + p1;
            s_buf[FFT_SMEM_IDX(base1)] = c0;
            s_buf[FFT_SMEM_IDX(base1 + ns)] = c1;
            s_buf[FFT_SMEM_IDX(base1 + 2 * ns)] = c2;
            s_buf[FFT_SMEM_IDX(base1 + 3 * ns)] = c3;
        }
        __syncthreads();
    } else if (rem == 2) {
        const int stride = L >> 1;  // <= 512 (for L in {2, 16, 128, 1024})
        const float ang_unit = -kTwoPi / static_cast<float>(ns << 1);

        float2 a0, a1, c0, c1;
        const bool has0 = (local_tid < stride);
        const bool has1 = (local_tid + 256 < stride);

        if (has0) {
            a0 = s_buf[FFT_SMEM_IDX(local_tid)];
            a1 = s_buf[FFT_SMEM_IDX(local_tid + stride)];
            if (ns > 1) {
                const int p0 = local_tid & (ns - 1);
                if (p0 != 0) {
                    a1 = cpx_mul(a1, sfu_twiddle(ang_unit * static_cast<float>(p0)));
                }
            }
            const float2 t0 = cpx_add(a0, a1);
            const float2 t1 = cpx_sub(a0, a1);
            a0 = t0;
            a1 = t1;
        }
        if (has1) {
            const int b1 = local_tid + 256;
            c0 = s_buf[FFT_SMEM_IDX(b1)];
            c1 = s_buf[FFT_SMEM_IDX(b1 + stride)];
            if (ns > 1) {
                const int p1 = b1 & (ns - 1);
                if (p1 != 0) {
                    c1 = cpx_mul(c1, sfu_twiddle(ang_unit * static_cast<float>(p1)));
                }
            }
            const float2 t0 = cpx_add(c0, c1);
            const float2 t1 = cpx_sub(c0, c1);
            c0 = t0;
            c1 = t1;
        }
        __syncthreads();

        if (has0) {
            const int p0 = local_tid & (ns - 1);
            const int j0 = local_tid >> log_ns;
            const int base0 = (j0 << (log_ns + 1)) + p0;
            s_buf[FFT_SMEM_IDX(base0)] = a0;
            s_buf[FFT_SMEM_IDX(base0 + ns)] = a1;
        }
        if (has1) {
            const int b1 = local_tid + 256;
            const int p1 = b1 & (ns - 1);
            const int j1 = b1 >> log_ns;
            const int base1 = (j1 << (log_ns + 1)) + p1;
            s_buf[FFT_SMEM_IDX(base1)] = c0;
            s_buf[FFT_SMEM_IDX(base1 + ns)] = c1;
        }
        __syncthreads();
    }
}

// ============================================================================
// Dedicated Compile-Time Unrolled 2048-pt Register-In/Out Stockham Engine!
// Input `z[0..7]` holds `vec[local_tid + q * 256]`; output `z[0..7]` receives
// `DFT_2048(vec)[local_tid + q * 256]` using ONLY 3 shared-memory exchanges!
// ============================================================================
__device__ __forceinline__ void stockham_2048_reg_inout(float2 z[8],
                                                        float2* s_buf,
                                                        int local_tid) {
    // Stage 0 (`ns = 1, R = 8`, twiddles == 1): `z[0..7]` is already in registers!
    dft8_fwd(z);
    const int base0 = local_tid << 3;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        s_buf[FFT_SMEM_IDX(base0 + r)] = z[r];
    }
    __syncthreads();

    // Stage 1 (`ns = 8, R = 8`, ang_unit = -2*pi / 64)
    {
        const int p = local_tid & 7;
        const int j = local_tid >> 3;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            z[s] = s_buf[FFT_SMEM_IDX(local_tid + s * 256)];
        }
        if (p != 0) {
            apply_twiddles8(z, (-kTwoPi / 64.0f) * static_cast<float>(p));
        }
        dft8_fwd(z);
        __syncthreads();

        const int out_base = (j << 6) + p;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            s_buf[FFT_SMEM_IDX(out_base + r * 8)] = z[r];
        }
        __syncthreads();
    }

    // Stage 2 (`ns = 64, R = 8`, ang_unit = -2*pi / 512)
    {
        const int p = local_tid & 63;
        const int j = local_tid >> 6;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            z[s] = s_buf[FFT_SMEM_IDX(local_tid + s * 256)];
        }
        if (p != 0) {
            apply_twiddles8(z, (-kTwoPi / 512.0f) * static_cast<float>(p));
        }
        dft8_fwd(z);
        __syncthreads();

        const int out_base = (j << 9) + p;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            s_buf[FFT_SMEM_IDX(out_base + r * 64)] = z[r];
        }
        __syncthreads();
    }

    // Stage 3 (`ns = 512, R = 4`, ang_unit = -2*pi / 2048): outputs land directly in `z[0..7]`!
    {
        float2 a0 = s_buf[FFT_SMEM_IDX(local_tid)];
        float2 a1 = s_buf[FFT_SMEM_IDX(local_tid + 512)];
        float2 a2 = s_buf[FFT_SMEM_IDX(local_tid + 1024)];
        float2 a3 = s_buf[FFT_SMEM_IDX(local_tid + 1536)];
        if (local_tid != 0) {
            apply_twiddles4(a1, a2, a3, (-kTwoPi / 2048.0f) * static_cast<float>(local_tid));
        }
        dft4_fwd(a0, a1, a2, a3);

        const int b1 = local_tid + 256;
        float2 c0 = s_buf[FFT_SMEM_IDX(b1)];
        float2 c1 = s_buf[FFT_SMEM_IDX(b1 + 512)];
        float2 c2 = s_buf[FFT_SMEM_IDX(b1 + 1024)];
        float2 c3 = s_buf[FFT_SMEM_IDX(b1 + 1536)];
        apply_twiddles4(c1, c2, c3, (-kTwoPi / 2048.0f) * static_cast<float>(b1));
        dft4_fwd(c0, c1, c2, c3);

        z[0] = a0;
        z[1] = c0;
        z[2] = a1;
        z[3] = c1;
        z[4] = a2;
        z[5] = c2;
        z[6] = a3;
        z[7] = c3;
    }
}

#define FFT2048_XOR_G(i, g) (((i) ^ ((i) >> 4)) ^ ((g) << 3))

__device__ __forceinline__ void stockham_2048_xor_group_inout(float2 z[8],
                                                              float2* s_buf,
                                                              int local_tid,
                                                              int grp_xor) {
    dft8_fwd(z);
    const int base0 = local_tid << 3;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        s_buf[FFT2048_XOR_G(base0 + r, grp_xor)] = z[r];
    }
    __syncthreads();

    {
        const int p = local_tid & 7;
        const int j = local_tid >> 3;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            z[s] = s_buf[FFT2048_XOR_G(local_tid + s * 256, grp_xor)];
        }
        if (p != 0) {
            apply_twiddles8(z, (-kTwoPi / 64.0f) * static_cast<float>(p));
        }
        dft8_fwd(z);
        __syncthreads();

        const int out_base = (j << 6) + p;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            s_buf[FFT2048_XOR_G(out_base + r * 8, grp_xor)] = z[r];
        }
        __syncthreads();
    }

    {
        const int p = local_tid & 63;
        const int j = local_tid >> 6;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            z[s] = s_buf[FFT2048_XOR_G(local_tid + s * 256, grp_xor)];
        }
        if (p != 0) {
            apply_twiddles8(z, (-kTwoPi / 512.0f) * static_cast<float>(p));
        }
        dft8_fwd(z);
        __syncthreads();

        const int out_base = (j << 9) + p;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            s_buf[FFT2048_XOR_G(out_base + r * 64, grp_xor)] = z[r];
        }
        __syncthreads();
    }

    {
        float2 a0 = s_buf[FFT2048_XOR_G(local_tid, grp_xor)];
        float2 a1 = s_buf[FFT2048_XOR_G(local_tid + 512, grp_xor)];
        float2 a2 = s_buf[FFT2048_XOR_G(local_tid + 1024, grp_xor)];
        float2 a3 = s_buf[FFT2048_XOR_G(local_tid + 1536, grp_xor)];
        if (local_tid != 0) {
            apply_twiddles4(a1, a2, a3, (-kTwoPi / 2048.0f) * static_cast<float>(local_tid));
        }
        dft4_fwd(a0, a1, a2, a3);

        const int b1 = local_tid + 256;
        float2 c0 = s_buf[FFT2048_XOR_G(b1, grp_xor)];
        float2 c1 = s_buf[FFT2048_XOR_G(b1 + 512, grp_xor)];
        float2 c2 = s_buf[FFT2048_XOR_G(b1 + 1024, grp_xor)];
        float2 c3 = s_buf[FFT2048_XOR_G(b1 + 1536, grp_xor)];
        apply_twiddles4(c1, c2, c3, (-kTwoPi / 2048.0f) * static_cast<float>(b1));
        dft4_fwd(c0, c1, c2, c3);

        z[0] = a0; z[1] = c0;
        z[2] = a1; z[3] = c1;
        z[4] = a2; z[5] = c2;
        z[6] = a3; z[7] = c3;
    }
}

#ifndef FFT2D_FAST_VARIANT
#define FFT2D_FAST_VARIANT 1
#endif

// Exact 16.00 KiB XOR-swizzled Row FFT -> 4 blocks/SM (1,024 threads/SM = 100% occupancy)!
__global__ __launch_bounds__(256, 4) void fft2d_rows_2048_xor16k_kernel(
    const float* __restrict__ signal,
    float* __restrict__ spectrum) {
    __shared__ float2 s_buf[2048];  // 16,384 B exact

    const int tid = threadIdx.x;
    const size_t row_off4 = static_cast<size_t>(blockIdx.x) * 1024u;
    const float4* __restrict__ in4 = reinterpret_cast<const float4*>(signal) + row_off4;
    float4* __restrict__ out4 = reinterpret_cast<float4*>(spectrum) + row_off4;

#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int idx4 = tid + q * 256;
        const float4 v = __ldg(&in4[idx4]);
        const int c = idx4 << 1;
        s_buf[FFT2048_XOR_G(c, 0)] = make_float2(v.x, v.y);
        s_buf[FFT2048_XOR_G(c + 1, 0)] = make_float2(v.z, v.w);
    }
    __syncthreads();

    float2 z[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        z[s] = s_buf[FFT2048_XOR_G(tid + s * 256, 0)];
    }
    __syncthreads();

    stockham_2048_xor_group_inout(z, s_buf, tid, 0);

    const int half_tid = tid >> 1;
    const bool is_odd = (tid & 1) != 0;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        const float ox = __shfl_down_sync(0xffffffffu, z[s].x, 1);
        const float oy = __shfl_down_sync(0xffffffffu, z[s].y, 1);
        if (!is_odd) {
            #if FFT2D_ROW_CS
            store_cs_float4(&out4[s * 128 + half_tid], make_float4(z[s].x, z[s].y, ox, oy));
#else
            out4[s * 128 + half_tid] = make_float4(z[s].x, z[s].y, ox, oy);
#endif
        }
    }
}

// Variant 1: Zero-Transpose 32B-Sector-Coalesced 4-Column 512-Thread Pass 2!
// - Adjacent even/odd lanes `(2*r, 2*r+1)` load `spec4[row * n_vec4 + blockIdx.x * 2 + (tid & 1)]`
//   = 32 contiguous bytes per row = **100% GDDR6 sector utilization** (halves Pass 2 DRAM traffic from 128 MiB -> 64 MiB)!
// - Even lanes (`grp = 0`, `local_tid = tid >> 1`) hold cols 0 & 1 directly in registers;
//   odd lanes (`grp = 1`, `local_tid = tid >> 1`) hold cols 2 & 3 directly in registers (ZERO staging transpose!).
// - `s_fft[2][2048]` = **EXACT 32,768 B (32.00 KiB)** with `^ (grp << 3)` bank-conflict-free half-warp routing!
__global__ __launch_bounds__(512) void fft2d_cols4_zero_stage_xor32k_kernel(
    float* __restrict__ spectrum,
    int N) {
    __shared__ float2 s_fft[2][2048];  // 32,768 B exact!

    const int tid = static_cast<int>(threadIdx.x);
    const int grp = tid & 1;         // 0 (cols 0,1) or 1 (cols 2,3)
    const int local_tid = tid >> 1;  // 0..255
    const int n_vec4 = N >> 1;
    float4* spec4 = reinterpret_cast<float4*>(spectrum) + static_cast<int>(blockIdx.x) * 2 + grp;

    float2 zA[8];
    float2 zB[8];

#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int r = local_tid + q * 256;
        const float4 v = __ldg(&spec4[static_cast<size_t>(r) * static_cast<size_t>(n_vec4)]);
        zA[q] = make_float2(v.x, v.y);
        zB[q] = make_float2(v.z, v.w);
    }

    stockham_2048_xor_group_inout(zA, s_fft[grp], local_tid, grp);
    __syncthreads();
    stockham_2048_xor_group_inout(zB, s_fft[grp], local_tid, grp);

#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int r = local_tid + q * 256;
#if FFT2D_COL_WB
        spec4[static_cast<size_t>(r) * static_cast<size_t>(n_vec4)] =
            make_float4(zA[q].x, zA[q].y, zB[q].x, zB[q].y);
#else
        store_cs_float4(&spec4[static_cast<size_t>(r) * static_cast<size_t>(n_vec4)],
                        make_float4(zA[q].x, zA[q].y, zB[q].x, zB[q].y));
#endif
    }
}

// Variant 2: Single-Column-At-A-Time 4-Column 512-Thread Pass 2 (`<= 64` regs -> GUARANTEED 2 blocks/SM = 1,024 threads/SM with ZERO spills!)
// Loads `(col0, col2)` in 32B sectors (`zA[0..7]` = 16 regs!), transforms & writes? Wait: `spec4` packs `(col0, col1)` in ONE `float4` (`16 B`) and `(col2, col3)` in ONE `float4` (`16 B`)!
// Wait: we CAN load `col0` (`float2`)? No, `float2` + `float2` across 4 adjacent `float2`s (`col0, col1, col2, col3`) by `4` adjacent lanes `lane & 3` IS ALSO A SINGLE 32-BYTE SECTOR!!
// WAIT A SECOND!!
// Check `4` adjacent lanes (`c = tid & 3` in `{0, 1, 2, 3}`, `r_base = tid >> 2` in `0..63` for a **`256`-thread** block!!):
// If `blockDim = 256` (`tid = 0..255`), and `s_fft[4][2048]`? No, `4 * 16 KiB = 64 KiB` (1 block/SM).
// What if `blockDim = 512` (`tid = 0..511`), `c = tid & 1` (`0` or `1`), and we transform `col 0 & col 2` FIRST, write them back as `float2`, then load `col 1 & col 3`? No, writing `float2` is uncoalesced (`16 B` out of `32 B`), whereas `zA[8] + zB[8]` is only `32` floats (`32` registers)! Let's see how many registers `ptxas` uses for `fft2d_cols4_zero_stage_xor32k_kernel` with `minBlocks = 1` vs `minBlocks = 2`!

// ============================================================================
// Power-of-2 Row Kernels (`signal -> spectrum`)
// ============================================================================
__global__ __launch_bounds__(kThreads) void fft2d_rows_pow2_general_kernel(
    const float* __restrict__ signal,
    float* __restrict__ spectrum,
    int M,
    int N) {
    __shared__ float2 s_buf[kPad4096];

    const int row = blockIdx.x;
    if (row >= M) {
        return;
    }
    const int tid = threadIdx.x;
    const size_t base = static_cast<size_t>(row) * static_cast<size_t>(N) * 2u;

    for (int c = tid; c < N; c += kThreads) {
        s_buf[FFT_SMEM_IDX(c)] =
            make_float2(__ldg(&signal[base + 2 * c]), __ldg(&signal[base + 2 * c + 1]));
    }
    __syncthreads();

    if (N > 1) {
        stockham_fft_pow2_smem(s_buf, N, tid);
    }

    for (int c = tid; c < N; c += kThreads) {
        const float2 v = s_buf[FFT_SMEM_IDX(c)];
        spectrum[base + 2 * c] = v.x;
        spectrum[base + 2 * c + 1] = v.y;
    }
}

// ============================================================================
// Power-of-2 In-Place Column Kernels (`spectrum -> spectrum`, ZERO workspace!)
// - `fft2d_cols4_2048_aligned_kernel`: 512 threads, 4 adjacent columns/block =
//   32 contiguous bytes/row (100% GDDR6 sector utilization on 2048x2048!)
// - `fft2d_cols2_2048_aligned_kernel`: 256 threads, 2 adjacent columns/block
// - `fft2d_cols_pow2_general_kernel`:  arbitrary power-of-2 `2 <= M <= 4096`
// ============================================================================
#define RAW_PAD(i) ((i) + ((i) >> 5))

__global__ __launch_bounds__(512) void fft2d_cols4_2048_aligned_kernel(
    float* __restrict__ spectrum,
    int N) {
    // 2 * 2176 = 4,352 float2s = 34.0 KiB <= 48 KiB (also > 4096 + 128 = 4,224 for raw staging!)
    __shared__ float2 s_fft[2][kPad2048];
    float2* s_raw = &s_fft[0][0];

    const int tid = threadIdx.x;        // 0..511
    const int half_id = tid >> 8;       // 0 or 1
    const int local_tid = tid & 255;    // 0..255
    const int c0 = blockIdx.x * 4;
    float2* spec2 = reinterpret_cast<float2*>(spectrum);

    float2 zA[8];
    float2 zB[8];

    // 1. Coalesced 32B-sector load of rows 0..1023 across 4 adjacent columns
#pragma unroll
    for (int step = 0; step < 8; ++step) {
        const int lin = step * 512 + tid;
        const int r = lin >> 2;
        const int col = lin & 3;
        s_raw[RAW_PAD(col * 1024 + r)] = spec2[static_cast<size_t>(r) * N + c0 + col];
    }
    __syncthreads();

#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int r = local_tid + q * 256;
        zA[q] = s_raw[RAW_PAD((2 * half_id + 0) * 1024 + r)];
        zB[q] = s_raw[RAW_PAD((2 * half_id + 1) * 1024 + r)];
    }
    __syncthreads();

    // 2. Coalesced 32B-sector load of rows 1024..2047 across 4 adjacent columns
#pragma unroll
    for (int step = 0; step < 8; ++step) {
        const int lin = step * 512 + tid;
        const int r = lin >> 2;
        const int col = lin & 3;
        s_raw[RAW_PAD(col * 1024 + r)] = spec2[static_cast<size_t>(1024 + r) * N + c0 + col];
    }
    __syncthreads();

#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int r = local_tid + q * 256;
        zA[4 + q] = s_raw[RAW_PAD((2 * half_id + 0) * 1024 + r)];
        zB[4 + q] = s_raw[RAW_PAD((2 * half_id + 1) * 1024 + r)];
    }
    __syncthreads();

    // 3. Transform Columns (0 & 2) in parallel, then Columns (1 & 3) in parallel
    stockham_2048_reg_inout(zA, s_fft[half_id], local_tid);
    __syncthreads();
    stockham_2048_reg_inout(zB, s_fft[half_id], local_tid);
    __syncthreads();

    // 4. Coalesced 32B-sector store of rows 0..1023
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int r = local_tid + q * 256;
        s_raw[RAW_PAD((2 * half_id + 0) * 1024 + r)] = zA[q];
        s_raw[RAW_PAD((2 * half_id + 1) * 1024 + r)] = zB[q];
    }
    __syncthreads();

#pragma unroll
    for (int step = 0; step < 8; ++step) {
        const int lin = step * 512 + tid;
        const int r = lin >> 2;
        const int col = lin & 3;
        spec2[static_cast<size_t>(r) * N + c0 + col] = s_raw[RAW_PAD(col * 1024 + r)];
    }
    __syncthreads();

    // 5. Coalesced 32B-sector store of rows 1024..2047
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int r = local_tid + q * 256;
        s_raw[RAW_PAD((2 * half_id + 0) * 1024 + r)] = zA[4 + q];
        s_raw[RAW_PAD((2 * half_id + 1) * 1024 + r)] = zB[4 + q];
    }
    __syncthreads();

#pragma unroll
    for (int step = 0; step < 8; ++step) {
        const int lin = step * 512 + tid;
        const int r = lin >> 2;
        const int col = lin & 3;
        spec2[static_cast<size_t>(1024 + r) * N + c0 + col] = s_raw[RAW_PAD(col * 1024 + r)];
    }
}

__global__ __launch_bounds__(kThreads) void fft2d_cols2_2048_aligned_kernel(
    float* __restrict__ spectrum,
    int N) {
    __shared__ float2 s_fft[kPad2048];

    const int tid = threadIdx.x;
    const int c0 = blockIdx.x * 2;
    const int n_vec4 = N >> 1;
    float4* spec4 = reinterpret_cast<float4*>(spectrum) + blockIdx.x;

    float2 zA[8];
    float2 zB[8];

#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int r = tid + q * 256;
        const float4 v = __ldg(&spec4[static_cast<size_t>(r) * n_vec4]);
        zA[q] = make_float2(v.x, v.y);
        zB[q] = make_float2(v.z, v.w);
    }
    (void)c0;

    stockham_2048_reg_inout(zA, s_fft, tid);
    __syncthreads();
    stockham_2048_reg_inout(zB, s_fft, tid);

#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int r = tid + q * 256;
        store_cs_float4(&spec4[static_cast<size_t>(r) * n_vec4],
                        make_float4(zA[q].x, zA[q].y, zB[q].x, zB[q].y));
    }
}

__global__ __launch_bounds__(kThreads) void fft2d_cols_pow2_general_kernel(
    float* __restrict__ spectrum,
    int M,
    int N) {
    __shared__ float2 s_buf[kPad4096];

    const int col = blockIdx.x;
    if (col >= N) {
        return;
    }
    const int tid = threadIdx.x;

    for (int r = tid; r < M; r += kThreads) {
        const size_t idx = (static_cast<size_t>(r) * static_cast<size_t>(N) + col) * 2u;
        s_buf[FFT_SMEM_IDX(r)] = make_float2(spectrum[idx], spectrum[idx + 1]);
    }
    __syncthreads();

    stockham_fft_pow2_smem(s_buf, M, tid);

    for (int r = tid; r < M; r += kThreads) {
        const size_t idx = (static_cast<size_t>(r) * static_cast<size_t>(N) + col) * 2u;
        const float2 v = s_buf[FFT_SMEM_IDX(r)];
        spectrum[idx] = v.x;
        spectrum[idx + 1] = v.y;
    }
}

// ============================================================================
// Arbitrary Non-Power-of-2 `1 < L <= 4096` via Bluestein's Chirp-Z Algorithm!
// Exact O(L log L) accuracy using 64-bit modular `(k * k) % (2 * L)` phase!
// ============================================================================
__device__ __forceinline__ float2 bluestein_chirp_pos(int k, int L) {
    int64_t mod = (static_cast<int64_t>(k) * static_cast<int64_t>(k)) %
                  (2LL * static_cast<int64_t>(L));
    if (mod > static_cast<int64_t>(L)) {
        mod -= 2LL * static_cast<int64_t>(L);
    }
    const float ang =
        static_cast<float>((kPiD * static_cast<double>(mod)) / static_cast<double>(L));
    return unit_twiddle(ang);  // exp(+i * pi * k^2 / L), ang in [-pi, pi]
}

// Forward 8192-pt FFT on `g_vec[0..8191]` via 2x4096-pt shared Stockham FFT
__device__ void fft_8192_via_smem(float2* g_vec, float2* s_buf, int tid) {
    // Even half `g_vec[2*m]`
    for (int m = tid; m < 4096; m += kThreads) {
        s_buf[FFT_SMEM_IDX(m)] = g_vec[2 * m];
    }
    __syncthreads();
    stockham_fft_pow2_smem(s_buf, 4096, tid);

    // Odd half `g_vec[2*m + 1]`: snapshot all 16 odd elements per thread BEFORE writing `g_vec[m]`!
    float2 odd_tmp[16];
#pragma unroll
    for (int q = 0; q < 16; ++q) {
        odd_tmp[q] = g_vec[2 * (tid + q * kThreads) + 1];
    }
    __syncthreads();
#pragma unroll
    for (int q = 0; q < 16; ++q) {
        const int m = tid + q * kThreads;
        g_vec[m] = s_buf[FFT_SMEM_IDX(m)];
        s_buf[FFT_SMEM_IDX(m)] = odd_tmp[q];
    }
    __syncthreads();
    stockham_fft_pow2_smem(s_buf, 4096, tid);

    for (int m = tid; m < 4096; m += kThreads) {
        const float2 e = g_vec[m];
        const float2 o = cpx_mul(s_buf[FFT_SMEM_IDX(m)],
                                 unit_twiddle((-kTwoPi / 8192.0f) * static_cast<float>(m)));
        g_vec[m] = cpx_add(e, o);
        g_vec[m + 4096] = cpx_sub(e, o);
    }
    __syncthreads();
}

__global__ __launch_bounds__(kThreads) void bluestein_precompute_bhat_kernel(int L, int P) {
    __shared__ float2 s_buf[kPad4096];
    const int tid = threadIdx.x;

    if (P <= 4096) {
        for (int i = tid; i < P; i += kThreads) {
            float2 v = make_float2(0.0f, 0.0f);
            if (i == 0) {
                v = make_float2(1.0f, 0.0f);
            } else if (i < L) {
                v = bluestein_chirp_pos(i, L);
            } else if (P - i < L) {
                v = bluestein_chirp_pos(P - i, L);
            }
            s_buf[FFT_SMEM_IDX(i)] = v;
        }
        __syncthreads();
        stockham_fft_pow2_smem(s_buf, P, tid);
        for (int i = tid; i < P; i += kThreads) {
            g_chirp_hat[i] = s_buf[FFT_SMEM_IDX(i)];
        }
    } else {
        for (int i = tid; i < 8192; i += kThreads) {
            float2 v = make_float2(0.0f, 0.0f);
            if (i == 0) {
                v = make_float2(1.0f, 0.0f);
            } else if (i < L) {
                v = bluestein_chirp_pos(i, L);
            } else if (8192 - i < L) {
                v = bluestein_chirp_pos(8192 - i, L);
            }
            g_chirp_hat[i] = v;
        }
        __syncthreads();
        fft_8192_via_smem(g_chirp_hat, s_buf, tid);
    }
}

__global__ __launch_bounds__(kThreads) void fft2d_rows_bluestein_kernel(
    const float* __restrict__ signal,
    float* __restrict__ spectrum,
    int M,
    int N,
    int P) {
    __shared__ float2 s_buf[kPad4096];
    const int tid = threadIdx.x;
    const float inv_p = 1.0f / static_cast<float>(P);

    if (P <= 4096) {
        const int row = blockIdx.x;
        if (row >= M) return;
        const size_t base = static_cast<size_t>(row) * static_cast<size_t>(N) * 2u;

        for (int i = tid; i < P; i += kThreads) {
            float2 v = make_float2(0.0f, 0.0f);
            if (i < N) {
                const float2 x = make_float2(__ldg(&signal[base + 2 * i]),
                                             __ldg(&signal[base + 2 * i + 1]));
                v = cpx_mul(x, cpx_conj(bluestein_chirp_pos(i, N)));
            }
            s_buf[FFT_SMEM_IDX(i)] = v;
        }
        __syncthreads();

        stockham_fft_pow2_smem(s_buf, P, tid);

        for (int i = tid; i < P; i += kThreads) {
            s_buf[FFT_SMEM_IDX(i)] = cpx_conj(cpx_mul(s_buf[FFT_SMEM_IDX(i)], g_chirp_hat[i]));
        }
        __syncthreads();

        stockham_fft_pow2_smem(s_buf, P, tid);

        for (int k = tid; k < N; k += kThreads) {
            float2 c = cpx_conj(s_buf[FFT_SMEM_IDX(k)]);
            c.x *= inv_p;
            c.y *= inv_p;
            const float2 out = cpx_mul(c, cpx_conj(bluestein_chirp_pos(k, N)));
            spectrum[base + 2 * k] = out.x;
            spectrum[base + 2 * k + 1] = out.y;
        }
    } else {
        float2* g_ws = g_bluestein_8k[blockIdx.x];
        for (int row = blockIdx.x; row < M; row += gridDim.x) {
            const size_t base = static_cast<size_t>(row) * static_cast<size_t>(N) * 2u;
            for (int i = tid; i < 8192; i += kThreads) {
                float2 v = make_float2(0.0f, 0.0f);
                if (i < N) {
                    const float2 x = make_float2(__ldg(&signal[base + 2 * i]),
                                                 __ldg(&signal[base + 2 * i + 1]));
                    v = cpx_mul(x, cpx_conj(bluestein_chirp_pos(i, N)));
                }
                g_ws[i] = v;
            }
            __syncthreads();
            fft_8192_via_smem(g_ws, s_buf, tid);
            for (int i = tid; i < 8192; i += kThreads) {
                g_ws[i] = cpx_conj(cpx_mul(g_ws[i], g_chirp_hat[i]));
            }
            __syncthreads();
            fft_8192_via_smem(g_ws, s_buf, tid);
            for (int k = tid; k < N; k += kThreads) {
                float2 c = cpx_conj(g_ws[k]);
                c.x *= inv_p;
                c.y *= inv_p;
                const float2 out = cpx_mul(c, cpx_conj(bluestein_chirp_pos(k, N)));
                spectrum[base + 2 * k] = out.x;
                spectrum[base + 2 * k + 1] = out.y;
            }
            __syncthreads();
        }
    }
}

__global__ __launch_bounds__(kThreads) void fft2d_cols_bluestein_kernel(
    float* __restrict__ spectrum,
    int M,
    int N,
    int P) {
    __shared__ float2 s_buf[kPad4096];
    const int tid = threadIdx.x;
    const float inv_p = 1.0f / static_cast<float>(P);

    if (P <= 4096) {
        const int col = blockIdx.x;
        if (col >= N) return;

        for (int i = tid; i < P; i += kThreads) {
            float2 v = make_float2(0.0f, 0.0f);
            if (i < M) {
                const size_t idx = (static_cast<size_t>(i) * static_cast<size_t>(N) + col) * 2u;
                const float2 x = make_float2(spectrum[idx], spectrum[idx + 1]);
                v = cpx_mul(x, cpx_conj(bluestein_chirp_pos(i, M)));
            }
            s_buf[FFT_SMEM_IDX(i)] = v;
        }
        __syncthreads();

        stockham_fft_pow2_smem(s_buf, P, tid);

        for (int i = tid; i < P; i += kThreads) {
            s_buf[FFT_SMEM_IDX(i)] = cpx_conj(cpx_mul(s_buf[FFT_SMEM_IDX(i)], g_chirp_hat[i]));
        }
        __syncthreads();

        stockham_fft_pow2_smem(s_buf, P, tid);

        for (int k = tid; k < M; k += kThreads) {
            float2 c = cpx_conj(s_buf[FFT_SMEM_IDX(k)]);
            c.x *= inv_p;
            c.y *= inv_p;
            const float2 out = cpx_mul(c, cpx_conj(bluestein_chirp_pos(k, M)));
            const size_t idx = (static_cast<size_t>(k) * static_cast<size_t>(N) + col) * 2u;
            spectrum[idx] = out.x;
            spectrum[idx + 1] = out.y;
        }
    } else {
        float2* g_ws = g_bluestein_8k[blockIdx.x];
        for (int col = blockIdx.x; col < N; col += gridDim.x) {
            for (int i = tid; i < 8192; i += kThreads) {
                float2 v = make_float2(0.0f, 0.0f);
                if (i < M) {
                    const size_t idx = (static_cast<size_t>(i) * static_cast<size_t>(N) + col) * 2u;
                    const float2 x = make_float2(spectrum[idx], spectrum[idx + 1]);
                    v = cpx_mul(x, cpx_conj(bluestein_chirp_pos(i, M)));
                }
                g_ws[i] = v;
            }
            __syncthreads();
            fft_8192_via_smem(g_ws, s_buf, tid);
            for (int i = tid; i < 8192; i += kThreads) {
                g_ws[i] = cpx_conj(cpx_mul(g_ws[i], g_chirp_hat[i]));
            }
            __syncthreads();
            fft_8192_via_smem(g_ws, s_buf, tid);
            for (int k = tid; k < M; k += kThreads) {
                float2 c = cpx_conj(g_ws[k]);
                c.x *= inv_p;
                c.y *= inv_p;
                const float2 out = cpx_mul(c, cpx_conj(bluestein_chirp_pos(k, M)));
                const size_t idx = (static_cast<size_t>(k) * static_cast<size_t>(N) + col) * 2u;
                spectrum[idx] = out.x;
                spectrum[idx + 1] = out.y;
            }
            __syncthreads();
        }
    }
}

__global__ __launch_bounds__(kThreads) void copy_floats_kernel(const float* __restrict__ src,
                                                               float* __restrict__ dst,
                                                               size_t count) {
    const size_t stride = static_cast<size_t>(gridDim.x) * kThreads;
    for (size_t i = static_cast<size_t>(blockIdx.x) * kThreads + threadIdx.x;
         i < count;
         i += stride) {
        dst[i] = __ldg(&src[i]);
    }
}

}  // namespace

// signal, spectrum are device pointers
extern "C" void solve(const float* signal, float* spectrum, int M, int N) {
    if (M <= 0 || N <= 0 || M > kMaxLen || N > kMaxLen) {
        return;
    }

    const uintptr_t align_mask =
        reinterpret_cast<uintptr_t>(signal) | reinterpret_cast<uintptr_t>(spectrum);
    const bool aligned_16b = ((align_mask & 15u) == 0u);
    const bool aligned_8b = ((align_mask & 7u) == 0u);
    (void)aligned_8b;

    // Pass 1: 1D forward DFT along all M rows (`signal -> spectrum`)
    if (N == 1) {
        const size_t floats = static_cast<size_t>(M) * 2u;
        int blocks = static_cast<int>((floats + kThreads - 1) / kThreads);
        if (blocks > 320) blocks = 320;
        copy_floats_kernel<<<blocks, kThreads>>>(signal, spectrum, floats);
    } else if (is_pow2_host(N)) {
        if (N == 2048 && aligned_16b) {
            fft2d_rows_2048_xor16k_kernel<<<M, kThreads>>>(signal, spectrum);
        } else {
            fft2d_rows_pow2_general_kernel<<<M, kThreads>>>(signal, spectrum, M, N);
        }
    } else {
        const int p_n = next_pow2_host(2 * N - 1);
        bluestein_precompute_bhat_kernel<<<1, kThreads>>>(N, p_n);
        const int blocks = (p_n <= 4096) ? M : ((M < 32) ? M : 32);
        fft2d_rows_bluestein_kernel<<<blocks, kThreads>>>(signal, spectrum, M, N, p_n);
    }

    if (M == 1) {
        return;
    }

    // Pass 2: In-place 1D forward DFT along all N columns (`spectrum -> spectrum`)
    if (is_pow2_host(M)) {
        if ((FFT2D_FAST_VARIANT == 1) && M == 2048 && (N & 3) == 0 && aligned_16b) {
            fft2d_cols4_zero_stage_xor32k_kernel<<<N / 4, 512>>>(spectrum, N);
            return;
        }
        if ((FFT2D_MODE == 0) && M == 2048 && (N & 3) == 0 && aligned_8b) {
            fft2d_cols4_2048_aligned_kernel<<<N / 4, 512>>>(spectrum, N);
            return;
        }
        if (M == 2048 && (N & 1) == 0 && aligned_16b) {
            fft2d_cols2_2048_aligned_kernel<<<N / 2, kThreads>>>(spectrum, N);
            return;
        }
        fft2d_cols_pow2_general_kernel<<<N, kThreads>>>(spectrum, M, N);
    } else {
        const int p_m = next_pow2_host(2 * M - 1);
        bluestein_precompute_bhat_kernel<<<1, kThreads>>>(M, p_m);
        const int blocks = (p_m <= 4096) ? N : ((N < 32) ? N : 32);
        fft2d_cols_bluestein_kernel<<<blocks, kThreads>>>(spectrum, M, N, p_m);
    }
}
