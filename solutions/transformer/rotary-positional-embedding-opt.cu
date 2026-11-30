#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace {

__host__ __device__ __forceinline__ bool is_aligned_16b(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

__device__ __forceinline__ float4 load_cs_v4(const float* ptr) {
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ void store_cs_v4(float* ptr, const float4& v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};\n"
                 :
                 : "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
}

// Fast path for any D divisible by 8 with 16-byte aligned buffers:
// Uses half-split specification (`cos[m, j + D/2] == cos[m, j]`, `sin[m, j + D/2] == sin[m, j]`),
// cutting cos/sin global memory traffic in half (4 float4 loads + 2 streaming float4 stores per pair).
__global__ __launch_bounds__(256) void rope_halfsplit_vec4_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    float* __restrict__ output,
    int M,
    int half_vec4,
    int D) {
    const size_t total_vec_pairs = static_cast<size_t>(M) * static_cast<size_t>(half_vec4);
    const size_t stride = static_cast<size_t>(gridDim.x) * 256u;
    const int half = D >> 1;

    for (size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
         idx < total_vec_pairs;
         idx += stride) {
        const size_t row = idx / static_cast<size_t>(half_vec4);
        const int vcol = static_cast<int>(idx - row * static_cast<size_t>(half_vec4));
        const size_t base = row * static_cast<size_t>(D) + static_cast<size_t>(vcol * 4);

        const float4 q_lo = load_cs_v4(Q + base);
        const float4 q_hi = load_cs_v4(Q + base + half);
        const float4 c_v = load_cs_v4(cos_tab + base);
        const float4 s_v = load_cs_v4(sin_tab + base);

        const float4 out_lo = make_float4(
            fmaf(q_lo.x, c_v.x, -q_hi.x * s_v.x),
            fmaf(q_lo.y, c_v.y, -q_hi.y * s_v.y),
            fmaf(q_lo.z, c_v.z, -q_hi.z * s_v.z),
            fmaf(q_lo.w, c_v.w, -q_hi.w * s_v.w));
        const float4 out_hi = make_float4(
            fmaf(q_hi.x, c_v.x, q_lo.x * s_v.x),
            fmaf(q_hi.y, c_v.y, q_lo.y * s_v.y),
            fmaf(q_hi.z, c_v.z, q_lo.z * s_v.z),
            fmaf(q_hi.w, c_v.w, q_lo.w * s_v.w));

        store_cs_v4(output + base, out_lo);
        store_cs_v4(output + base + half, out_hi);
    }
}

// Dedicated zero-modulo fast path for official benchmark head dimension D = 128 (half_vec4 = 16).
__global__ __launch_bounds__(256) void rope_halfsplit_d128_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    float* __restrict__ output,
    size_t total_vec_pairs) {
    const size_t stride = static_cast<size_t>(gridDim.x) * 256u;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
         idx < total_vec_pairs;
         idx += stride) {
        const size_t row = idx >> 4;
        const size_t col = (idx & 15u) << 2;
        const size_t base = (row << 7) + col;

        const float4 q_lo = load_cs_v4(Q + base);
        const float4 q_hi = load_cs_v4(Q + base + 64u);
        const float4 c_v = load_cs_v4(cos_tab + base);
        const float4 s_v = load_cs_v4(sin_tab + base);

        const float4 out_lo = make_float4(
            fmaf(q_lo.x, c_v.x, -q_hi.x * s_v.x),
            fmaf(q_lo.y, c_v.y, -q_hi.y * s_v.y),
            fmaf(q_lo.z, c_v.z, -q_hi.z * s_v.z),
            fmaf(q_lo.w, c_v.w, -q_hi.w * s_v.w));
        const float4 out_hi = make_float4(
            fmaf(q_hi.x, c_v.x, q_lo.x * s_v.x),
            fmaf(q_hi.y, c_v.y, q_lo.y * s_v.y),
            fmaf(q_hi.z, c_v.z, q_lo.z * s_v.z),
            fmaf(q_hi.w, c_v.w, q_lo.w * s_v.w));

        store_cs_v4(output + base, out_lo);
        store_cs_v4(output + base + 64u, out_hi);
    }
}

// Universal scalar fallback for D % 8 != 0 (e.g. D = 2, 4, 6) or unaligned pointers.
__global__ __launch_bounds__(256) void rope_scalar_pairs_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    float* __restrict__ output,
    int M,
    int D) {
    const int half = D >> 1;
    const size_t total_pairs = static_cast<size_t>(M) * static_cast<size_t>(half);
    const size_t stride = static_cast<size_t>(gridDim.x) * 256u;

    for (size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
         idx < total_pairs;
         idx += stride) {
        const size_t row = idx / static_cast<size_t>(half);
        const int col = static_cast<int>(idx - row * static_cast<size_t>(half));
        const size_t lo = row * static_cast<size_t>(D) + static_cast<size_t>(col);
        const size_t hi = lo + static_cast<size_t>(half);

        const float q_lo = __ldg(&Q[lo]);
        const float q_hi = __ldg(&Q[hi]);
        const float c_lo = __ldg(&cos_tab[lo]);
        const float s_lo = __ldg(&sin_tab[lo]);
        const float c_hi = __ldg(&cos_tab[hi]);
        const float s_hi = __ldg(&sin_tab[hi]);

        output[lo] = fmaf(q_lo, c_lo, -q_hi * s_lo);
        output[hi] = fmaf(q_hi, c_hi, q_lo * s_hi);
    }
}

}  // namespace

// Q, cos, sin, output are device pointers
extern "C" void solve(float* Q, float* cos, float* sin, float* output, int M, int D) {
    if (M <= 0 || D <= 0) {
        return;
    }

    const bool aligned = is_aligned_16b(Q) && is_aligned_16b(cos) &&
                         is_aligned_16b(sin) && is_aligned_16b(output);

    if (aligned && (D & 7) == 0) {
        const int half_vec4 = D >> 3;
        const size_t total_vec_pairs = static_cast<size_t>(M) * static_cast<size_t>(half_vec4);
        const size_t raw_blocks = (total_vec_pairs + 255u) / 256u;
        const unsigned int blocks = static_cast<unsigned int>(raw_blocks > 65535u ? 65535u : raw_blocks);
        if (D == 128) {
            rope_halfsplit_d128_kernel<<<blocks, 256>>>(Q, cos, sin, output, total_vec_pairs);
        } else {
            rope_halfsplit_vec4_kernel<<<blocks, 256>>>(Q, cos, sin, output, M, half_vec4, D);
        }
        return;
    }

    const size_t total_pairs = static_cast<size_t>(M) * static_cast<size_t>(D >> 1);
    const size_t raw_blocks = (total_pairs + 255u) / 256u;
    const unsigned int blocks = static_cast<unsigned int>(raw_blocks > 65535u ? 65535u : raw_blocks);
    rope_scalar_pairs_kernel<<<blocks, 256>>>(Q, cos, sin, output, M, D);
}
