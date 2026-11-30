#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

#ifndef DEFORM_HEAD_MAJOR
#define DEFORM_HEAD_MAJOR 1
#endif

#ifndef DEFORM_USE_CS
#define DEFORM_USE_CS 0
#endif

#ifndef DEFORM_THREADS
#define DEFORM_THREADS 256
#endif

namespace {

constexpr int kThreads = DEFORM_THREADS;
constexpr int kMaxSmemLevels = 64;
constexpr unsigned kFullMask = 0xffffffffu;

__device__ __forceinline__ float4 ld_stream_v4(const float4* ptr) {
#if DEFORM_USE_CS && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr));
    return v;
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ float2 ld_stream_v2(const float2* ptr) {
#if DEFORM_USE_CS && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    float2 v;
    asm volatile("ld.global.cs.v2.f32 {%0, %1}, [%2];"
                 : "=f"(v.x), "=f"(v.y)
                 : "l"(ptr));
    return v;
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ void st_stream_v4(float4* ptr, float4 v) {
#if DEFORM_USE_CS && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
#else
    *ptr = v;
#endif
}

__device__ __forceinline__ void prepare_sample_geom(
    float lx,
    float ly,
    float aw,
    int lh,
    int lw,
    int lstart,
    int stride_spatial,
    int& mask,
    int& base00,
    int& base10,
    float& w00,
    float& w01,
    float& w10,
    float& w11) {
    const float flw = static_cast<float>(lw);
    const float flh = static_cast<float>(lh);
    const float x = lx * flw - 0.5f;
    const float y = ly * flh - 0.5f;
    const float xf = floorf(x);
    const float yf = floorf(y);
    const int x0 = static_cast<int>(xf);
    const int y0 = static_cast<int>(yf);
    const float dx = x - xf;
    const float dy = y - yf;
    const float omx = 1.0f - dx;
    const float omy = 1.0f - dy;

    const float aw_y0 = aw * omy;
    const float aw_y1 = aw * dy;
    w00 = aw_y0 * omx;
    w01 = aw_y0 * dx;
    w10 = aw_y1 * omx;
    w11 = aw_y1 * dx;

    base00 = (lstart + y0 * lw + x0) * stride_spatial;
    base10 = base00 + lw * stride_spatial;

    if (aw == 0.0f) {
        mask = 0;
    } else if (static_cast<unsigned>(x0) < static_cast<unsigned>(lw - 1) &&
               static_cast<unsigned>(y0) < static_cast<unsigned>(lh - 1)) {
        mask = 0xF;
    } else {
        const bool vx0 = (static_cast<unsigned>(x0) < static_cast<unsigned>(lw));
        const bool vx1 = (static_cast<unsigned>(x0 + 1) < static_cast<unsigned>(lw));
        const bool vy0 = (static_cast<unsigned>(y0) < static_cast<unsigned>(lh));
        const bool vy1 = (static_cast<unsigned>(y0 + 1) < static_cast<unsigned>(lh));
        mask = (vx0 && vy0 ? 1 : 0) |
               (vx1 && vy0 ? 2 : 0) |
               (vx0 && vy1 ? 4 : 0) |
               (vx1 && vy1 ? 8 : 0);
    }
}

__device__ __forceinline__ void accum_sample_d32_sub8(
    const float4* __restrict__ val4_h,
    int c,
    int stride4,
    int src_lane,
    int my_mask,
    int my_b00,
    int my_b10,
    float my_w00,
    float my_w01,
    float my_w10,
    float my_w11,
    float4& acc) {
    const int m = __shfl_sync(kFullMask, my_mask, src_lane, 8);
    const int b00 = __shfl_sync(kFullMask, my_b00, src_lane, 8);
    const int b10 = __shfl_sync(kFullMask, my_b10, src_lane, 8);
    const float w00 = __shfl_sync(kFullMask, my_w00, src_lane, 8);
    const float w01 = __shfl_sync(kFullMask, my_w01, src_lane, 8);
    const float w10 = __shfl_sync(kFullMask, my_w10, src_lane, 8);
    const float w11 = __shfl_sync(kFullMask, my_w11, src_lane, 8);

    if (m == 0xF) {
        const float4 v00 = __ldg(&val4_h[b00 + c]);
        const float4 v01 = __ldg(&val4_h[b00 + stride4 + c]);
        const float4 v10 = __ldg(&val4_h[b10 + c]);
        const float4 v11 = __ldg(&val4_h[b10 + stride4 + c]);
        acc.x = fmaf(w00, v00.x, fmaf(w01, v01.x, fmaf(w10, v10.x, fmaf(w11, v11.x, acc.x))));
        acc.y = fmaf(w00, v00.y, fmaf(w01, v01.y, fmaf(w10, v10.y, fmaf(w11, v11.y, acc.y))));
        acc.z = fmaf(w00, v00.z, fmaf(w01, v01.z, fmaf(w10, v10.z, fmaf(w11, v11.z, acc.z))));
        acc.w = fmaf(w00, v00.w, fmaf(w01, v01.w, fmaf(w10, v10.w, fmaf(w11, v11.w, acc.w))));
    } else if (m != 0) {
        if (m & 1) {
            const float4 v = __ldg(&val4_h[b00 + c]);
            acc.x = fmaf(w00, v.x, acc.x);
            acc.y = fmaf(w00, v.y, acc.y);
            acc.z = fmaf(w00, v.z, acc.z);
            acc.w = fmaf(w00, v.w, acc.w);
        }
        if (m & 2) {
            const float4 v = __ldg(&val4_h[b00 + stride4 + c]);
            acc.x = fmaf(w01, v.x, acc.x);
            acc.y = fmaf(w01, v.y, acc.y);
            acc.z = fmaf(w01, v.z, acc.z);
            acc.w = fmaf(w01, v.w, acc.w);
        }
        if (m & 4) {
            const float4 v = __ldg(&val4_h[b10 + c]);
            acc.x = fmaf(w10, v.x, acc.x);
            acc.y = fmaf(w10, v.y, acc.y);
            acc.z = fmaf(w10, v.z, acc.z);
            acc.w = fmaf(w10, v.w, acc.w);
        }
        if (m & 8) {
            const float4 v = __ldg(&val4_h[b10 + stride4 + c]);
            acc.x = fmaf(w11, v.x, acc.x);
            acc.y = fmaf(w11, v.y, acc.y);
            acc.z = fmaf(w11, v.z, acc.z);
            acc.w = fmaf(w11, v.w, acc.w);
        }
    }
}

// ============================================================================
// Specialized Deformable DETR Fast Path: head_dim == 32, num_levels == 4, num_points == 4
// - Head-major block ordering keeps each head's 2.66 MiB pyramid 100% L2-resident on T4!
// - 8-lane sub-warp owns 1 (q, h): loads all 16 sampling_locs in 1x LDG.128, all 16 weights
//   in 1x LDG.64, computes 8 sample geometries in parallel across lanes, and issues 4x
//   back-to-back 128-byte __ldg gathers per interior point!
// ============================================================================
__global__ __launch_bounds__(kThreads) void ms_deform_attn_d32_l4_p4_kernel(
    const float4* __restrict__ value4,
    const int* __restrict__ spatial_shapes,
    const float4* __restrict__ sampling_loc4,
    const float2* __restrict__ attn_weight2,
    float4* __restrict__ output4,
    int num_queries,
    int num_heads,
    int q_tiles) {
    __shared__ int s_lh[4];
    __shared__ int s_lw[4];
    __shared__ int s_lstart[4];

    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        int pref = 0;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int lh = __ldg(&spatial_shapes[2 * l]);
            const int lw = __ldg(&spatial_shapes[2 * l + 1]);
            s_lh[l] = lh;
            s_lw[l] = lw;
            s_lstart[l] = pref;
            pref += lh * lw;
        }
    }
    __syncthreads();

    constexpr int kQPerBlock = kThreads / 8;
    const int blk = static_cast<int>(blockIdx.x);
#if DEFORM_HEAD_MAJOR
    const int h = blk / q_tiles;
    const int q_tile = blk - h * q_tiles;
    const int sub_id = tid >> 3;
    const int c = tid & 7;
    const int q = q_tile * kQPerBlock + sub_id;
    if (q >= num_queries) {
        return;
    }
    const int qh = q * num_heads + h;
#else
    const int qh = blk * kQPerBlock + (tid >> 3);
    const int c = tid & 7;
    if (qh >= num_queries * num_heads) {
        return;
    }
    const int h = qh % num_heads;
#endif

    // Lane c owns two samples (2*c and 2*c+1), both in level my_l = c >> 1!
    const int my_l = c >> 1;
    const int my_lh = s_lh[my_l];
    const int my_lw = s_lw[my_l];
    const int my_lstart = s_lstart[my_l];
    const int stride4 = num_heads * 8;
    const float4* val4_h = value4 + h * 8;

    const float4 loc4 = ld_stream_v4(&sampling_loc4[static_cast<size_t>(qh) * 8 + c]);
    const float2 aw2 = ld_stream_v2(&attn_weight2[static_cast<size_t>(qh) * 8 + c]);

    int mask0, b00_0, b10_0;
    float w00_0, w01_0, w10_0, w11_0;
    prepare_sample_geom(
        loc4.x, loc4.y, aw2.x, my_lh, my_lw, my_lstart, stride4,
        mask0, b00_0, b10_0, w00_0, w01_0, w10_0, w11_0);

    int mask1, b00_1, b10_1;
    float w00_1, w01_1, w10_1, w11_1;
    prepare_sample_geom(
        loc4.z, loc4.w, aw2.y, my_lh, my_lw, my_lstart, stride4,
        mask1, b00_1, b10_1, w00_1, w01_1, w10_1, w11_1);

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    #pragma unroll
    for (int src = 0; src < 8; ++src) {
        accum_sample_d32_sub8(
            val4_h, c, stride4, src, mask0, b00_0, b10_0, w00_0, w01_0, w10_0, w11_0, acc);
        accum_sample_d32_sub8(
            val4_h, c, stride4, src, mask1, b00_1, b10_1, w00_1, w01_1, w10_1, w11_1, acc);
    }

    st_stream_v4(&output4[static_cast<size_t>(qh) * 8 + c], acc);
}

// ============================================================================
// Vectorized float4 Kernel for Any head_dim == 32 (arbitrary num_levels, num_points)
// ============================================================================
__global__ __launch_bounds__(kThreads) void ms_deform_attn_d32_general_kernel(
    const float4* __restrict__ value4,
    const int* __restrict__ spatial_shapes,
    const float2* __restrict__ sampling_loc2,
    const float* __restrict__ attn_weight,
    float4* __restrict__ output4,
    int num_queries,
    int num_heads,
    int num_levels,
    int num_points,
    int q_tiles) {
    __shared__ int s_lh[kMaxSmemLevels];
    __shared__ int s_lw[kMaxSmemLevels];
    __shared__ int s_lstart[kMaxSmemLevels];

    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0 && num_levels <= kMaxSmemLevels) {
        int pref = 0;
        for (int l = 0; l < num_levels; ++l) {
            const int lh = __ldg(&spatial_shapes[2 * l]);
            const int lw = __ldg(&spatial_shapes[2 * l + 1]);
            s_lh[l] = lh;
            s_lw[l] = lw;
            s_lstart[l] = pref;
            pref += lh * lw;
        }
    }
    __syncthreads();

    constexpr int kQPerBlock = kThreads / 8;
    const int blk = static_cast<int>(blockIdx.x);
    const int h = blk / q_tiles;
    const int q_tile = blk - h * q_tiles;
    const int q = q_tile * kQPerBlock + (tid >> 3);
    const int c = tid & 7;
    if (q >= num_queries) {
        return;
    }

    const int qh = q * num_heads + h;
    const int lp_stride = num_levels * num_points;
    const float2* loc2_ptr = sampling_loc2 + static_cast<size_t>(qh) * lp_stride;
    const float* aw_ptr = attn_weight + static_cast<size_t>(qh) * lp_stride;
    const int stride4 = num_heads * 8;
    const float4* val4_h = value4 + h * 8;

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    int run_start = 0;

    for (int l = 0; l < num_levels; ++l) {
        int lh, lw, lstart;
        if (num_levels <= kMaxSmemLevels) {
            lh = s_lh[l];
            lw = s_lw[l];
            lstart = s_lstart[l];
        } else {
            lh = __ldg(&spatial_shapes[2 * l]);
            lw = __ldg(&spatial_shapes[2 * l + 1]);
            lstart = run_start;
            run_start += lh * lw;
        }

        for (int p_base = 0; p_base < num_points; p_base += 8) {
            const int rem = (num_points - p_base < 8) ? (num_points - p_base) : 8;
            int mask = 0, b00 = 0, b10 = 0;
            float w00 = 0.0f, w01 = 0.0f, w10 = 0.0f, w11 = 0.0f;
            if (c < rem) {
                const int s_idx = l * num_points + p_base + c;
                const float2 lc = __ldg(&loc2_ptr[s_idx]);
                const float aw = __ldg(&aw_ptr[s_idx]);
                prepare_sample_geom(
                    lc.x, lc.y, aw, lh, lw, lstart, stride4,
                    mask, b00, b10, w00, w01, w10, w11);
            }
            for (int src = 0; src < rem; ++src) {
                accum_sample_d32_sub8(
                    val4_h, c, stride4, src, mask, b00, b10, w00, w01, w10, w11, acc);
            }
        }
    }

    st_stream_v4(&output4[static_cast<size_t>(qh) * 8 + c], acc);
}

// ============================================================================
// General Head-Major Kernel for Arbitrary Shapes & Head Dimensions (1..64+)
// Uses float4 when head_dim % 4 == 0 && aligned, and exact scalar loads otherwise.
// ============================================================================
template <int kSubGroup>
__global__ __launch_bounds__(kThreads) void ms_deform_attn_vec4_general_kernel(
    const float4* __restrict__ value4,
    const int* __restrict__ spatial_shapes,
    const float2* __restrict__ sampling_loc2,
    const float* __restrict__ attn_weight,
    float4* __restrict__ output4,
    int num_queries,
    int num_heads,
    int vec4_dim,
    int num_levels,
    int num_points,
    int q_tiles) {
    __shared__ int s_lh[kMaxSmemLevels];
    __shared__ int s_lw[kMaxSmemLevels];
    __shared__ int s_lstart[kMaxSmemLevels];

    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0 && num_levels <= kMaxSmemLevels) {
        int pref = 0;
        for (int l = 0; l < num_levels; ++l) {
            const int lh = __ldg(&spatial_shapes[2 * l]);
            const int lw = __ldg(&spatial_shapes[2 * l + 1]);
            s_lh[l] = lh;
            s_lw[l] = lw;
            s_lstart[l] = pref;
            pref += lh * lw;
        }
    }
    __syncthreads();

    constexpr int kQueriesPerBlock = kThreads / kSubGroup;
    const int blk = static_cast<int>(blockIdx.x);
    const int h = blk / q_tiles;
    const int q_tile = blk - h * q_tiles;
    const int q = q_tile * kQueriesPerBlock + (tid / kSubGroup);
    const int c = tid % kSubGroup;
    if (q >= num_queries) {
        return;
    }

    const int qh = q * num_heads + h;
    const int lp_stride = num_levels * num_points;
    const float2* loc2_ptr = sampling_loc2 + static_cast<size_t>(qh) * lp_stride;
    const float* aw_ptr = attn_weight + static_cast<size_t>(qh) * lp_stride;
    const int stride4 = num_heads * vec4_dim;
    const float4* val4_h = value4 + static_cast<size_t>(h) * vec4_dim;

    for (int col4 = c; col4 < vec4_dim; col4 += kSubGroup) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        int run_start = 0;

        for (int l = 0; l < num_levels; ++l) {
            int lh, lw, lstart;
            if (num_levels <= kMaxSmemLevels) {
                lh = s_lh[l];
                lw = s_lw[l];
                lstart = s_lstart[l];
            } else {
                lh = __ldg(&spatial_shapes[2 * l]);
                lw = __ldg(&spatial_shapes[2 * l + 1]);
                lstart = run_start;
                run_start += lh * lw;
            }

            for (int p = 0; p < num_points; ++p) {
                const int s_idx = l * num_points + p;
                const float2 lc = __ldg(&loc2_ptr[s_idx]);
                const float aw = __ldg(&aw_ptr[s_idx]);
                int m, b00, b10;
                float w00, w01, w10, w11;
                prepare_sample_geom(
                    lc.x, lc.y, aw, lh, lw, lstart, stride4,
                    m, b00, b10, w00, w01, w10, w11);
                if (m == 0xF) {
                    const float4 v00 = __ldg(&val4_h[b00 + col4]);
                    const float4 v01 = __ldg(&val4_h[b00 + stride4 + col4]);
                    const float4 v10 = __ldg(&val4_h[b10 + col4]);
                    const float4 v11 = __ldg(&val4_h[b10 + stride4 + col4]);
                    acc.x = fmaf(w00, v00.x, fmaf(w01, v01.x, fmaf(w10, v10.x, fmaf(w11, v11.x, acc.x))));
                    acc.y = fmaf(w00, v00.y, fmaf(w01, v01.y, fmaf(w10, v10.y, fmaf(w11, v11.y, acc.y))));
                    acc.z = fmaf(w00, v00.z, fmaf(w01, v01.z, fmaf(w10, v10.z, fmaf(w11, v11.z, acc.z))));
                    acc.w = fmaf(w00, v00.w, fmaf(w01, v01.w, fmaf(w10, v10.w, fmaf(w11, v11.w, acc.w))));
                } else if (m != 0) {
                    if (m & 1) {
                        const float4 v = __ldg(&val4_h[b00 + col4]);
                        acc.x = fmaf(w00, v.x, acc.x);
                        acc.y = fmaf(w00, v.y, acc.y);
                        acc.z = fmaf(w00, v.z, acc.z);
                        acc.w = fmaf(w00, v.w, acc.w);
                    }
                    if (m & 2) {
                        const float4 v = __ldg(&val4_h[b00 + stride4 + col4]);
                        acc.x = fmaf(w01, v.x, acc.x);
                        acc.y = fmaf(w01, v.y, acc.y);
                        acc.z = fmaf(w01, v.z, acc.z);
                        acc.w = fmaf(w01, v.w, acc.w);
                    }
                    if (m & 4) {
                        const float4 v = __ldg(&val4_h[b10 + col4]);
                        acc.x = fmaf(w10, v.x, acc.x);
                        acc.y = fmaf(w10, v.y, acc.y);
                        acc.z = fmaf(w10, v.z, acc.z);
                        acc.w = fmaf(w10, v.w, acc.w);
                    }
                    if (m & 8) {
                        const float4 v = __ldg(&val4_h[b10 + stride4 + col4]);
                        acc.x = fmaf(w11, v.x, acc.x);
                        acc.y = fmaf(w11, v.y, acc.y);
                        acc.z = fmaf(w11, v.z, acc.z);
                        acc.w = fmaf(w11, v.w, acc.w);
                    }
                }
            }
        }

        st_stream_v4(&output4[static_cast<size_t>(qh) * vec4_dim + col4], acc);
    }
}

__global__ __launch_bounds__(kThreads) void ms_deform_attn_scalar_general_kernel(
    const float* __restrict__ value,
    const int* __restrict__ spatial_shapes,
    const float* __restrict__ sampling_loc,
    const float* __restrict__ attn_weight,
    float* __restrict__ output,
    int num_queries,
    int num_heads,
    int head_dim,
    int num_levels,
    int num_points,
    int sub_group,
    int q_per_block,
    int q_tiles) {
    __shared__ int s_lh[kMaxSmemLevels];
    __shared__ int s_lw[kMaxSmemLevels];
    __shared__ int s_lstart[kMaxSmemLevels];

    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0 && num_levels <= kMaxSmemLevels) {
        int pref = 0;
        for (int l = 0; l < num_levels; ++l) {
            const int lh = __ldg(&spatial_shapes[2 * l]);
            const int lw = __ldg(&spatial_shapes[2 * l + 1]);
            s_lh[l] = lh;
            s_lw[l] = lw;
            s_lstart[l] = pref;
            pref += lh * lw;
        }
    }
    __syncthreads();

    const int local_q = tid / sub_group;
    const int c = tid - local_q * sub_group;
    if (local_q >= q_per_block) {
        return;
    }

    const int blk = static_cast<int>(blockIdx.x);
    const int h = blk / q_tiles;
    const int q_tile = blk - h * q_tiles;
    const int q = q_tile * q_per_block + local_q;
    if (q >= num_queries) {
        return;
    }

    const int qh = q * num_heads + h;
    const int lp_stride = num_levels * num_points;
    const float* loc_ptr = sampling_loc + static_cast<size_t>(qh) * lp_stride * 2;
    const float* aw_ptr = attn_weight + static_cast<size_t>(qh) * lp_stride;
    const int stride_s = num_heads * head_dim;
    const float* val_h = value + static_cast<size_t>(h) * head_dim;

    for (int d = c; d < head_dim; d += sub_group) {
        float acc = 0.0f;
        int run_start = 0;

        for (int l = 0; l < num_levels; ++l) {
            int lh, lw, lstart;
            if (num_levels <= kMaxSmemLevels) {
                lh = s_lh[l];
                lw = s_lw[l];
                lstart = s_lstart[l];
            } else {
                lh = __ldg(&spatial_shapes[2 * l]);
                lw = __ldg(&spatial_shapes[2 * l + 1]);
                lstart = run_start;
                run_start += lh * lw;
            }

            for (int p = 0; p < num_points; ++p) {
                const int s_idx = l * num_points + p;
                const float lx = __ldg(&loc_ptr[2 * s_idx]);
                const float ly = __ldg(&loc_ptr[2 * s_idx + 1]);
                const float aw = __ldg(&aw_ptr[s_idx]);
                int m, b00, b10;
                float w00, w01, w10, w11;
                prepare_sample_geom(
                    lx, ly, aw, lh, lw, lstart, stride_s,
                    m, b00, b10, w00, w01, w10, w11);
                if (m & 1) acc = fmaf(w00, __ldg(&val_h[b00 + d]), acc);
                if (m & 2) acc = fmaf(w01, __ldg(&val_h[b00 + stride_s + d]), acc);
                if (m & 4) acc = fmaf(w10, __ldg(&val_h[b10 + d]), acc);
                if (m & 8) acc = fmaf(w11, __ldg(&val_h[b10 + stride_s + d]), acc);
            }
        }

        output[static_cast<size_t>(qh) * head_dim + d] = acc;
    }
}

}  // namespace

extern "C" void solve(
    const float* value,
    const int* spatial_shapes,
    const float* sampling_loc,
    const float* attn_weight,
    float* output,
    int num_queries,
    int num_heads,
    int head_dim,
    int num_levels,
    int num_points) {
    if (num_queries <= 0 || num_heads <= 0 || head_dim <= 0 || num_levels <= 0 || num_points <= 0) {
        return;
    }

    const bool aligned_v4 =
        ((reinterpret_cast<uintptr_t>(value) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(output) & 15u) == 0u);
    const bool aligned_loc4_aw2 =
        ((reinterpret_cast<uintptr_t>(sampling_loc) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(attn_weight) & 7u) == 0u);
    const bool aligned_loc2 = ((reinterpret_cast<uintptr_t>(sampling_loc) & 7u) == 0u);

    if (head_dim == 32 && aligned_v4) {
        constexpr int kQPerBlock = kThreads / 8;
        const int q_tiles = (num_queries + kQPerBlock - 1) / kQPerBlock;
        const int blocks = q_tiles * num_heads;
        if (num_levels == 4 && num_points == 4 && aligned_loc4_aw2) {
            ms_deform_attn_d32_l4_p4_kernel<<<blocks, kThreads>>>(
                reinterpret_cast<const float4*>(value),
                spatial_shapes,
                reinterpret_cast<const float4*>(sampling_loc),
                reinterpret_cast<const float2*>(attn_weight),
                reinterpret_cast<float4*>(output),
                num_queries,
                num_heads,
                q_tiles);
            return;
        }
        if (aligned_loc2) {
            ms_deform_attn_d32_general_kernel<<<blocks, kThreads>>>(
                reinterpret_cast<const float4*>(value),
                spatial_shapes,
                reinterpret_cast<const float2*>(sampling_loc),
                attn_weight,
                reinterpret_cast<float4*>(output),
                num_queries,
                num_heads,
                num_levels,
                num_points,
                q_tiles);
            return;
        }
    }

    if ((head_dim & 3) == 0 && aligned_v4 && aligned_loc2) {
        const int vec4_dim = head_dim >> 2;
        if (vec4_dim >= 16) {
            constexpr int kQBlk = kThreads / 16;
            const int q_tiles = (num_queries + kQBlk - 1) / kQBlk;
            ms_deform_attn_vec4_general_kernel<16><<<q_tiles * num_heads, kThreads>>>(
                reinterpret_cast<const float4*>(value),
                spatial_shapes,
                reinterpret_cast<const float2*>(sampling_loc),
                attn_weight,
                reinterpret_cast<float4*>(output),
                num_queries, num_heads, vec4_dim, num_levels, num_points, q_tiles);
        } else if (vec4_dim >= 4) {
            constexpr int kQBlk = kThreads / 4;
            const int q_tiles = (num_queries + kQBlk - 1) / kQBlk;
            ms_deform_attn_vec4_general_kernel<4><<<q_tiles * num_heads, kThreads>>>(
                reinterpret_cast<const float4*>(value),
                spatial_shapes,
                reinterpret_cast<const float2*>(sampling_loc),
                attn_weight,
                reinterpret_cast<float4*>(output),
                num_queries, num_heads, vec4_dim, num_levels, num_points, q_tiles);
        } else {
            constexpr int kQBlk = kThreads;
            const int q_tiles = (num_queries + kQBlk - 1) / kQBlk;
            ms_deform_attn_vec4_general_kernel<1><<<q_tiles * num_heads, kThreads>>>(
                reinterpret_cast<const float4*>(value),
                spatial_shapes,
                reinterpret_cast<const float2*>(sampling_loc),
                attn_weight,
                reinterpret_cast<float4*>(output),
                num_queries, num_heads, vec4_dim, num_levels, num_points, q_tiles);
        }
        return;
    }

    int sub_group = 1;
    while (sub_group < 32 && sub_group < head_dim) {
        sub_group <<= 1;
    }
    const int q_per_block = kThreads / sub_group;
    const int q_tiles = (num_queries + q_per_block - 1) / q_per_block;
    ms_deform_attn_scalar_general_kernel<<<q_tiles * num_heads, kThreads>>>(
        value, spatial_shapes, sampling_loc, attn_weight, output,
        num_queries, num_heads, head_dim, num_levels, num_points,
        sub_group, q_per_block, q_tiles);
}
