#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#ifndef MINP_USE_CS
#define MINP_USE_CS 1
#endif

#ifndef MINP_FUSE_SCATTER
#define MINP_FUSE_SCATTER 1
#endif

#ifndef MINP_TARGET_BLOCKS
#define MINP_TARGET_BLOCKS 320
#endif

#ifndef MINP_ONEPASS
#define MINP_ONEPASS 1
#endif

namespace {

constexpr int kWarpSize = 32;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / kWarpSize;
constexpr int kMaxRows = 256;
constexpr int kMaxSplits = 32;
constexpr int kMaxSparsePerRow = 4096;  // 256 * 4,096 * 8 B = 8.0 MiB BSS
constexpr unsigned kFullMask = 0xffffffffu;

// Static BSS state for multi-split wave-balanced wide-vocabulary execution (zero cudaMalloc!).
__device__ float g_split_max[kMaxRows * kMaxSplits];
__device__ double g_split_denom[kMaxRows * kMaxSplits];
__device__ unsigned int g_row_retired[kMaxRows];
__device__ float g_row_max[kMaxRows];
__device__ float g_row_inv_denom[kMaxRows];
__device__ unsigned int g_row_cand_cnt[kMaxRows];
__device__ int g_cand_col[kMaxRows * kMaxSparsePerRow];
__device__ float g_cand_exp[kMaxRows * kMaxSparsePerRow];

__device__ __forceinline__ float vec4_max(const float4& v) {
    return fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
}

__device__ __forceinline__ void store_f4_cs(float4* dst, const float4& v) {
#if MINP_USE_CS && (__CUDA_ARCH__ >= 700)
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
#else
    *dst = v;
#endif
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(kFullMask, val, offset));
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_sum_f32(float val) {
    #pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(kFullMask, val, offset);
    }
    return val;
}

__device__ __forceinline__ void record_vec4_survivors(
    const float4& zv,
    int base_col,
    float row_max,
    float min_p,
    int row,
    size_t cand_row_base,
    float* local_denom) {
    const float ex = expf(zv.x - row_max);
    if (ex >= min_p) {
        *local_denom += ex;
        if (*reinterpret_cast<volatile unsigned int*>(&g_row_cand_cnt[row]) <=
            static_cast<unsigned int>(kMaxSparsePerRow)) {
            const unsigned int slot = atomicAdd(&g_row_cand_cnt[row], 1u);
            if (slot < static_cast<unsigned int>(kMaxSparsePerRow)) {
                g_cand_col[cand_row_base + slot] = base_col;
                g_cand_exp[cand_row_base + slot] = ex;
            }
        }
    }
    const float ey = expf(zv.y - row_max);
    if (ey >= min_p) {
        *local_denom += ey;
        if (*reinterpret_cast<volatile unsigned int*>(&g_row_cand_cnt[row]) <=
            static_cast<unsigned int>(kMaxSparsePerRow)) {
            const unsigned int slot = atomicAdd(&g_row_cand_cnt[row], 1u);
            if (slot < static_cast<unsigned int>(kMaxSparsePerRow)) {
                g_cand_col[cand_row_base + slot] = base_col + 1;
                g_cand_exp[cand_row_base + slot] = ey;
            }
        }
    }
    const float ez = expf(zv.z - row_max);
    if (ez >= min_p) {
        *local_denom += ez;
        if (*reinterpret_cast<volatile unsigned int*>(&g_row_cand_cnt[row]) <=
            static_cast<unsigned int>(kMaxSparsePerRow)) {
            const unsigned int slot = atomicAdd(&g_row_cand_cnt[row], 1u);
            if (slot < static_cast<unsigned int>(kMaxSparsePerRow)) {
                g_cand_col[cand_row_base + slot] = base_col + 2;
                g_cand_exp[cand_row_base + slot] = ez;
            }
        }
    }
    const float ew = expf(zv.w - row_max);
    if (ew >= min_p) {
        *local_denom += ew;
        if (*reinterpret_cast<volatile unsigned int*>(&g_row_cand_cnt[row]) <=
            static_cast<unsigned int>(kMaxSparsePerRow)) {
            const unsigned int slot = atomicAdd(&g_row_cand_cnt[row], 1u);
            if (slot < static_cast<unsigned int>(kMaxSparsePerRow)) {
                g_cand_col[cand_row_base + slot] = base_col + 3;
                g_cand_exp[cand_row_base + slot] = ew;
            }
        }
    }
}

// ============================================================================
// Tier 1A: Register-Cached Single-Pass float4 Kernel for Aligned V <= 4,096!
// ============================================================================
template <int kVecs>
__global__ __launch_bounds__(kThreads) void minp_reg_vec4_kernel(
    const float4* __restrict__ logits4,
    float4* __restrict__ probs4,
    float min_p,
    int vec_cols) {
    __shared__ float s_warp[kWarps];
    __shared__ float s_scalar;

    const int tid = threadIdx.x;
    const int lane = tid & (kWarpSize - 1);
    const int warp = tid >> 5;
    const size_t row_base = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(vec_cols);
    const float4* __restrict__ row_in4 = logits4 + row_base;
    float4* __restrict__ row_out4 = probs4 + row_base;

    float4 z_reg[kVecs];
    float local_max = -INFINITY;

    #pragma unroll
    for (int v = 0; v < kVecs; ++v) {
        const int c4 = v * kThreads + tid;
        if (c4 < vec_cols) {
            const float4 zv = __ldg(&row_in4[c4]);
            z_reg[v] = zv;
            local_max = fmaxf(local_max, vec4_max(zv));
        } else {
            z_reg[v] = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        }
    }

    local_max = warp_reduce_max(local_max);
    if (lane == 0) {
        s_warp[warp] = local_max;
    }
    __syncthreads();
    if (warp == 0) {
        float bmax = (lane < kWarps) ? s_warp[lane] : -INFINITY;
        bmax = warp_reduce_max(bmax);
        if (lane == 0) {
            s_scalar = bmax;
        }
    }
    __syncthreads();
    const float row_max = s_scalar;

    float local_sum = 0.0f;
    #pragma unroll
    for (int v = 0; v < kVecs; ++v) {
        const int c4 = v * kThreads + tid;
        if (c4 < vec_cols) {
            const float ex = expf(z_reg[v].x - row_max);
            const float ey = expf(z_reg[v].y - row_max);
            const float ez = expf(z_reg[v].z - row_max);
            const float ew = expf(z_reg[v].w - row_max);
            const float mx = (ex >= min_p) ? ex : 0.0f;
            const float my = (ey >= min_p) ? ey : 0.0f;
            const float mz = (ez >= min_p) ? ez : 0.0f;
            const float mw = (ew >= min_p) ? ew : 0.0f;
            z_reg[v] = make_float4(mx, my, mz, mw);
            local_sum += (mx + my) + (mz + mw);
        }
    }

    local_sum = warp_reduce_sum_f32(local_sum);
    if (lane == 0) {
        s_warp[warp] = local_sum;
    }
    __syncthreads();
    if (warp == 0 && lane == 0) {
        double bsum = 0.0;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            bsum += static_cast<double>(s_warp[w]);
        }
        s_scalar = static_cast<float>(1.0 / bsum);
    }
    __syncthreads();
    const float inv_denom = s_scalar;

    #pragma unroll
    for (int v = 0; v < kVecs; ++v) {
        const int c4 = v * kThreads + tid;
        if (c4 < vec_cols) {
            store_f4_cs(&row_out4[c4], make_float4(
                z_reg[v].x * inv_denom,
                z_reg[v].y * inv_denom,
                z_reg[v].z * inv_denom,
                z_reg[v].w * inv_denom));
        }
    }
}

// ============================================================================
// Tier 1B: Shared-Memory Single-Pass Kernel for V <= 8,192 (scalar or vec4)!
// ============================================================================
__global__ __launch_bounds__(kThreads) void minp_smem_single_pass_kernel(
    const float* __restrict__ logits,
    float* __restrict__ probs,
    float min_p,
    int V,
    bool aligned_vec4) {
    __shared__ float s_warp[kWarps];
    __shared__ float s_scalar;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    float* s_z = reinterpret_cast<float*>(smem_raw);

    const int tid = threadIdx.x;
    const int lane = tid & (kWarpSize - 1);
    const int warp = tid >> 5;
    const size_t row_offset = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(V);
    const float* __restrict__ row_in = logits + row_offset;
    float* __restrict__ row_out = probs + row_offset;

    float local_max = -INFINITY;
    if (aligned_vec4) {
        const int vec_cols = V >> 2;
        const float4* __restrict__ row_in4 = reinterpret_cast<const float4*>(row_in);
        float4* s_z4 = reinterpret_cast<float4*>(s_z);
        for (int c4 = tid; c4 < vec_cols; c4 += kThreads) {
            const float4 zv = __ldg(&row_in4[c4]);
            s_z4[c4] = zv;
            local_max = fmaxf(local_max, vec4_max(zv));
        }
    } else {
        for (int j = tid; j < V; j += kThreads) {
            const float z = __ldg(&row_in[j]);
            s_z[j] = z;
            local_max = fmaxf(local_max, z);
        }
    }

    local_max = warp_reduce_max(local_max);
    if (lane == 0) s_warp[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float bmax = (lane < kWarps) ? s_warp[lane] : -INFINITY;
        bmax = warp_reduce_max(bmax);
        if (lane == 0) s_scalar = bmax;
    }
    __syncthreads();
    const float row_max = s_scalar;

    float local_sum = 0.0f;
    for (int j = tid; j < V; j += kThreads) {
        const float e = expf(s_z[j] - row_max);
        const float m = (e >= min_p) ? e : 0.0f;
        s_z[j] = m;
        local_sum += m;
    }

    local_sum = warp_reduce_sum_f32(local_sum);
    if (lane == 0) s_warp[warp] = local_sum;
    __syncthreads();
    if (warp == 0 && lane == 0) {
        double bsum = 0.0;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            bsum += static_cast<double>(s_warp[w]);
        }
        s_scalar = static_cast<float>(1.0 / bsum);
    }
    __syncthreads();
    const float inv_denom = s_scalar;

    if (aligned_vec4) {
        const int vec_cols = V >> 2;
        const float4* s_z4 = reinterpret_cast<const float4*>(s_z);
        float4* __restrict__ row_out4 = reinterpret_cast<float4*>(row_out);
        for (int c4 = tid; c4 < vec_cols; c4 += kThreads) {
            const float4 mv = s_z4[c4];
            store_f4_cs(&row_out4[c4], make_float4(
                mv.x * inv_denom, mv.y * inv_denom, mv.z * inv_denom, mv.w * inv_denom));
        }
    } else {
        for (int j = tid; j < V; j += kThreads) {
            row_out[j] = s_z[j] * inv_denom;
        }
    }
}

// ============================================================================
// Tier 2 (Wide Vocabulary V > 8,192, e.g. Official B = 64, V = 128,000):
// 2-Launch Wave-Balanced Split-V + 4x-Unrolled `.cs` Zero-Fill + Fused Last-Split
// Sparse Scatter & Dense Overflow!
//   - Pass 1 (`minp_split_max_kernel`): 4x-unrolled `float4` `__ldg` row max +
//     last-split retirement + resets `g_row_cand_cnt[row] = 0`.
//   - Pass 2 (`minp_split_filter_scatter_kernel`): 4x-unrolled `float4` `__ldg` +
//     `st.global.cs.v4.f32` zero-fill + 16-float logit-floor fast-skip. When the
//     last split of `row` retires (`s_is_last`), ALL prior splits have completed
//     `__threadfence()`, so the retiring block immediately scatters the ~54 L2
//     survivors (or runs dense rewrite on overflow), eliminating Launch #3!
// ============================================================================
__global__ __launch_bounds__(kThreads) void minp_onepass_vec4_kernel(
    const float* __restrict__ logits,
    float* __restrict__ probs,
    float min_p,
    float logit_floor_offset,
    int V,
    int num_splits) {
    __shared__ float s_warp[kWarps];
    __shared__ float s_scalar;
    __shared__ unsigned int s_cand_cnt;
    __shared__ bool s_is_last;

    const int tid = threadIdx.x;
    const int lane = tid & (kWarpSize - 1);
    const int warp = tid >> 5;
    const int split_id = blockIdx.x;
    const int row = blockIdx.y;

    const size_t row_offset = static_cast<size_t>(row) * static_cast<size_t>(V);
    const float4* __restrict__ row_in4 = reinterpret_cast<const float4*>(logits + row_offset);
    float4* __restrict__ row_out4 = reinterpret_cast<float4*>(probs + row_offset);
    float* __restrict__ row_out = probs + row_offset;
    const size_t cand_row_base = static_cast<size_t>(row) * static_cast<size_t>(kMaxSparsePerRow);

    const int vec_cols = V >> 2;
    const int chunk_vecs = (vec_cols + num_splits - 1) / num_splits;
    const int start_vec = split_id * chunk_vecs;
    int end_vec = start_vec + chunk_vecs;
    if (end_vec > vec_cols) end_vec = vec_cols;
    const int len = end_vec - start_vec;
    const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    auto append_cand = [&](int col, float z_val) {
        const unsigned int slot = atomicAdd(&g_row_cand_cnt[row], 1u);
        if (slot < static_cast<unsigned int>(kMaxSparsePerRow)) {
            g_cand_col[cand_row_base + slot] = col;
            *reinterpret_cast<volatile float*>(&g_cand_exp[cand_row_base + slot]) = z_val;
        } else if (slot > static_cast<unsigned int>(kMaxSparsePerRow * 2)) {
            atomicExch(&g_row_cand_cnt[row], static_cast<unsigned int>(kMaxSparsePerRow + 1));
        }
    };

    float local_max = -INFINITY;
    const int ntiles = (len > 0) ? (len / kThreads) : 0;

    if (ntiles >= 4) {
        const int t0 = 0;
        const int t1 = 1;
        const int t2 = ntiles - 2;
        const int t3 = ntiles - 1;

        const int i0 = start_vec + t0 * kThreads + tid;
        const int i1 = start_vec + t1 * kThreads + tid;
        const int i2 = start_vec + t2 * kThreads + tid;
        const int i3 = start_vec + t3 * kThreads + tid;

        const float4 v0 = __ldg(&row_in4[i0]);
        const float4 v1 = __ldg(&row_in4[i1]);
        const float4 v2 = __ldg(&row_in4[i2]);
        const float4 v3 = __ldg(&row_in4[i3]);

        store_f4_cs(&row_out4[i0], zero4);
        store_f4_cs(&row_out4[i1], zero4);
        store_f4_cs(&row_out4[i2], zero4);
        store_f4_cs(&row_out4[i3], zero4);

        local_max = fmaxf(fmaxf(vec4_max(v0), vec4_max(v1)),
                          fmaxf(vec4_max(v2), vec4_max(v3)));
        float wmax = warp_reduce_max(local_max);
        if (lane == 0) s_warp[warp] = wmax;
        __syncthreads();
        if (warp == 0) {
            float smax = (lane < kWarps) ? s_warp[lane] : -INFINITY;
            smax = warp_reduce_max(smax);
            if (lane == 0) s_scalar = smax;
        }
        __syncthreads();
        float floor_val = s_scalar + logit_floor_offset;

        auto filter_v4 = [&](int c4, const float4& zv) {
            if (vec4_max(zv) >= floor_val) {
                const int bcol = c4 << 2;
                if (zv.x >= floor_val) append_cand(bcol, zv.x);
                if (zv.y >= floor_val) append_cand(bcol + 1, zv.y);
                if (zv.z >= floor_val) append_cand(bcol + 2, zv.z);
                if (zv.w >= floor_val) append_cand(bcol + 3, zv.w);
            }
        };

        filter_v4(i0, v0);
        filter_v4(i1, v1);
        filter_v4(i2, v2);
        filter_v4(i3, v3);

        int t = 2;
        const int mid_end = ntiles - 2;
        for (; t + 3 < mid_end; t += 4) {
            const int c0 = start_vec + t * kThreads + tid;
            const int c1 = c0 + kThreads;
            const int c2 = c0 + 2 * kThreads;
            const int c3 = c0 + 3 * kThreads;

            const float4 u0 = __ldg(&row_in4[c0]);
            const float4 u1 = __ldg(&row_in4[c1]);
            const float4 u2 = __ldg(&row_in4[c2]);
            const float4 u3 = __ldg(&row_in4[c3]);

            store_f4_cs(&row_out4[c0], zero4);
            store_f4_cs(&row_out4[c1], zero4);
            store_f4_cs(&row_out4[c2], zero4);
            store_f4_cs(&row_out4[c3], zero4);

            const float m01 = fmaxf(vec4_max(u0), vec4_max(u1));
            const float m23 = fmaxf(vec4_max(u2), vec4_max(u3));
            const float m0123 = fmaxf(m01, m23);
            if (m0123 > local_max) {
                local_max = m0123;
                floor_val = fmaxf(floor_val, local_max + logit_floor_offset);
            }
            if (m0123 >= floor_val) {
                filter_v4(c0, u0);
                filter_v4(c1, u1);
                filter_v4(c2, u2);
                filter_v4(c3, u3);
            }
        }
        for (; t < mid_end; ++t) {
            const int c4 = start_vec + t * kThreads + tid;
            const float4 zv = __ldg(&row_in4[c4]);
            store_f4_cs(&row_out4[c4], zero4);
            const float vmax = vec4_max(zv);
            if (vmax > local_max) {
                local_max = vmax;
                floor_val = fmaxf(floor_val, local_max + logit_floor_offset);
            }
            filter_v4(c4, zv);
        }

        const int rem_c4 = start_vec + ntiles * kThreads + tid;
        if (rem_c4 < end_vec) {
            const float4 zv = __ldg(&row_in4[rem_c4]);
            store_f4_cs(&row_out4[rem_c4], zero4);
            const float vmax = vec4_max(zv);
            local_max = fmaxf(local_max, vmax);
            if (vmax >= floor_val) {
                const int bcol = rem_c4 << 2;
                if (zv.x >= floor_val) append_cand(bcol, zv.x);
                if (zv.y >= floor_val) append_cand(bcol + 1, zv.y);
                if (zv.z >= floor_val) append_cand(bcol + 2, zv.z);
                if (zv.w >= floor_val) append_cand(bcol + 3, zv.w);
            }
        }
    } else if (len > 0) {
        const int i0 = start_vec + tid;
        float4 v0 = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        if (i0 < end_vec) {
            v0 = __ldg(&row_in4[i0]);
            store_f4_cs(&row_out4[i0], zero4);
            local_max = vec4_max(v0);
        }
        float wmax = warp_reduce_max(local_max);
        if (lane == 0) s_warp[warp] = wmax;
        __syncthreads();
        if (warp == 0) {
            float smax = (lane < kWarps) ? s_warp[lane] : -INFINITY;
            smax = warp_reduce_max(smax);
            if (lane == 0) s_scalar = smax;
        }
        __syncthreads();
        float floor_val = s_scalar + logit_floor_offset;
        if (i0 < end_vec && vec4_max(v0) >= floor_val) {
            const int bcol = i0 << 2;
            if (v0.x >= floor_val) append_cand(bcol, v0.x);
            if (v0.y >= floor_val) append_cand(bcol + 1, v0.y);
            if (v0.z >= floor_val) append_cand(bcol + 2, v0.z);
            if (v0.w >= floor_val) append_cand(bcol + 3, v0.w);
        }
        for (int c4 = start_vec + kThreads + tid; c4 < end_vec; c4 += kThreads) {
            const float4 zv = __ldg(&row_in4[c4]);
            store_f4_cs(&row_out4[c4], zero4);
            const float vmax = vec4_max(zv);
            local_max = fmaxf(local_max, vmax);
            if (vmax >= floor_val) {
                const int bcol = c4 << 2;
                if (zv.x >= floor_val) append_cand(bcol, zv.x);
                if (zv.y >= floor_val) append_cand(bcol + 1, zv.y);
                if (zv.z >= floor_val) append_cand(bcol + 2, zv.z);
                if (zv.w >= floor_val) append_cand(bcol + 3, zv.w);
            }
        }
    }

    float wmax = warp_reduce_max(local_max);
    if (lane == 0) s_warp[warp] = wmax;
    __syncthreads();
    if (warp == 0) {
        float bmax = (lane < kWarps) ? s_warp[lane] : -INFINITY;
        bmax = warp_reduce_max(bmax);
        if (lane == 0) {
            if (num_splits == 1) {
                s_scalar = bmax;
                s_cand_cnt = g_row_cand_cnt[row];
                s_is_last = true;
            } else {
                *reinterpret_cast<volatile float*>(&g_split_max[row * kMaxSplits + split_id]) = bmax;
                __threadfence();
                const unsigned int prev = atomicAdd(&g_row_retired[row], 1u);
                s_is_last = (prev == static_cast<unsigned int>(num_splits - 1));
            }
        }
    }
    __syncthreads();

    if (!s_is_last) {
        return;
    }

    if (num_splits > 1) {
        __threadfence();
        if (warp == 0) {
            float rmax = (lane < num_splits)
                             ? (*reinterpret_cast<volatile float*>(&g_split_max[row * kMaxSplits + lane]))
                             : -INFINITY;
            rmax = warp_reduce_max(rmax);
            if (lane == 0) {
                s_scalar = rmax;
                s_cand_cnt = g_row_cand_cnt[row];
            }
        }
        __syncthreads();
    }

    const float true_row_max = s_scalar;
    const unsigned int cand_cnt = s_cand_cnt;

    if (cand_cnt <= static_cast<unsigned int>(kMaxSparsePerRow)) {
        const int cnt = static_cast<int>(cand_cnt);
        float lsum = 0.0f;
        for (int i = tid; i < cnt; i += kThreads) {
            const float z = *reinterpret_cast<volatile float*>(&g_cand_exp[cand_row_base + i]);
            const float e = expf(z - true_row_max);
            if (e >= min_p) {
                lsum += e;
            }
        }
        lsum = warp_reduce_sum_f32(lsum);
        if (lane == 0) s_warp[warp] = lsum;
        __syncthreads();
        if (warp == 0 && lane == 0) {
            double bsum = 0.0;
            #pragma unroll
            for (int w = 0; w < kWarps; ++w) bsum += static_cast<double>(s_warp[w]);
            s_scalar = static_cast<float>(1.0 / bsum);
        }
        __syncthreads();
        const float inv_denom = s_scalar;

        for (int i = tid; i < cnt; i += kThreads) {
            const int col = g_cand_col[cand_row_base + i];
            const float z = *reinterpret_cast<volatile float*>(&g_cand_exp[cand_row_base + i]);
            const float e = expf(z - true_row_max);
            if (e >= min_p) {
                row_out[col] = e * inv_denom;
            }
        }
    } else {
        float lsum = 0.0f;
        for (int c4 = tid; c4 < vec_cols; c4 += kThreads) {
            const float4 zv = __ldg(&row_in4[c4]);
            const float ex = expf(zv.x - true_row_max);
            const float ey = expf(zv.y - true_row_max);
            const float ez = expf(zv.z - true_row_max);
            const float ew = expf(zv.w - true_row_max);
            if (ex >= min_p) lsum += ex;
            if (ey >= min_p) lsum += ey;
            if (ez >= min_p) lsum += ez;
            if (ew >= min_p) lsum += ew;
        }
        lsum = warp_reduce_sum_f32(lsum);
        if (lane == 0) s_warp[warp] = lsum;
        __syncthreads();
        if (warp == 0 && lane == 0) {
            double bsum = 0.0;
            #pragma unroll
            for (int w = 0; w < kWarps; ++w) bsum += static_cast<double>(s_warp[w]);
            s_scalar = static_cast<float>(1.0 / bsum);
        }
        __syncthreads();
        const float inv_denom = s_scalar;

        for (int c4 = tid; c4 < vec_cols; c4 += kThreads) {
            const float4 zv = __ldg(&row_in4[c4]);
            const float ex = expf(zv.x - true_row_max);
            const float ey = expf(zv.y - true_row_max);
            const float ez = expf(zv.z - true_row_max);
            const float ew = expf(zv.w - true_row_max);
            store_f4_cs(&row_out4[c4], make_float4(
                (ex >= min_p) ? (ex * inv_denom) : 0.0f,
                (ey >= min_p) ? (ey * inv_denom) : 0.0f,
                (ez >= min_p) ? (ez * inv_denom) : 0.0f,
                (ew >= min_p) ? (ew * inv_denom) : 0.0f));
        }
    }

    __syncthreads();
    if (tid == 0) {
        g_row_cand_cnt[row] = 0u;
        atomicExch(&g_row_retired[row], 0u);
    }
}

__global__ __launch_bounds__(kThreads) void minp_split_max_kernel(
    const float* __restrict__ logits,
    int V,
    int num_splits,
    bool aligned_vec4) {
    __shared__ float s_warp[kWarps];
    __shared__ bool s_is_last;

    const int tid = threadIdx.x;
    const int lane = tid & (kWarpSize - 1);
    const int warp = tid >> 5;
    const int split_id = blockIdx.x;
    const int row = blockIdx.y;
    const float* __restrict__ row_in =
        logits + static_cast<size_t>(row) * static_cast<size_t>(V);

    if (split_id == 0 && tid == 0) {
        g_row_cand_cnt[row] = 0u;
    }

    float local_max = -INFINITY;
    if (aligned_vec4) {
        const int vec_cols = V >> 2;
        const int chunk_vecs = (vec_cols + num_splits - 1) / num_splits;
        const int start_vec = split_id * chunk_vecs;
        int end_vec = start_vec + chunk_vecs;
        if (end_vec > vec_cols) end_vec = vec_cols;

        const float4* __restrict__ row_in4 = reinterpret_cast<const float4*>(row_in);
        int c4 = start_vec + tid;
        for (; c4 + 3 * kThreads < end_vec; c4 += 4 * kThreads) {
            const float4 v0 = __ldg(&row_in4[c4]);
            const float4 v1 = __ldg(&row_in4[c4 + kThreads]);
            const float4 v2 = __ldg(&row_in4[c4 + 2 * kThreads]);
            const float4 v3 = __ldg(&row_in4[c4 + 3 * kThreads]);
            local_max = fmaxf(local_max, fmaxf(vec4_max(v0), vec4_max(v1)));
            local_max = fmaxf(local_max, fmaxf(vec4_max(v2), vec4_max(v3)));
        }
        for (; c4 < end_vec; c4 += kThreads) {
            local_max = fmaxf(local_max, vec4_max(__ldg(&row_in4[c4])));
        }
    } else {
        const int chunk_cols = (V + num_splits - 1) / num_splits;
        const int start_col = split_id * chunk_cols;
        int end_col = start_col + chunk_cols;
        if (end_col > V) end_col = V;

        for (int j = start_col + tid; j < end_col; j += kThreads) {
            local_max = fmaxf(local_max, __ldg(&row_in[j]));
        }
    }

    local_max = warp_reduce_max(local_max);
    if (lane == 0) s_warp[warp] = local_max;
    __syncthreads();

    if (warp == 0) {
        float bmax = (lane < kWarps) ? s_warp[lane] : -INFINITY;
        bmax = warp_reduce_max(bmax);
        if (lane == 0) {
            if (num_splits == 1) {
                g_row_max[row] = bmax;
                s_is_last = false;
            } else {
                *reinterpret_cast<volatile float*>(&g_split_max[row * kMaxSplits + split_id]) = bmax;
                __threadfence();
                const unsigned int prev = atomicAdd(&g_row_retired[row], 1u);
                s_is_last = (prev == static_cast<unsigned int>(num_splits - 1));
            }
        }
    }
    __syncthreads();

    if (s_is_last && warp == 0) {
        float rmax = (lane < num_splits)
                         ? (*reinterpret_cast<volatile float*>(&g_split_max[row * kMaxSplits + lane]))
                         : -INFINITY;
        rmax = warp_reduce_max(rmax);
        if (lane == 0) {
            atomicExch(&g_row_retired[row], 0u);
            g_row_max[row] = rmax;
        }
    }
}

__global__ __launch_bounds__(kThreads) void minp_split_filter_scatter_kernel(
    const float* __restrict__ logits,
    float* __restrict__ probs,
    float min_p,
    float logit_floor_offset,
    int V,
    int num_splits,
    bool aligned_vec4) {
    __shared__ float s_warp[kWarps];
    __shared__ float s_inv_denom;
    __shared__ unsigned int s_cand_cnt;
    __shared__ bool s_is_last;

    const int tid = threadIdx.x;
    const int lane = tid & (kWarpSize - 1);
    const int warp = tid >> 5;
    const int split_id = blockIdx.x;
    const int row = blockIdx.y;

    const size_t row_offset = static_cast<size_t>(row) * static_cast<size_t>(V);
    const float* __restrict__ row_in = logits + row_offset;
    float* __restrict__ row_out = probs + row_offset;
    const float row_max = g_row_max[row];
    const float safe_logit_floor = row_max + logit_floor_offset;
    const size_t cand_row_base = static_cast<size_t>(row) * static_cast<size_t>(kMaxSparsePerRow);

    float local_denom = 0.0f;

    if (aligned_vec4) {
        const int vec_cols = V >> 2;
        const int chunk_vecs = (vec_cols + num_splits - 1) / num_splits;
        const int start_vec = split_id * chunk_vecs;
        int end_vec = start_vec + chunk_vecs;
        if (end_vec > vec_cols) end_vec = vec_cols;

        const float4* __restrict__ row_in4 = reinterpret_cast<const float4*>(row_in);
        float4* __restrict__ row_out4 = reinterpret_cast<float4*>(row_out);
        const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        int c4 = start_vec + tid;
        for (; c4 + 3 * kThreads < end_vec; c4 += 4 * kThreads) {
            const float4 v0 = __ldg(&row_in4[c4]);
            const float4 v1 = __ldg(&row_in4[c4 + kThreads]);
            const float4 v2 = __ldg(&row_in4[c4 + 2 * kThreads]);
            const float4 v3 = __ldg(&row_in4[c4 + 3 * kThreads]);

            store_f4_cs(&row_out4[c4], zero4);
            store_f4_cs(&row_out4[c4 + kThreads], zero4);
            store_f4_cs(&row_out4[c4 + 2 * kThreads], zero4);
            store_f4_cs(&row_out4[c4 + 3 * kThreads], zero4);

            const float m0 = vec4_max(v0);
            const float m1 = vec4_max(v1);
            const float m2 = vec4_max(v2);
            const float m3 = vec4_max(v3);
            if (fmaxf(fmaxf(m0, m1), fmaxf(m2, m3)) >= safe_logit_floor) {
                if (m0 >= safe_logit_floor) {
                    record_vec4_survivors(v0, c4 << 2, row_max, min_p, row, cand_row_base, &local_denom);
                }
                if (m1 >= safe_logit_floor) {
                    record_vec4_survivors(v1, (c4 + kThreads) << 2, row_max, min_p, row, cand_row_base, &local_denom);
                }
                if (m2 >= safe_logit_floor) {
                    record_vec4_survivors(v2, (c4 + 2 * kThreads) << 2, row_max, min_p, row, cand_row_base, &local_denom);
                }
                if (m3 >= safe_logit_floor) {
                    record_vec4_survivors(v3, (c4 + 3 * kThreads) << 2, row_max, min_p, row, cand_row_base, &local_denom);
                }
            }
        }
        for (; c4 < end_vec; c4 += kThreads) {
            const float4 zv = __ldg(&row_in4[c4]);
            store_f4_cs(&row_out4[c4], zero4);
            if (vec4_max(zv) >= safe_logit_floor) {
                record_vec4_survivors(zv, c4 << 2, row_max, min_p, row, cand_row_base, &local_denom);
            }
        }
    } else {
        const int chunk_cols = (V + num_splits - 1) / num_splits;
        const int start_col = split_id * chunk_cols;
        int end_col = start_col + chunk_cols;
        if (end_col > V) end_col = V;

        for (int j = start_col + tid; j < end_col; j += kThreads) {
            const float z = __ldg(&row_in[j]);
            row_out[j] = 0.0f;
            if (z >= safe_logit_floor) {
                const float e = expf(z - row_max);
                if (e >= min_p) {
                    local_denom += e;
                    if (*reinterpret_cast<volatile unsigned int*>(&g_row_cand_cnt[row]) <=
                        static_cast<unsigned int>(kMaxSparsePerRow)) {
                        const unsigned int slot = atomicAdd(&g_row_cand_cnt[row], 1u);
                        if (slot < static_cast<unsigned int>(kMaxSparsePerRow)) {
                            g_cand_col[cand_row_base + slot] = j;
                            g_cand_exp[cand_row_base + slot] = e;
                        }
                    }
                }
            }
        }
    }

    local_denom = warp_reduce_sum_f32(local_denom);
    if (lane == 0) s_warp[warp] = local_denom;
    __syncthreads();

    if (warp == 0 && lane == 0) {
        double bsum = 0.0;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            bsum += static_cast<double>(s_warp[w]);
        }

        if (num_splits == 1) {
            const float inv_d = static_cast<float>(1.0 / bsum);
            g_row_inv_denom[row] = inv_d;
            s_inv_denom = inv_d;
            s_cand_cnt = *reinterpret_cast<volatile unsigned int*>(&g_row_cand_cnt[row]);
            s_is_last = true;
        } else {
            *reinterpret_cast<volatile double*>(&g_split_denom[row * kMaxSplits + split_id]) = bsum;
            __threadfence();
            const unsigned int prev = atomicAdd(&g_row_retired[row], 1u);
            if (prev == static_cast<unsigned int>(num_splits - 1)) {
                __threadfence();
                double rsum = 0.0;
                for (int s = 0; s < num_splits; ++s) {
                    rsum += *reinterpret_cast<volatile double*>(
                        &g_split_denom[row * kMaxSplits + s]);
                }
                atomicExch(&g_row_retired[row], 0u);
                const float inv_d = static_cast<float>(1.0 / rsum);
                g_row_inv_denom[row] = inv_d;
                s_inv_denom = inv_d;
                s_cand_cnt = *reinterpret_cast<volatile unsigned int*>(&g_row_cand_cnt[row]);
                s_is_last = true;
            } else {
                s_is_last = false;
            }
        }
    }
    __syncthreads();

#if MINP_FUSE_SCATTER
    if (s_is_last) {
        const float inv_denom = s_inv_denom;
        const unsigned int cand_cnt = s_cand_cnt;
        if (cand_cnt <= static_cast<unsigned int>(kMaxSparsePerRow)) {
            const int cnt = static_cast<int>(cand_cnt);
            for (int i = tid; i < cnt; i += kThreads) {
                const int col = *reinterpret_cast<const volatile int*>(
                    &g_cand_col[cand_row_base + static_cast<size_t>(i)]);
                const float e = *reinterpret_cast<const volatile float*>(
                    &g_cand_exp[cand_row_base + static_cast<size_t>(i)]);
                row_out[col] = e * inv_denom;
            }
        } else if (aligned_vec4) {
            const int vec_cols = V >> 2;
            const float4* __restrict__ row_in4 = reinterpret_cast<const float4*>(row_in);
            float4* __restrict__ row_out4 = reinterpret_cast<float4*>(row_out);
            for (int c4 = tid; c4 < vec_cols; c4 += kThreads) {
                const float4 zv = __ldg(&row_in4[c4]);
                const float ex = expf(zv.x - row_max);
                const float ey = expf(zv.y - row_max);
                const float ez = expf(zv.z - row_max);
                const float ew = expf(zv.w - row_max);
                store_f4_cs(&row_out4[c4], make_float4(
                    (ex >= min_p) ? (ex * inv_denom) : 0.0f,
                    (ey >= min_p) ? (ey * inv_denom) : 0.0f,
                    (ez >= min_p) ? (ez * inv_denom) : 0.0f,
                    (ew >= min_p) ? (ew * inv_denom) : 0.0f));
            }
        } else {
            for (int j = tid; j < V; j += kThreads) {
                const float e = expf(__ldg(&row_in[j]) - row_max);
                row_out[j] = (e >= min_p) ? (e * inv_denom) : 0.0f;
            }
        }
    }
#else
    (void)s_inv_denom;
    (void)s_cand_cnt;
    (void)s_is_last;
#endif
}

// Optional 3rd-pass kernel retained ONLY for ablation when MINP_FUSE_SCATTER == 0.
__global__ __launch_bounds__(kThreads) void minp_scatter_or_dense_kernel(
    const float* __restrict__ logits,
    float* __restrict__ probs,
    float min_p,
    int V,
    int num_splits,
    bool aligned_vec4) {
    const int tid = threadIdx.x;
    const int split_id = blockIdx.x;
    const int row = blockIdx.y;

    const unsigned int cand_cnt = g_row_cand_cnt[row];
    const float inv_denom = g_row_inv_denom[row];
    const size_t row_offset = static_cast<size_t>(row) * static_cast<size_t>(V);
    float* __restrict__ row_out = probs + row_offset;

    if (cand_cnt <= static_cast<unsigned int>(kMaxSparsePerRow)) {
        if (split_id == 0) {
            const size_t cand_row_base =
                static_cast<size_t>(row) * static_cast<size_t>(kMaxSparsePerRow);
            const int cnt = static_cast<int>(cand_cnt);
            for (int i = tid; i < cnt; i += kThreads) {
                const int col = g_cand_col[cand_row_base + static_cast<size_t>(i)];
                const float e = g_cand_exp[cand_row_base + static_cast<size_t>(i)];
                row_out[col] = e * inv_denom;
            }
        }
        return;
    }

    const float* __restrict__ row_in = logits + row_offset;
    const float row_max = g_row_max[row];

    if (aligned_vec4) {
        const int vec_cols = V >> 2;
        const int chunk_vecs = (vec_cols + num_splits - 1) / num_splits;
        const int start_vec = split_id * chunk_vecs;
        int end_vec = start_vec + chunk_vecs;
        if (end_vec > vec_cols) end_vec = vec_cols;

        const float4* __restrict__ row_in4 = reinterpret_cast<const float4*>(row_in);
        float4* __restrict__ row_out4 = reinterpret_cast<float4*>(row_out);
        for (int c4 = start_vec + tid; c4 < end_vec; c4 += kThreads) {
            const float4 zv = __ldg(&row_in4[c4]);
            const float ex = expf(zv.x - row_max);
            const float ey = expf(zv.y - row_max);
            const float ez = expf(zv.z - row_max);
            const float ew = expf(zv.w - row_max);
            store_f4_cs(&row_out4[c4], make_float4(
                (ex >= min_p) ? (ex * inv_denom) : 0.0f,
                (ey >= min_p) ? (ey * inv_denom) : 0.0f,
                (ez >= min_p) ? (ez * inv_denom) : 0.0f,
                (ew >= min_p) ? (ew * inv_denom) : 0.0f));
        }
    } else {
        const int chunk_cols = (V + num_splits - 1) / num_splits;
        const int start_col = split_id * chunk_cols;
        int end_col = start_col + chunk_cols;
        if (end_col > V) end_col = V;

        for (int j = start_col + tid; j < end_col; j += kThreads) {
            const float e = expf(__ldg(&row_in[j]) - row_max);
            row_out[j] = (e >= min_p) ? (e * inv_denom) : 0.0f;
        }
    }
}

// BSS-free fallback for B > kMaxRows (256) with V > 8,192.
__global__ __launch_bounds__(kThreads) void minp_large_batch_row_kernel(
    const float* __restrict__ logits,
    float* __restrict__ probs,
    float min_p,
    int V) {
    __shared__ float s_warp[kWarps];
    __shared__ float s_scalar;

    const int tid = threadIdx.x;
    const int lane = tid & (kWarpSize - 1);
    const int warp = tid >> 5;
    const size_t row_offset = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(V);
    const float* __restrict__ row_in = logits + row_offset;
    float* __restrict__ row_out = probs + row_offset;

    float local_max = -INFINITY;
    for (int j = tid; j < V; j += kThreads) {
        local_max = fmaxf(local_max, __ldg(&row_in[j]));
    }
    local_max = warp_reduce_max(local_max);
    if (lane == 0) s_warp[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float bmax = (lane < kWarps) ? s_warp[lane] : -INFINITY;
        bmax = warp_reduce_max(bmax);
        if (lane == 0) s_scalar = bmax;
    }
    __syncthreads();
    const float row_max = s_scalar;

    float local_sum = 0.0f;
    for (int j = tid; j < V; j += kThreads) {
        const float e = expf(__ldg(&row_in[j]) - row_max);
        if (e >= min_p) local_sum += e;
    }
    local_sum = warp_reduce_sum_f32(local_sum);
    if (lane == 0) s_warp[warp] = local_sum;
    __syncthreads();
    if (warp == 0 && lane == 0) {
        double bsum = 0.0;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) bsum += static_cast<double>(s_warp[w]);
        s_scalar = static_cast<float>(1.0 / bsum);
    }
    __syncthreads();
    const float inv_denom = s_scalar;

    for (int j = tid; j < V; j += kThreads) {
        const float e = expf(__ldg(&row_in[j]) - row_max);
        row_out[j] = (e >= min_p) ? (e * inv_denom) : 0.0f;
    }
}

}  // namespace

extern "C" void solve(const float* logits, float* probs, float min_p, int B, int V) {
    if (B <= 0 || V <= 0) {
        return;
    }

    const bool aligned_vec4 =
        ((V & 3) == 0) &&
        (((reinterpret_cast<uintptr_t>(logits) | reinterpret_cast<uintptr_t>(probs)) & 15u) == 0u);

    // Tier 1A: Aligned V <= 4,096 -> Single-launch register-cached float4 kernel!
    if (aligned_vec4 && V <= 4096) {
        const int vec_cols = V >> 2;
        const float4* logits4 = reinterpret_cast<const float4*>(logits);
        float4* probs4 = reinterpret_cast<float4*>(probs);
        if (V <= 1024) {
            minp_reg_vec4_kernel<1><<<B, kThreads>>>(logits4, probs4, min_p, vec_cols);
        } else if (V <= 2048) {
            minp_reg_vec4_kernel<2><<<B, kThreads>>>(logits4, probs4, min_p, vec_cols);
        } else {
            minp_reg_vec4_kernel<4><<<B, kThreads>>>(logits4, probs4, min_p, vec_cols);
        }
        return;
    }

    // Tier 1B: V <= 8,192 -> Single-launch shared-memory kernel (<= 32 KiB dynamic smem)!
    if (V <= 8192) {
        const size_t smem_bytes = static_cast<size_t>(V) * sizeof(float);
        minp_smem_single_pass_kernel<<<B, kThreads, smem_bytes>>>(
            logits, probs, min_p, V, aligned_vec4);
        return;
    }

    if (B > kMaxRows) {
        minp_large_batch_row_kernel<<<B, kThreads>>>(logits, probs, min_p, V);
        return;
    }

    // Tier 2: Wide V > 8,192 (e.g., B = 64, V = 128,000) -> 2-Launch Wave-Balanced Split-V!
    int num_splits = (MINP_TARGET_BLOCKS + B - 1) / B;
    if (B == 64 && (MINP_TARGET_BLOCKS % 64) == 0) {
        num_splits = MINP_TARGET_BLOCKS / 64;
    }
    if (num_splits > kMaxSplits) num_splits = kMaxSplits;
    const int max_useful = (V + 4095) / 4096;
    if (num_splits > max_useful) num_splits = (max_useful > 0) ? max_useful : 1;
    if (num_splits < 1) num_splits = 1;

    const float logit_floor_offset =
        (min_p > 0.0f) ? (std::log(min_p) - 1e-3f) : -INFINITY;

    const dim3 grid(static_cast<unsigned int>(num_splits), static_cast<unsigned int>(B));
    if (MINP_ONEPASS && aligned_vec4 && min_p > 0.0f) {
        minp_onepass_vec4_kernel<<<grid, kThreads>>>(
            logits, probs, min_p, logit_floor_offset, V, num_splits);
        return;
    }
    minp_split_max_kernel<<<grid, kThreads>>>(logits, V, num_splits, aligned_vec4);
    minp_split_filter_scatter_kernel<<<grid, kThreads>>>(
        logits, probs, min_p, logit_floor_offset, V, num_splits, aligned_vec4);
    if (MINP_FUSE_SCATTER == 0) {
        minp_scatter_or_dense_kernel<<<grid, kThreads>>>(
            logits, probs, min_p, V, num_splits, aligned_vec4);
    }
}
