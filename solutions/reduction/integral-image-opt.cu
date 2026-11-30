#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace {

constexpr int kWarp = 32;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / kWarp;  // 8 warps per block
constexpr unsigned kFullMask = 0xffffffffu;
constexpr int kFastMaxDim = 8192;
constexpr int kTileH = 64;
constexpr int kTileW = 128;                     // 32 float4s per tile row
constexpr int kMaxNTY = kFastMaxDim / kTileH;   // 128 vertical tiles
constexpr int kMaxNTX = kFastMaxDim / kTileW;   // 64 horizontal tiles
constexpr int kWavefrontBlocks = 80;            // Exact 2 blocks/SM * 40 SMs (deadlock-free persistent grid)

// Compact 11.91 MiB static .bss (well under 16.00 MiB sandbox ceiling):
// - g_bottom[(128 - 1) * 8192] doubles = 7.9375 MiB (inclusive 2D sums at bottom row of tile (ty, tx))
// - g_right2d[(64 - 1) * 8192] doubles = 3.9375 MiB (inclusive 2D sums of strip [ty*64..r, 0..tx*128+127])
// - g_tile_flag[128 * 64] ints         = 32 KiB
__device__ double g_bottom[(kMaxNTY - 1) * kFastMaxDim];
__device__ double g_right2d[(kMaxNTX - 1) * kFastMaxDim];
__device__ int g_tile_flag[kMaxNTY * kMaxNTX];
__device__ unsigned int g_tile_ctr = 0u;
__device__ int g_call_epoch = 0;

__device__ __forceinline__ void store_streaming_float4(float4* addr, float4 v) {
#ifdef __CUDA_ARCH__
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(addr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
#else
    *addr = v;
#endif
}

__device__ __forceinline__ double load_global_cg_f64(const double* ptr) {
    double val;
#ifdef __CUDA_ARCH__
    asm volatile("ld.global.cg.f64 %0, [%1];" : "=d"(val) : "l"(ptr) : "memory");
#else
    val = *reinterpret_cast<const volatile double*>(ptr);
#endif
    return val;
}

__device__ __forceinline__ void store_global_cg_f64(double* ptr, double val) {
#ifdef __CUDA_ARCH__
    asm volatile("st.global.cg.f64 [%0], %1;" : : "l"(ptr), "d"(val) : "memory");
#else
    *reinterpret_cast<volatile double*>(ptr) = val;
#endif
}

__device__ __forceinline__ int load_acquire_flag(const int* ptr) {
    int flag;
#ifdef __CUDA_ARCH__
    asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(flag) : "l"(ptr) : "memory");
#else
    flag = *reinterpret_cast<const volatile int*>(ptr);
#endif
    __threadfence();
    return flag;
}

__device__ __forceinline__ void store_release_flag(int* ptr, int val) {
    __threadfence();
#ifdef __CUDA_ARCH__
    asm volatile("st.global.cg.s32 [%0], %1;" : : "l"(ptr), "r"(val) : "memory");
#else
    *reinterpret_cast<volatile int*>(ptr) = val;
#endif
}

__device__ __forceinline__ float warp_inclusive_scan_f32(float val, int lane) {
    #pragma unroll
    for (int offset = 1; offset < kWarp; offset <<= 1) {
        const float prev = __shfl_up_sync(kFullMask, val, offset);
        if (lane >= offset) {
            val += prev;
        }
    }
    return val;
}

__device__ __forceinline__ double warp_inclusive_scan_f64(double val, int lane) {
    #pragma unroll
    for (int offset = 1; offset < kWarp; offset <<= 1) {
#ifdef __CUDA_ARCH__
        const int hi = __shfl_up_sync(kFullMask, __double2hiint(val), offset);
        const int lo = __shfl_up_sync(kFullMask, __double2loint(val), offset);
        if (lane >= offset) {
            val += __hiloint2double(hi, lo);
        }
#else
        const double prev = __shfl_up_sync(kFullMask, val, offset);
        if (lane >= offset) {
            val += prev;
        }
#endif
    }
    return val;
}

__global__ __launch_bounds__(32) void init_wavefront_state_kernel() {
    if (threadIdx.x == 0) {
        g_tile_ctr = 0u;
        int e = g_call_epoch + 1;
        if (e > 1000000000) e = 1;
        g_call_epoch = e;
    }
}

// Map monotonic `seq` in [0, NTY * NTX) onto anti-diagonal `d = ty + tx`
// so every predecessor `(ty - 1, tx)` and `(ty, tx - 1)` has strictly smaller `seq`.
__device__ __forceinline__ void map_seq_antidiag(int seq, int NTY, int NTX, int& ty_out, int& tx_out) {
    const bool swapped = (NTY > NTX);
    const int R = swapped ? NTX : NTY;
    const int C = swapped ? NTY : NTX;
    const int total = R * C;
    const int T1 = (R * (R - 1)) >> 1;
    const int T2_end = total - T1;

    int r_idx, c_idx;
    if (seq < T1) {
        int d = static_cast<int>((sqrtf(static_cast<float>(8 * seq + 1)) - 1.0f) * 0.5f);
        while (((d + 1) * (d + 2)) >> 1 <= seq) ++d;
        while (((d * (d + 1)) >> 1) > seq) --d;
        const int off = seq - ((d * (d + 1)) >> 1);
        r_idx = off;
        c_idx = d - off;
    } else if (seq < T2_end) {
        const int rem = seq - T1;
        const int d = (R - 1) + rem / R;
        const int off = rem - (d - (R - 1)) * R;
        r_idx = off;
        c_idx = d - off;
    } else {
        const int rev = (total - 1) - seq;
        int d_rev = static_cast<int>((sqrtf(static_cast<float>(8 * rev + 1)) - 1.0f) * 0.5f);
        while (((d_rev + 1) * (d_rev + 2)) >> 1 <= rev) ++d_rev;
        while (((d_rev * (d_rev + 1)) >> 1) > rev) --d_rev;
        const int off = rev - ((d_rev * (d_rev + 1)) >> 1);
        r_idx = (R - 1) - off;
        c_idx = (C - 1) - (d_rev - off);
    }

    if (swapped) {
        ty_out = c_idx;
        tx_out = r_idx;
    } else {
        ty_out = r_idx;
        tx_out = c_idx;
    }
}

// ============================================================================
// Single-Pass `1R + 1W` Anti-Diagonal 2D Wavefront Integral Image Kernel
// - Reads `input` ONCE (`268.4 MB`) and streaming-stores `output` ONCE (`268.4 MB`)
//   = `536.9 MB` total DRAM IO (cutting global memory traffic in half vs 2-pass!).
// - Cancellation-safe warp row scan (`__shfl_up_sync(w_inc, 1)`, never `w_inc - p3`),
//   exact `double` cross-tile boundaries `Top[v]` & `Left2D[u]`, and compensated
//   `(hi, lo)` TwoSum synthesis in registers (`64` regs = 50% SM occupancy, 0 spills).
// ============================================================================
__global__ __launch_bounds__(kThreads) void integral_image_wavefront_1r1w_kernel(
    const float4* __restrict__ in4,
    float4* __restrict__ out4,
    int H,
    int W,
    int W4,
    int NTY,
    int NTX) {
    __shared__ float4 s_warp_hi4[kWarps][32];  // 4 KiB
    __shared__ float4 s_warp_lo4[kWarps][32];  // 4 KiB
    __shared__ float s_left_hi[kTileH];        // 256 B
    __shared__ float s_left_lo[kTileH];        // 256 B
    __shared__ float s_row_tot[kTileH];        // 256 B
    __shared__ double s_left63;
    __shared__ double s_w4_sum;
    __shared__ int s_ty;
    __shared__ int s_tx;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int epoch = g_call_epoch;
    const int total_tiles = NTY * NTX;

    while (true) {
        if (tid == 0) {
            const int seq = static_cast<int>(atomicAdd(&g_tile_ctr, 1u));
            if (seq < total_tiles) {
                int ty, tx;
                map_seq_antidiag(seq, NTY, NTX, ty, tx);
                s_ty = ty;
                s_tx = tx;
            } else {
                s_ty = -1;
            }
        }
        __syncthreads();

        const int ty = s_ty;
        if (ty < 0) {
            break;
        }
        const int tx = s_tx;
        const int r_base = ty * kTileH;
        const int c4 = tx * 32 + lane;
        const int col_scalar = tx * kTileW + tid;

        // 1. Coalesced 8-row `float4` load from `in4` (`1R`) + horizontal warp scan
        const int warp_r0 = r_base + warp * 8;
        float4 v[8];
        if (c4 < W4 && warp_r0 + 7 < H) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                v[k] = __ldg(&in4[static_cast<size_t>(warp_r0 + k) * W4 + c4]);
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int r = warp_r0 + k;
                v[k] = (r < H && c4 < W4)
                           ? __ldg(&in4[static_cast<size_t>(r) * W4 + c4])
                           : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float p0 = v[k].x;
            const float p1 = p0 + v[k].y;
            const float p2 = p1 + v[k].z;
            const float p3 = p2 + v[k].w;
            const float w_inc = warp_inclusive_scan_f32(p3, lane);
            const float w_prev = __shfl_up_sync(kFullMask, w_inc, 1);
            const float w_excl = (lane > 0) ? w_prev : 0.0f;
            v[k].x = w_excl + p0;
            v[k].y = w_excl + p1;
            v[k].z = w_excl + p2;
            v[k].w = w_excl + p3;
            if (lane == 31) {
                s_row_tot[warp * 8 + k] = w_inc;
            }
        }

        #pragma unroll
        for (int k = 1; k < 8; ++k) {
            v[k].x += v[k - 1].x;
            v[k].y += v[k - 1].y;
            v[k].z += v[k - 1].z;
            v[k].w += v[k - 1].w;
        }

        s_warp_hi4[warp][lane] = v[7];
        __syncthreads();

        float* s_hi_f = reinterpret_cast<float*>(&s_warp_hi4[0][0]);
        float* s_lo_f = reinterpret_cast<float*>(&s_warp_lo4[0][0]);

        // 2. Parallel warp scan of `s_row_tot[0..63]` on warps 4 & 5 + `local_col_2d` on warps 0..3
        double local_col_2d = 0.0;
        if (tid < 128) {
            #pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                local_col_2d += static_cast<double>(s_hi_f[w * 128 + tid]);
            }
        }

        double local_r2d = 0.0;
        if (warp == 4) {
            local_r2d = warp_inclusive_scan_f64(static_cast<double>(s_row_tot[lane]), lane);
            if (lane == 31) {
                s_w4_sum = local_r2d;
            }
        } else if (warp == 5) {
            local_r2d = warp_inclusive_scan_f64(static_cast<double>(s_row_tot[32 + lane]), lane);
        }

        // Spin-wait on predecessor tiles `(ty - 1, tx)` (warp 6) and `(ty, tx - 1)` (warp 7)
        if (tid == 192 && ty > 0) {
            const int* ptop = &g_tile_flag[(ty - 1) * NTX + tx];
            while (load_acquire_flag(ptop) != epoch) {
            }
        }
        if (tid == 224 && tx > 0) {
            const int* pleft = &g_tile_flag[ty * NTX + (tx - 1)];
            while (load_acquire_flag(pleft) != epoch) {
            }
        }
        __syncthreads();

        if (warp == 5) {
            local_r2d += s_w4_sum;
        }

        double top_v = 0.0;
        if (ty > 0 && tid < 128 && col_scalar < W) {
            top_v = load_global_cg_f64(&g_bottom[static_cast<size_t>(ty - 1) * W + col_scalar]);
        }

        if (tid >= 128 && tid < 192) {
            const int u = tid - 128;
            const int r = r_base + u;
            double left_u = 0.0;
            if (tx > 0 && r < H) {
                left_u = load_global_cg_f64(&g_right2d[static_cast<size_t>(tx - 1) * H + r]);
            }
            const float l_hi = static_cast<float>(left_u);
            const float l_lo = static_cast<float>(left_u - static_cast<double>(l_hi));
            s_left_hi[u] = l_hi;
            s_left_lo[u] = l_lo;
            if (u == 63) {
                s_left63 = left_u;
            }
            if (tx + 1 < NTX && r < H) {
                store_global_cg_f64(&g_right2d[static_cast<size_t>(tx) * H + r], left_u + local_r2d);
            }
        }
        __syncthreads();

        if (ty + 1 < NTY && tid < 128 && col_scalar < W) {
            store_global_cg_f64(&g_bottom[static_cast<size_t>(ty) * W + col_scalar],
                                top_v + s_left63 + local_col_2d);
        }

        if (tid < 128) {
            double run = top_v;
            #pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                const double wt = static_cast<double>(s_hi_f[w * 128 + tid]);
                const float hi = static_cast<float>(run);
                const float lo = static_cast<float>(run - static_cast<double>(hi));
                s_hi_f[w * 128 + tid] = hi;
                s_lo_f[w * 128 + tid] = lo;
                run += wt;
            }
        }
        __syncthreads();

        // Publish release flag immediately so `(ty + 1, tx)` and `(ty, tx + 1)` unblock
        if (tid == 0 && (ty + 1 < NTY || tx + 1 < NTX)) {
            store_release_flag(&g_tile_flag[ty * NTX + tx], epoch);
        }

        // 3. Compensated TwoSum synthesis of `Top_warp + Left2D + Local2D` + `1W` streaming store
        if (c4 < W4) {
            const float4 p_hi = s_warp_hi4[warp][lane];
            const float4 p_lo = s_warp_lo4[warp][lane];
            if (warp_r0 + 7 < H) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int u = warp * 8 + k;
                    const float l_hi = s_left_hi[u];
                    const float l_lo = s_left_lo[u];
                    float4 out_v;
                    {
                        const float s = p_hi.x + l_hi;
                        const float t = s - p_hi.x;
                        const float e = (l_hi - t) + (p_hi.x - (s - t));
                        out_v.x = s + (v[k].x + (p_lo.x + l_lo + e));
                    }
                    {
                        const float s = p_hi.y + l_hi;
                        const float t = s - p_hi.y;
                        const float e = (l_hi - t) + (p_hi.y - (s - t));
                        out_v.y = s + (v[k].y + (p_lo.y + l_lo + e));
                    }
                    {
                        const float s = p_hi.z + l_hi;
                        const float t = s - p_hi.z;
                        const float e = (l_hi - t) + (p_hi.z - (s - t));
                        out_v.z = s + (v[k].z + (p_lo.z + l_lo + e));
                    }
                    {
                        const float s = p_hi.w + l_hi;
                        const float t = s - p_hi.w;
                        const float e = (l_hi - t) + (p_hi.w - (s - t));
                        out_v.w = s + (v[k].w + (p_lo.w + l_lo + e));
                    }
                    store_streaming_float4(
                        &out4[static_cast<size_t>(warp_r0 + k) * W4 + c4], out_v);
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int r = warp_r0 + k;
                    if (r < H) {
                        const int u = warp * 8 + k;
                        const float l_hi = s_left_hi[u];
                        const float l_lo = s_left_lo[u];
                        float4 out_v;
                        {
                            const float s = p_hi.x + l_hi;
                            const float t = s - p_hi.x;
                            const float e = (l_hi - t) + (p_hi.x - (s - t));
                            out_v.x = s + (v[k].x + (p_lo.x + l_lo + e));
                        }
                        {
                            const float s = p_hi.y + l_hi;
                            const float t = s - p_hi.y;
                            const float e = (l_hi - t) + (p_hi.y - (s - t));
                            out_v.y = s + (v[k].y + (p_lo.y + l_lo + e));
                        }
                        {
                            const float s = p_hi.z + l_hi;
                            const float t = s - p_hi.z;
                            const float e = (l_hi - t) + (p_hi.z - (s - t));
                            out_v.z = s + (v[k].z + (p_lo.z + l_lo + e));
                        }
                        {
                            const float s = p_hi.w + l_hi;
                            const float t = s - p_hi.w;
                            const float e = (l_hi - t) + (p_hi.w - (s - t));
                            out_v.w = s + (v[k].w + (p_lo.w + l_lo + e));
                        }
                        store_streaming_float4(
                            &out4[static_cast<size_t>(r) * W4 + c4], out_v);
                    }
                }
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(kThreads) void single_row_scan_vec4_kernel(
    const float4* __restrict__ in4,
    float4* __restrict__ out4,
    int H,
    int W4) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_stride = static_cast<int>(gridDim.x) * kWarps;
    for (int r = static_cast<int>(blockIdx.x) * kWarps + warp; r < H; r += row_stride) {
        const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(W4);
        float carry_hi = 0.0f;
        float carry_err = 0.0f;
        for (int c4_base = 0; c4_base < W4; c4_base += 32) {
            const int c4 = c4_base + lane;
            const float4 v =
                (c4 < W4) ? __ldg(&in4[row_off + c4]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float p0 = v.x;
            const float p1 = p0 + v.y;
            const float p2 = p1 + v.z;
            const float p3 = p2 + v.w;
            const float w_inc = warp_inclusive_scan_f32(p3, lane);
            const float w_prev = __shfl_up_sync(kFullMask, w_inc, 1);
            const float w_excl = (lane > 0) ? w_prev : 0.0f;
            if (c4 < W4) {
                const float adj = w_excl + carry_err;
                float4 out_v;
                out_v.x = carry_hi + (adj + p0);
                out_v.y = carry_hi + (adj + p1);
                out_v.z = carry_hi + (adj + p2);
                out_v.w = carry_hi + (adj + p3);
                store_streaming_float4(&out4[row_off + c4], out_v);
            }
            const float step_sum = __shfl_sync(kFullMask, w_inc, 31);
            const float y = step_sum + carry_err;
            const float t = carry_hi + y;
            carry_err = y - (t - carry_hi);
            carry_hi = t;
        }
    }
}

__global__ __launch_bounds__(kThreads) void row_scan_warp_scalar_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int H,
    int W) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_stride = static_cast<int>(gridDim.x) * kWarps;

    for (int r = static_cast<int>(blockIdx.x) * kWarps + warp; r < H; r += row_stride) {
        const size_t row_base = static_cast<size_t>(r) * static_cast<size_t>(W);
        float carry_hi = 0.0f;
        float carry_err = 0.0f;

        for (int c_base = 0; c_base < W; c_base += kWarp) {
            const int c = c_base + lane;
            const float v = (c < W) ? __ldg(&input[row_base + c]) : 0.0f;
            const float w_inc = warp_inclusive_scan_f32(v, lane);
            if (c < W) {
                output[row_base + c] = carry_hi + (w_inc + carry_err);
            }
            const float step_sum = __shfl_sync(kFullMask, w_inc, 31);
            const float y = step_sum + carry_err;
            const float t = carry_hi + y;
            carry_err = y - (t - carry_hi);
            carry_hi = t;
        }
    }
}

__global__ __launch_bounds__(kThreads) void col_scan_tiled32_kernel(
    float* __restrict__ output,
    int H,
    int W) {
    __shared__ float s_tile[32][33];

    const int col_base = static_cast<int>(blockIdx.x) * 32;
    const int tx = static_cast<int>(threadIdx.x) & 31;
    const int ty = static_cast<int>(threadIdx.x) >> 5;
    const int col = col_base + tx;

    double col_carry = 0.0;

    for (int r_base = 0; r_base < H; r_base += 32) {
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int r = r_base + m * 8 + ty;
            s_tile[m * 8 + ty][tx] =
                (r < H && col < W) ? output[static_cast<size_t>(r) * W + col] : 0.0f;
        }
        __syncthreads();

        if (ty == 0 && col < W) {
            #pragma unroll
            for (int k = 0; k < 32; ++k) {
                if (r_base + k < H) {
                    col_carry += static_cast<double>(s_tile[k][tx]);
                    s_tile[k][tx] = static_cast<float>(col_carry);
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int r = r_base + m * 8 + ty;
            if (r < H && col < W) {
                output[static_cast<size_t>(r) * W + col] = s_tile[m * 8 + ty][tx];
            }
        }
        __syncthreads();
    }
}

inline bool is_aligned_16b(const void* p0, const void* p1) {
    return ((reinterpret_cast<uintptr_t>(p0) | reinterpret_cast<uintptr_t>(p1)) & 15u) == 0u;
}

}  // namespace

extern "C" void solve(const float* input, float* output, int H, int W) {
    if (H <= 0 || W <= 0) {
        return;
    }

    const bool vec4_ok = ((W & 3) == 0) && is_aligned_16b(input, output);

    if (vec4_ok && W >= 128 && H <= kFastMaxDim && W <= kFastMaxDim) {
        const int W4 = W >> 2;
        if (H == 1) {
            single_row_scan_vec4_kernel<<<1, kThreads>>>(
                reinterpret_cast<const float4*>(input),
                reinterpret_cast<float4*>(output),
                1,
                W4);
            return;
        }

        const int NTY = (H + kTileH - 1) / kTileH;
        const int NTX = (W + kTileW - 1) / kTileW;
        const int total_tiles = NTY * NTX;
        int blocks = kWavefrontBlocks;
        if (blocks > total_tiles) blocks = total_tiles;
        if (blocks < 1) blocks = 1;

        init_wavefront_state_kernel<<<1, 32>>>();
        integral_image_wavefront_1r1w_kernel<<<static_cast<unsigned>(blocks), kThreads>>>(
            reinterpret_cast<const float4*>(input),
            reinterpret_cast<float4*>(output),
            H,
            W,
            W4,
            NTY,
            NTX);
        return;
    }

    int row_blocks = (H + kWarps - 1) / kWarps;
    if (row_blocks < 1) row_blocks = 1;
    if (row_blocks > 1024) row_blocks = 1024;
    row_scan_warp_scalar_kernel<<<static_cast<unsigned>(row_blocks), kThreads>>>(
        input, output, H, W);

    if (H > 1) {
        const int col_blocks = (W + 31) / 32;
        col_scan_tiled32_kernel<<<static_cast<unsigned>(col_blocks), kThreads>>>(output, H, W);
    }
}
