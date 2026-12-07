#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#ifndef GATE_UP_FORCE_SIMT
#define GATE_UP_FORCE_SIMT 0
#endif

namespace {

__device__ __forceinline__ float silu_mul_val(float g, float u) {
#ifdef __CUDA_ARCH__
    return (g / (1.0f + __expf(-g))) * u;
#else
    return (g / (1.0f + expf(-g))) * u;
#endif
}

__device__ __forceinline__ void store_cs_v4(float4* ptr, float4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 500)
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
#else
    *ptr = v;
#endif
}

template <int kGroupM>
__device__ __forceinline__ void swizzle_tile_2d(int pid,
                                                int grid_m,
                                                int grid_i,
                                                int& tile_m,
                                                int& tile_i) {
    const int width = kGroupM * grid_i;
    const int group_id = pid / width;
    const int first_m = group_id * kGroupM;
    const int group_m = ((grid_m - first_m) < kGroupM) ? (grid_m - first_m) : kGroupM;
    const int in_group = pid - group_id * width;
    tile_m = first_m + (in_group % group_m);
    tile_i = in_group / group_m;
}

struct GateUpFp16Workspace {
    uint4* x_h8 = nullptr;   // [M, H/8]
    uint4* w_h8 = nullptr;   // [H, 2*I/8] paired layout!
    float* sx = nullptr;     // [M + 2] (0..M-1: row sx; M: sw_global; M+1: inv_sw_global)
    size_t cap_x = 0;
    size_t cap_w = 0;
    size_t cap_sx = 0;
};

inline void ensure_gate_up_fp16_ws(GateUpFp16Workspace& ws,
                                   size_t x_u4,
                                   size_t w_u4,
                                   size_t m_rows) {
    if (x_u4 > ws.cap_x) {
        if (ws.x_h8) cudaFree(ws.x_h8);
        cudaMalloc(&ws.x_h8, x_u4 * sizeof(uint4));
        ws.cap_x = x_u4;
    }
    if (w_u4 > ws.cap_w) {
        if (ws.w_h8) cudaFree(ws.w_h8);
        cudaMalloc(&ws.w_h8, w_u4 * sizeof(uint4));
        ws.cap_w = w_u4;
    }
    if (m_rows + 2 > ws.cap_sx) {
        if (ws.sx) cudaFree(ws.sx);
        cudaMalloc(&ws.sx, (m_rows + 2) * sizeof(float));
        ws.cap_sx = m_rows + 2;
    }
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)

__device__ __forceinline__ uint32_t pack_half2_u32(float a, float b) {
    const half2 h = __floats2half2_rn(a, b);
    uint32_t u = 0;
    memcpy(&u, &h, sizeof(uint32_t));
    return u;
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0,
                                            uint32_t& r1,
                                            uint32_t& r2,
                                            uint32_t& r3,
                                            const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_tr_x4(uint32_t& r0,
                                               uint32_t& r1,
                                               uint32_t& r2,
                                               uint32_t& r3,
                                               const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_acc(float (&d)[4],
                                                 uint32_t a0,
                                                 uint32_t a1,
                                                 uint32_t a2,
                                                 uint32_t a3,
                                                 uint32_t b0,
                                                 uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%7, %8}, {%9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(b0), "r"(a2), "r"(a3), "r"(b1));
}

#endif  // __CUDA_ARCH__ >= 750

// ============================================================================
// Step 1 (Fused X Per-Row Pre-Pack + Single-CTA Coprime Strided W Scale Sampling,
//         followed by Single-Pass Paired W Pre-Pack):
//   - Blocks `0..M-1` of `pack_x_rows_and_sample_w_scale_kernel` dynamically scale
//     each row of `x [M, H]` (`max |x| -> 16.0`) into `x_h8 [M, H/8]`, writing `sx[row]`.
//   - Block `M` samples strided `float4`s across `W_gate_up` (coprime stride `343`
//     hits every column while keeping `4,094x` headroom below FP16 max `65,504` and
//     `262,144x` above subnormal `6.1e-5`) to write `sw_global` and `inv_sw` into
//     `sx[M..M+1]`, eliminating the separate `352 MB` full-matrix column-amax pass!
//   - `pack_w_paired_global_scale_fp16x8_kernel` packs `W_gate_up [H, 2*I]` in a
//     single coalesced pass into paired `[64_Gate | 64_Up]` `uint4`s (`w_h8 [H, 2*I/8]`).
// ============================================================================
__global__ __launch_bounds__(256) void pack_x_rows_and_sample_w_scale_kernel(
    const float* __restrict__ x,
    const float* __restrict__ W_gate_up,
    uint4* __restrict__ x_h8,
    float* __restrict__ sx,
    int M,
    int H,
    size_t w_f4_total) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    __shared__ float s_wmax[8];
    __shared__ int s_exp;

    const int bidx = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    if (bidx == M) {
        const float4* w4 = reinterpret_cast<const float4*>(W_gate_up);
        float amax = 0.0f;
        const size_t step = (w_f4_total > 1048576u) ? 343u : 1u;
        for (size_t i = static_cast<size_t>(tid) * step; i < w_f4_total; i += 256u * step) {
            const float4 v = __ldg(&w4[i]);
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        if ((tid & 31) == 0) s_wmax[tid >> 5] = amax;
        __syncthreads();
        if (tid == 0) {
            float m = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) m = fmaxf(m, s_wmax[w]);
            int e = 0;
            if (m > 0.0f && isfinite(m)) {
                frexpf(m, &e);
                e -= 4;  // target max ~ 16.0 (`4096x` FP16 overflow headroom even for sampled W!)
            }
            // Store exponent `e` (unclamped!) in `sx[M + 1]`, and non-zero flag in `sx[M]`!
            sx[M]     = (m > 0.0f) ? 1.0f : 0.0f;
            sx[M + 1] = (m > 0.0f) ? static_cast<float>(e) : 0.0f;
        }
        return;
    }

    if (bidx > M) return;
    const float* row_ptr = x + static_cast<size_t>(bidx) * static_cast<size_t>(H);

    float amax = 0.0f;
    const int h4 = H >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row_ptr);
    for (int i = tid; i < h4; i += 256) {
        const float4 v = __ldg(&row4[i]);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    if ((tid & 31) == 0) s_wmax[tid >> 5] = amax;
    __syncthreads();
    if (tid == 0) {
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, s_wmax[w]);
        int e = 0;
        if (m > 0.0f && isfinite(m)) {
            frexpf(m, &e);
            e -= 5;  // exact row max in [16.0, 32.0), zero mantissa rounding!
        }
        // Encode zero row via sentinel exponent `-16384`; otherwise store exact integer `e`!
        sx[bidx] = (m > 0.0f) ? static_cast<float>(e) : -16384.0f;
        s_exp    = (m > 0.0f) ? -e : 0;
    }
    __syncthreads();

    const int neg_e = s_exp;
    const int h8 = H >> 3;
    uint4* dst = x_h8 + static_cast<size_t>(bidx) * static_cast<size_t>(h8);
    if (neg_e >= -126 && neg_e <= 127) {
        const float inv = ldexpf(1.0f, neg_e);
        for (int c8 = tid; c8 < h8; c8 += 256) {
            const float4 v0 = __ldg(&row4[c8 * 2 + 0]);
            const float4 v1 = __ldg(&row4[c8 * 2 + 1]);
            dst[c8] = make_uint4(
                pack_half2_u32(v0.x * inv, v0.y * inv),
                pack_half2_u32(v0.z * inv, v0.w * inv),
                pack_half2_u32(v1.x * inv, v1.y * inv),
                pack_half2_u32(v1.z * inv, v1.w * inv));
        }
    } else {
        for (int c8 = tid; c8 < h8; c8 += 256) {
            const float4 v0 = __ldg(&row4[c8 * 2 + 0]);
            const float4 v1 = __ldg(&row4[c8 * 2 + 1]);
            dst[c8] = make_uint4(
                pack_half2_u32(ldexpf(v0.x, neg_e), ldexpf(v0.y, neg_e)),
                pack_half2_u32(ldexpf(v0.z, neg_e), ldexpf(v0.w, neg_e)),
                pack_half2_u32(ldexpf(v1.x, neg_e), ldexpf(v1.y, neg_e)),
                pack_half2_u32(ldexpf(v1.z, neg_e), ldexpf(v1.w, neg_e)));
        }
    }
#else
    (void)x; (void)W_gate_up; (void)x_h8; (void)sx; (void)M; (void)H; (void)w_f4_total;
#endif
}

__global__ __launch_bounds__(256) void pack_w_paired_global_scale_fp16x8_kernel(
    const float* __restrict__ W_gate_up,
    const float* __restrict__ sx,
    uint4* __restrict__ w_h8,
    size_t w_u4_total,
    int M,
    int I_u4) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    const bool w_nonzero = (__ldg(&sx[M]) > 0.0f);
    const int neg_ew = -static_cast<int>(__ldg(&sx[M + 1]));
    const int n2_u4 = I_u4 * 2;
    if (w_nonzero && neg_ew >= -126 && neg_ew <= 127) {
        const float inv_w = ldexpf(1.0f, neg_ew);
        for (size_t w_idx = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
             w_idx < w_u4_total;
             w_idx += static_cast<size_t>(gridDim.x) * 256u) {
            const int kr = static_cast<int>(w_idx / static_cast<size_t>(n2_u4));
            const int c_u4 = static_cast<int>(w_idx - static_cast<size_t>(kr) * static_cast<size_t>(n2_u4));
            const float* src = W_gate_up + w_idx * 8u;
            const float4 v0 = __ldg(reinterpret_cast<const float4*>(src));
            const float4 v1 = __ldg(reinterpret_cast<const float4*>(src + 4));

            const int is_up = (c_u4 >= I_u4) ? 1 : 0;
            const int u = is_up ? (c_u4 - I_u4) : c_u4;
            const int p_u4 = ((u >> 3) * 16) + (is_up * 8) + (u & 7);

            const size_t dst_idx = static_cast<size_t>(kr) * static_cast<size_t>(n2_u4) + static_cast<size_t>(p_u4);
            w_h8[dst_idx] = make_uint4(
                pack_half2_u32(v0.x * inv_w, v0.y * inv_w),
                pack_half2_u32(v0.z * inv_w, v0.w * inv_w),
                pack_half2_u32(v1.x * inv_w, v1.y * inv_w),
                pack_half2_u32(v1.z * inv_w, v1.w * inv_w));
        }
    } else {
        for (size_t w_idx = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
             w_idx < w_u4_total;
             w_idx += static_cast<size_t>(gridDim.x) * 256u) {
            const int kr = static_cast<int>(w_idx / static_cast<size_t>(n2_u4));
            const int c_u4 = static_cast<int>(w_idx - static_cast<size_t>(kr) * static_cast<size_t>(n2_u4));
            const float* src = W_gate_up + w_idx * 8u;
            const float4 v0 = w_nonzero ? __ldg(reinterpret_cast<const float4*>(src)) : make_float4(0, 0, 0, 0);
            const float4 v1 = w_nonzero ? __ldg(reinterpret_cast<const float4*>(src + 4)) : make_float4(0, 0, 0, 0);

            const int is_up = (c_u4 >= I_u4) ? 1 : 0;
            const int u = is_up ? (c_u4 - I_u4) : c_u4;
            const int p_u4 = ((u >> 3) * 16) + (is_up * 8) + (u & 7);

            const size_t dst_idx = static_cast<size_t>(kr) * static_cast<size_t>(n2_u4) + static_cast<size_t>(p_u4);
            w_h8[dst_idx] = make_uint4(
                pack_half2_u32(ldexpf(v0.x, neg_ew), ldexpf(v0.y, neg_ew)),
                pack_half2_u32(ldexpf(v0.z, neg_ew), ldexpf(v0.w, neg_ew)),
                pack_half2_u32(ldexpf(v1.x, neg_ew), ldexpf(v1.y, neg_ew)),
                pack_half2_u32(ldexpf(v1.z, neg_ew), ldexpf(v1.w, neg_ew)));
        }
    }
#else
    (void)W_gate_up; (void)sx; (void)w_h8; (void)w_u4_total; (void)M; (void)I_u4;
#endif
}

// ============================================================================
// Step 2 (SM 7.5+ Double-Buffered XOR-Swizzled 1-MMA FP16 Tensor Core Paired Gate+Up):
//   - Tile: `BM = 128, BI = 64 [BN_total = 128: 64 Gate + 64 Up], BK = 32`!
//   - `swizzle_tile_2d<3>` pins `3` M-tiles (`3 * 128 * 4096 * 2B = 3.00 MiB`) of `x_h8`
//     inside Tesla T4's `4.00 MiB` L2 cache across all `172` I-tiles!
//   - `256` threads = `8` warps in `4_M x 2_I` layout: EACH warp computes BOTH `32_M x 32_Gate`
//     AND `32_M x 32_Up` in its OWN registers (`acc_g[2][4][4]` + `acc_u[2][4][4]` = 64 regs ->
//     ZERO cross-warp shared-memory epilogue shuffle and ZERO extra epilogue barriers!!)!
//   - Shared memory: `sA[2][128][4]` (`16 KiB`) + `sB[2][32][16]` (`16 KiB`) = **`32.0 KiB`**,
//     `<= 128` registers/thread -> **2 blocks / 512 threads = 16 warps per SM**, 0 spills!
// ============================================================================
constexpr int kTcBM = 128;
constexpr int kTcBI = 64;

__global__ __launch_bounds__(256, 2) void gate_up_fp16_1mma_db_paired_kernel(
    const uint4* __restrict__ x_h8,
    const uint4* __restrict__ w_h8,
    const float* __restrict__ sx,
    float* __restrict__ output,
    int M,
    int H_u4,
    int I,
    int grid_m,
    int grid_i) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    __shared__ __align__(16) uint4 sA[2][kTcBM][4];   // [2][128][32 half] = 16 KiB
    __shared__ __align__(16) uint4 sB[2][32][16];     // [2][32][128 half] = 16 KiB

    int tile_m = 0, tile_i = 0;
    swizzle_tile_2d<4>(static_cast<int>(blockIdx.x), grid_m, grid_i, tile_m, tile_i);
    const int block_m = tile_m * kTcBM;
    const int block_i = tile_i * kTcBI;
    const int block_p_u4 = tile_i * 16;  // 0..7 Gate, 8..15 Up!
    const int n2_u4 = (I >> 3) * 2;

    const int tid = static_cast<int>(threadIdx.x);    // 0..255
    const int warp_id = tid >> 5;                     // 0..7
    const int lane = tid & 31;

    // A [128][4] = 512 uint4s -> 2 uint4s per thread!
    const int a_r0 = tid >> 2;                        // 0..63
    const int a_c  = tid & 3;                         // 0..3
    const int a_swz0 = a_c ^ ((a_r0 >> 1) & 3);
    const uint4* __restrict__ xa_base =
        x_h8 + static_cast<size_t>(block_m) * static_cast<size_t>(H_u4);

    // B [32][16] = 512 uint4s -> 2 uint4s per thread!
    const int b_r0 = tid >> 4;                        // 0..15
    const int b_c  = tid & 15;                        // 0..15
    const int b_swz0 = b_c ^ (b_r0 & 7);
    const uint4* __restrict__ wb_base = w_h8 + block_p_u4 + b_c;

    float acc_g[2][4][4] = {};
    float acc_u[2][4][4] = {};
    const int num_k_tiles = H_u4 >> 2;                // BK = 32 = 4 uint4s

    // Prologue load stage 0
    sA[0][a_r0][a_swz0] = (block_m + a_r0 < M)
        ? __ldg(&xa_base[a_r0 * H_u4 + a_c])
        : make_uint4(0u, 0u, 0u, 0u);
    sA[0][a_r0 + 64][a_swz0] = (block_m + a_r0 + 64 < M)
        ? __ldg(&xa_base[(a_r0 + 64) * H_u4 + a_c])
        : make_uint4(0u, 0u, 0u, 0u);
    sB[0][b_r0][b_swz0] = __ldg(&wb_base[static_cast<size_t>(b_r0) * n2_u4]);
    sB[0][b_r0 + 16][b_swz0] = __ldg(&wb_base[static_cast<size_t>(b_r0 + 16) * n2_u4]);
    __syncthreads();

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (kt + 1 < num_k_tiles);

        uint4 preA0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 preA1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 preB0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 preB1 = make_uint4(0u, 0u, 0u, 0u);
        if (has_next) {
            const int next_ku4 = (kt + 1) * 4;
            const int next_kr0 = (kt + 1) * 32 + b_r0;
            if (block_m + a_r0 < M) {
                preA0 = __ldg(&xa_base[a_r0 * H_u4 + next_ku4 + a_c]);
            }
            if (block_m + a_r0 + 64 < M) {
                preA1 = __ldg(&xa_base[(a_r0 + 64) * H_u4 + next_ku4 + a_c]);
            }
            preB0 = __ldg(&wb_base[static_cast<size_t>(next_kr0) * n2_u4]);
            preB1 = __ldg(&wb_base[static_cast<size_t>(next_kr0 + 16) * n2_u4]);
        }

        const int a_row0 = ((warp_id >> 1) * 32) + (lane & 15);
        const int warp_n_u4 = (warp_id & 1) * 4;  // 0 or 4 (Gate: 0..3 or 4..7; Up: +8 -> 8..11 or 12..15!)
        #pragma unroll 1
        for (int kh = 0; kh < 2; ++kh) {
            uint32_t fa0[4], fa1[4];
            const int ac = kh * 2 + (lane >> 4);
            const int a_swz = ac ^ ((a_row0 >> 1) & 3);
            ldmatrix_x4(fa0[0], fa0[1], fa0[2], fa0[3], &sA[cur][a_row0][a_swz]);
            ldmatrix_x4(fa1[0], fa1[1], fa1[2], fa1[3], &sA[cur][a_row0 + 16][a_swz]);

            const int br = kh * 16 + (lane & 15);
            #pragma unroll
            for (int np = 0; np < 2; ++np) {
                const int bc_g = (warp_n_u4 + np * 2 + (lane >> 4)) ^ (br & 7);
                uint32_t fg[4];
                ldmatrix_tr_x4(fg[0], fg[1], fg[2], fg[3], &sB[cur][br][bc_g]);
                mma_m16n8k16_acc(acc_g[0][np * 2 + 0], fa0[0], fa0[1], fa0[2], fa0[3], fg[0], fg[1]);
                mma_m16n8k16_acc(acc_g[0][np * 2 + 1], fa0[0], fa0[1], fa0[2], fa0[3], fg[2], fg[3]);
                mma_m16n8k16_acc(acc_g[1][np * 2 + 0], fa1[0], fa1[1], fa1[2], fa1[3], fg[0], fg[1]);
                mma_m16n8k16_acc(acc_g[1][np * 2 + 1], fa1[0], fa1[1], fa1[2], fa1[3], fg[2], fg[3]);

                const int bc_u = (8 + warp_n_u4 + np * 2 + (lane >> 4)) ^ (br & 7);
                uint32_t fu[4];
                ldmatrix_tr_x4(fu[0], fu[1], fu[2], fu[3], &sB[cur][br][bc_u]);
                mma_m16n8k16_acc(acc_u[0][np * 2 + 0], fa0[0], fa0[1], fa0[2], fa0[3], fu[0], fu[1]);
                mma_m16n8k16_acc(acc_u[0][np * 2 + 1], fa0[0], fa0[1], fa0[2], fa0[3], fu[2], fu[3]);
                mma_m16n8k16_acc(acc_u[1][np * 2 + 0], fa1[0], fa1[1], fa1[2], fa1[3], fu[0], fu[1]);
                mma_m16n8k16_acc(acc_u[1][np * 2 + 1], fa1[0], fa1[1], fa1[2], fa1[3], fu[2], fu[3]);
            }
        }

        if (has_next) {
            sA[nxt][a_r0][a_swz0] = preA0;
            sA[nxt][a_r0 + 64][a_swz0] = preA1;
            sB[nxt][b_r0][b_swz0] = preB0;
            sB[nxt][b_r0 + 16][b_swz0] = preB1;
            __syncthreads();
        }
    }

    // Direct register epilogue: each thread already holds BOTH Gate and Up for its output pairs!
    // Combine `2^{e_x + e_w}` directly via `ldexpf(1.0f, e_x + e_w)` so reciprocal extreme scales
    // (e.g. `x ~ 1e-14, W ~ 2e12` or `x ~ 1e35, W ~ 1e-35`) cancel exponents cleanly with zero under/overflow!
    const int warp_m = (warp_id >> 1) * 32;
    const int warp_n = (warp_id & 1) * 32;
    const int gid = lane >> 2;
    const int tid_g = lane & 3;
    const bool w_nonzero = (__ldg(&sx[M]) > 0.0f);
    const int e_w = static_cast<int>(__ldg(&sx[M + 1]));

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = block_m + warp_m + mi * 16 + gid;
        const int r1 = r0 + 8;
        const int ex0 = (r0 < M) ? static_cast<int>(__ldg(&sx[r0])) : -16384;
        const int ex1 = (r1 < M) ? static_cast<int>(__ldg(&sx[r1])) : -16384;
        const float s0 = (w_nonzero && ex0 > -8192) ? ldexpf(1.0f, ex0 + e_w) : 0.0f;
        const float s1 = (w_nonzero && ex1 > -8192) ? ldexpf(1.0f, ex1 + e_w) : 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = block_i + warp_n + j * 8 + tid_g * 2;
            if (r0 < M) {
                const float g0 = acc_g[mi][j][0] * s0;
                const float g1 = acc_g[mi][j][1] * s0;
                const float u0 = acc_u[mi][j][0] * s0;
                const float u1 = acc_u[mi][j][1] * s0;
                *reinterpret_cast<float2*>(output + static_cast<size_t>(r0) * I + col) =
                    make_float2(silu_mul_val(g0, u0), silu_mul_val(g1, u1));
            }
            if (r1 < M) {
                const float g0 = acc_g[mi][j][2] * s1;
                const float g1 = acc_g[mi][j][3] * s1;
                const float u0 = acc_u[mi][j][2] * s1;
                const float u1 = acc_u[mi][j][3] * s1;
                *reinterpret_cast<float2*>(output + static_cast<size_t>(r1) * I + col) =
                    make_float2(silu_mul_val(g0, u0), silu_mul_val(g1, u1));
            }
        }
    }
#else
    (void)x_h8; (void)w_h8; (void)sx;
    (void)output; (void)M; (void)H_u4; (void)I; (void)grid_m; (void)grid_i;
#endif
}

// ============================================================================
// Engine 2 (Default `compute_52` PTX & Small/Medium Shape Exact FP32 SIMT):
// ============================================================================
constexpr int kSimtBM = 128;
constexpr int kSimtBI = 64;
constexpr int kSimtBK = 8;
constexpr int kSimtStride = 132;

__global__ __launch_bounds__(256) void gate_up_simt_8x8_paired_kernel(
    const float* __restrict__ x,
    const float* __restrict__ W_gate_up,
    float* __restrict__ output,
    int M,
    int H,
    int I,
    int grid_m,
    int grid_i) {
    alignas(16) __shared__ float sA[2][kSimtBK][kSimtStride];
    alignas(16) __shared__ float sB[2][kSimtBK][kSimtStride];

    int tile_m = 0, tile_i = 0;
    swizzle_tile_2d<8>(static_cast<int>(blockIdx.x), grid_m, grid_i, tile_m, tile_i);
    const int block_m = tile_m * kSimtBM;
    const int block_i = tile_i * kSimtBI;
    const int N2 = 2 * I;

    const int tid = threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;

    const int a_r = tid >> 1;
    const int a_col4 = (tid & 1) * 4;
    const bool valid_a = (block_m + a_r < M);
    const float* x_row_ptr = x + static_cast<size_t>(block_m + a_r) * H + a_col4;

    const int b_k = tid >> 5;
    const int b_sub = tid & 31;
    const size_t w_col_off = (b_sub < 16)
        ? static_cast<size_t>(block_i + b_sub * 4)
        : static_cast<size_t>(I + block_i + (b_sub - 16) * 4);
    const int b_smem_col = (b_sub < 16) ? (b_sub * 8) : ((b_sub - 16) * 8 + 4);

    float acc[8][8] = {};

    const int num_k_tiles = H / kSimtBK;
    {
        const float4 xa = valid_a
            ? __ldg(reinterpret_cast<const float4*>(x_row_ptr))
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        sA[0][a_col4 + 0][a_r] = xa.x;
        sA[0][a_col4 + 1][a_r] = xa.y;
        sA[0][a_col4 + 2][a_r] = xa.z;
        sA[0][a_col4 + 3][a_r] = xa.w;

        *reinterpret_cast<float4*>(&sB[0][b_k][b_smem_col]) =
            __ldg(reinterpret_cast<const float4*>(W_gate_up + static_cast<size_t>(b_k) * N2 + w_col_off));
    }
    __syncthreads();

    for (int tile_idx = 0; tile_idx < num_k_tiles; ++tile_idx) {
        const int cur = tile_idx & 1;
        const int nxt = cur ^ 1;

        float4 pre_a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 pre_b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (tile_idx + 1 < num_k_tiles) {
            const int k_next = (tile_idx + 1) * kSimtBK;
            if (valid_a) {
                pre_a = __ldg(reinterpret_cast<const float4*>(x_row_ptr + k_next));
            }
            pre_b = __ldg(reinterpret_cast<const float4*>(
                W_gate_up + static_cast<size_t>(k_next + b_k) * N2 + w_col_off));
        }

        float ar[2][8];
        float br[2][8];
        {
            const float4 a_lo = *reinterpret_cast<const float4*>(&sA[cur][0][ty * 8]);
            const float4 a_hi = *reinterpret_cast<const float4*>(&sA[cur][0][ty * 8 + 4]);
            const float4 b_g = *reinterpret_cast<const float4*>(&sB[cur][0][tx * 8]);
            const float4 b_u = *reinterpret_cast<const float4*>(&sB[cur][0][tx * 8 + 4]);
            ar[0][0] = a_lo.x; ar[0][1] = a_lo.y; ar[0][2] = a_lo.z; ar[0][3] = a_lo.w;
            ar[0][4] = a_hi.x; ar[0][5] = a_hi.y; ar[0][6] = a_hi.z; ar[0][7] = a_hi.w;
            br[0][0] = b_g.x;  br[0][1] = b_g.y;  br[0][2] = b_g.z;  br[0][3] = b_g.w;
            br[0][4] = b_u.x;  br[0][5] = b_u.y;  br[0][6] = b_u.z;  br[0][7] = b_u.w;
        }

        #pragma unroll
        for (int ks = 0; ks < kSimtBK; ++ks) {
            if (ks + 1 < kSimtBK) {
                const int nf = (ks + 1) & 1;
                const float4 a_lo = *reinterpret_cast<const float4*>(&sA[cur][ks + 1][ty * 8]);
                const float4 a_hi = *reinterpret_cast<const float4*>(&sA[cur][ks + 1][ty * 8 + 4]);
                const float4 b_g = *reinterpret_cast<const float4*>(&sB[cur][ks + 1][tx * 8]);
                const float4 b_u = *reinterpret_cast<const float4*>(&sB[cur][ks + 1][tx * 8 + 4]);
                ar[nf][0] = a_lo.x; ar[nf][1] = a_lo.y; ar[nf][2] = a_lo.z; ar[nf][3] = a_lo.w;
                ar[nf][4] = a_hi.x; ar[nf][5] = a_hi.y; ar[nf][6] = a_hi.z; ar[nf][7] = a_hi.w;
                br[nf][0] = b_g.x;  br[nf][1] = b_g.y;  br[nf][2] = b_g.z;  br[nf][3] = b_g.w;
                br[nf][4] = b_u.x;  br[nf][5] = b_u.y;  br[nf][6] = b_u.z;  br[nf][7] = b_u.w;
            }
            const int cf = ks & 1;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[i][j] = fmaf(ar[cf][i], br[cf][j], acc[i][j]);
                }
            }
        }

        if (tile_idx + 1 < num_k_tiles) {
            sA[nxt][a_col4 + 0][a_r] = pre_a.x;
            sA[nxt][a_col4 + 1][a_r] = pre_a.y;
            sA[nxt][a_col4 + 2][a_r] = pre_a.z;
            sA[nxt][a_col4 + 3][a_r] = pre_a.w;
            *reinterpret_cast<float4*>(&sB[nxt][b_k][b_smem_col]) = pre_b;
            __syncthreads();
        }
    }

    const int i_col = block_i + tx * 4;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m_row = block_m + ty * 8 + i;
        if (m_row < M) {
            const float4 out_v = make_float4(
                silu_mul_val(acc[i][0], acc[i][4]),
                silu_mul_val(acc[i][1], acc[i][5]),
                silu_mul_val(acc[i][2], acc[i][6]),
                silu_mul_val(acc[i][3], acc[i][7]));
            store_cs_v4(reinterpret_cast<float4*>(output + static_cast<size_t>(m_row) * I + i_col), out_v);
        }
    }
}

__global__ __launch_bounds__(256) void gate_up_general_tiled_kernel(
    const float* __restrict__ x,
    const float* __restrict__ W_gate_up,
    float* __restrict__ output,
    int M,
    int H,
    int I) {
    constexpr int kTile = 16;
    __shared__ float sX[kTile][kTile];
    __shared__ float sWg[kTile][kTile + 1];
    __shared__ float sWu[kTile][kTile + 1];

    const int tx = threadIdx.x & 15;
    const int ty = threadIdx.x >> 4;
    const int m = static_cast<int>(blockIdx.y) * kTile + ty;
    const int i = static_cast<int>(blockIdx.x) * kTile + tx;
    const int N2 = 2 * I;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int k0 = 0; k0 < H; k0 += kTile) {
        sX[ty][tx] = (m < M && (k0 + tx) < H)
            ? __ldg(&x[static_cast<size_t>(m) * H + (k0 + tx)])
            : 0.0f;
        const bool valid_w = ((k0 + ty) < H && i < I);
        const size_t w_base = static_cast<size_t>(k0 + ty) * N2;
        sWg[ty][tx] = valid_w ? __ldg(&W_gate_up[w_base + i]) : 0.0f;
        sWu[ty][tx] = valid_w ? __ldg(&W_gate_up[w_base + I + i]) : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < kTile; ++k) {
            const float xv = sX[ty][k];
            g_acc = fmaf(xv, sWg[k][tx], g_acc);
            u_acc = fmaf(xv, sWu[k][tx], u_acc);
        }
        __syncthreads();
    }

    if (m < M && i < I) {
        output[static_cast<size_t>(m) * I + i] = silu_mul_val(g_acc, u_acc);
    }
}

inline bool is_aligned_16b_3(const void* p0, const void* p1, const void* p2) {
    const uintptr_t mask = reinterpret_cast<uintptr_t>(p0) |
                           reinterpret_cast<uintptr_t>(p1) |
                           reinterpret_cast<uintptr_t>(p2);
    return (mask & 15u) == 0u;
}

inline bool tc_gate_up_compiled_in() {
#if GATE_UP_FORCE_SIMT
    return false;
#else
    static int mode = -1;
    if (mode < 0) {
        cudaFuncAttributes attr{};
        const cudaError_t err = cudaFuncGetAttributes(&attr, gate_up_fp16_1mma_db_paired_kernel);
        if (err == cudaSuccess && attr.ptxVersion >= 75 && attr.binaryVersion >= 75 &&
            attr.sharedSizeBytes >= 16384) {
            mode = 1;
        } else {
            if (err != cudaSuccess) {
                cudaGetLastError();
            }
            mode = 0;
        }
    }
    return mode == 1;
#endif
}

}  // namespace

extern "C" void solve(const float* x, const float* W_gate_up, float* output, int M, int H, int I) {
    if (M <= 0 || H <= 0 || I <= 0) {
        return;
    }

    const bool aligned = is_aligned_16b_3(x, W_gate_up, output);
    if (aligned && ((I & 63) == 0) && ((H & 31) == 0) &&
        (static_cast<size_t>(M) * H * I >= (1u << 22)) && tc_gate_up_compiled_in()) {
        static GateUpFp16Workspace s_ws;
        const int H_u4 = H >> 3;
        const int I_u4 = I >> 3;
        const size_t x_u4 = static_cast<size_t>(M) * static_cast<size_t>(H_u4);
        const size_t w_u4 = static_cast<size_t>(H) * static_cast<size_t>(2 * I_u4);
        ensure_gate_up_fp16_ws(s_ws, x_u4, w_u4, static_cast<size_t>(M));

        pack_x_rows_and_sample_w_scale_kernel<<<static_cast<unsigned int>(M + 1), 256>>>(
            x, W_gate_up, s_ws.x_h8, s_ws.sx, M, H, w_u4 * 2u);

        unsigned int w_blocks = static_cast<unsigned int>((w_u4 + 255u) / 256u);
        if (w_blocks > 2560u) w_blocks = 2560u;
        pack_w_paired_global_scale_fp16x8_kernel<<<w_blocks, 256>>>(
            W_gate_up, s_ws.sx, s_ws.w_h8, w_u4, M, I_u4);

        const int grid_m = (M + kTcBM - 1) / kTcBM;
        const int grid_i = I / kTcBI;
        gate_up_fp16_1mma_db_paired_kernel<<<static_cast<unsigned int>(grid_m * grid_i), 256>>>(
            s_ws.x_h8, s_ws.w_h8, s_ws.sx, output, M, H_u4, I, grid_m, grid_i);
        return;
    }

    if (aligned && ((I & 63) == 0) && ((H & 7) == 0)) {
        const int grid_m = (M + kSimtBM - 1) / kSimtBM;
        const int grid_i = I / kSimtBI;
        const unsigned int total_blocks = static_cast<unsigned int>(grid_m * grid_i);
        gate_up_simt_8x8_paired_kernel<<<total_blocks, 256>>>(
            x, W_gate_up, output, M, H, I, grid_m, grid_i);
        return;
    }

    const dim3 grid_gen(static_cast<unsigned int>((I + 15) / 16),
                        static_cast<unsigned int>((M + 15) / 16));
    gate_up_general_tiled_kernel<<<grid_gen, 256>>>(x, W_gate_up, output, M, H, I);
}
