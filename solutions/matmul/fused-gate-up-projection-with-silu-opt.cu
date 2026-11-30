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
    return (g / (1.0f + expf(-g))) * u;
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

__device__ __forceinline__ void swizzle_tile_2d(int pid,
                                                int grid_m,
                                                int grid_i,
                                                int& tile_m,
                                                int& tile_i) {
    constexpr int kGroupM = 8;
    const int width = kGroupM * grid_i;
    const int group_id = pid / width;
    const int first_m = group_id * kGroupM;
    const int group_m = ((grid_m - first_m) < kGroupM) ? (grid_m - first_m) : kGroupM;
    const int in_group = pid - group_id * width;
    tile_m = first_m + (in_group % group_m);
    tile_i = in_group / group_m;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)

struct HalfSplit2 {
    uint32_t hi_u32;
    uint32_t lo_u32;
};

__device__ __forceinline__ uint32_t pack_half2_u32(half2 h) {
    uint32_t u = 0;
    memcpy(&u, &h, sizeof(uint32_t));
    return u;
}

__device__ __forceinline__ HalfSplit2 split_f32x2_to_f16_pair(float x0, float x1) {
    HalfSplit2 out;
    const half2 hi = __floats2half2_rn(x0, x1);
    const float2 hi_f = __half22float2(hi);
    const half2 lo = __floats2half2_rn(x0 - hi_f.x, x1 - hi_f.y);
    out.hi_u32 = pack_half2_u32(hi);
    out.lo_u32 = pack_half2_u32(lo);
    return out;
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

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0,
                                                  uint32_t& r1,
                                                  uint32_t& r2,
                                                  uint32_t& r3,
                                                  const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k8_f16(float& d0,
                                                float& d1,
                                                float& d2,
                                                float& d3,
                                                uint32_t a0,
                                                uint32_t a1,
                                                uint32_t b0,
                                                float c0,
                                                float c1,
                                                float c2,
                                                float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(b0), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

#endif  // __CUDA_ARCH__ >= 750

// ============================================================================
// Engine 1 (SM 7.5+ Tensor Core): Software-Pipelined 2D L2-Swizzled Paired
// Gate+Up 3-MMA Kernel (`BM = 128, BI = 64 [BN_total = 128: 64 Gate + 64 Up], BK = 32`)!
//   - 256 threads (8 warps in 4x2 layout), 1-arg `__launch_bounds__(256)`.
//   - Prefetches the next K-tile's `4` `float4`s of `x` and `4` `float4`s of
//     `W_gate_up` into registers BEFORE issuing the `192` Tensor Core MMAs per warp,
//     hiding global/L2 memory latency behind Tensor Core math!
//   - Every lane holds BOTH `gate` and `up` in registers at epilogue -> zero
//     shared-memory staging, direct coalesced `float2` fused `silu(gate) * up` writes!
// ============================================================================
constexpr int kTcBM = 128;
constexpr int kTcBI = 64;

__global__ __launch_bounds__(256) void gate_up_tc_3mma_paired_kernel(
    const float* __restrict__ x,
    const float* __restrict__ W_gate_up,
    float* __restrict__ output,
    int M,
    int H,
    int I,
    int grid_m,
    int grid_i) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int kTcBK = 32;
    constexpr int kAStride = kTcBK + 8;    // 40 halfs
    constexpr int kBStride = 128 + 8;      // 136 halfs

    alignas(16) __shared__ half sA_hi[kTcBM][kAStride];
    alignas(16) __shared__ half sA_lo[kTcBM][kAStride];
    alignas(16) __shared__ half sB_hi[kTcBK][kBStride];
    alignas(16) __shared__ half sB_lo[kTcBK][kBStride];

    int tile_m = 0, tile_i = 0;
    swizzle_tile_2d(static_cast<int>(blockIdx.x), grid_m, grid_i, tile_m, tile_i);
    const int block_m = tile_m * kTcBM;
    const int block_i = tile_i * kTcBI;
    const int N2 = 2 * I;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = (warp_id >> 1) * 32;      // 0, 32, 64, 96
    const int warp_half = (warp_id & 1);         // 0 (cols 0..31) or 1 (cols 32..63)
    const int warp_n_base = warp_half * 64;      // 0 or 64 in sB

    const int a_r_base = tid >> 3;
    const int a_col4 = (tid & 7) * 4;

    const int b_k_base = tid >> 5;
    const int b_sub = tid & 31;
    const size_t w_col_off = (b_sub < 16)
        ? static_cast<size_t>(block_i + b_sub * 4)
        : static_cast<size_t>(I + block_i + (b_sub - 16) * 4);
    const int b_smem_col = (b_sub < 8)
        ? (b_sub * 4)
        : ((b_sub < 16) ? (64 + (b_sub - 8) * 4)
                        : ((b_sub < 24) ? (32 + (b_sub - 16) * 4) : (96 + (b_sub - 24) * 4)));

    float acc_g[2][4][4];
    float acc_u[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                acc_g[i][j][c] = 0.0f;
                acc_u[i][j][c] = 0.0f;
            }
        }
    }

    const int num_k_tiles = H / kTcBK;

    // Prologue: load K-tile 0 into registers and store to shared memory
    float4 pre_xv[4];
    float4 pre_wv[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int r_local = a_r_base + s * 32;
        const int m_row = block_m + r_local;
        pre_xv[s] = (m_row < M)
            ? __ldg(reinterpret_cast<const float4*>(x + static_cast<size_t>(m_row) * H + a_col4))
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        const int k_local = b_k_base + s * 8;
        pre_wv[s] = __ldg(reinterpret_cast<const float4*>(
            W_gate_up + static_cast<size_t>(k_local) * N2 + w_col_off));
    }
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int r_local = a_r_base + s * 32;
        const HalfSplit2 ax0 = split_f32x2_to_f16_pair(pre_xv[s].x, pre_xv[s].y);
        const HalfSplit2 ax1 = split_f32x2_to_f16_pair(pre_xv[s].z, pre_xv[s].w);
        *reinterpret_cast<uint2*>(&sA_hi[r_local][a_col4]) = make_uint2(ax0.hi_u32, ax1.hi_u32);
        *reinterpret_cast<uint2*>(&sA_lo[r_local][a_col4]) = make_uint2(ax0.lo_u32, ax1.lo_u32);

        const int k_local = b_k_base + s * 8;
        const HalfSplit2 bw0 = split_f32x2_to_f16_pair(pre_wv[s].x, pre_wv[s].y);
        const HalfSplit2 bw1 = split_f32x2_to_f16_pair(pre_wv[s].z, pre_wv[s].w);
        *reinterpret_cast<uint2*>(&sB_hi[k_local][b_smem_col]) = make_uint2(bw0.hi_u32, bw1.hi_u32);
        *reinterpret_cast<uint2*>(&sB_lo[k_local][b_smem_col]) = make_uint2(bw0.lo_u32, bw1.lo_u32);
    }
    __syncthreads();

    for (int tile_idx = 0; tile_idx < num_k_tiles; ++tile_idx) {
        // 1. Issue global LDG.E.128 prefetch for `tile_idx + 1` BEFORE Tensor Core MMAs!
        if (tile_idx + 1 < num_k_tiles) {
            const int k_next = (tile_idx + 1) * kTcBK;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int r_local = a_r_base + s * 32;
                const int m_row = block_m + r_local;
                pre_xv[s] = (m_row < M)
                    ? __ldg(reinterpret_cast<const float4*>(
                          x + static_cast<size_t>(m_row) * H + k_next + a_col4))
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

                const int k_local = b_k_base + s * 8;
                pre_wv[s] = __ldg(reinterpret_cast<const float4*>(
                    W_gate_up + static_cast<size_t>(k_next + k_local) * N2 + w_col_off));
            }
        }

        // 2. Execute 192 Tensor Core MMAs per warp while global loads are in flight!
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_off = ks * 8;
            uint32_t a_hi[2][2], a_lo[2][2];
            uint32_t b_hi[4], b_lo[4];

            ldmatrix_x4(a_hi[0][0], a_hi[0][1], a_hi[1][0], a_hi[1][1],
                        &sA_hi[warp_m + lane][k_off]);
            ldmatrix_x4(a_lo[0][0], a_lo[0][1], a_lo[1][0], a_lo[1][1],
                        &sA_lo[warp_m + lane][k_off]);

            const int b_k_row = k_off + (lane & 7);
            const int b_g_col = warp_n_base + ((lane >> 3) * 8);
            ldmatrix_x4_trans(b_hi[0], b_hi[1], b_hi[2], b_hi[3],
                              &sB_hi[b_k_row][b_g_col]);
            ldmatrix_x4_trans(b_lo[0], b_lo[1], b_lo[2], b_lo[3],
                              &sB_lo[b_k_row][b_g_col]);

            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    mma_m16n8k8_f16(acc_g[i][j][0], acc_g[i][j][1], acc_g[i][j][2], acc_g[i][j][3],
                                    a_hi[i][0], a_hi[i][1], b_hi[j],
                                    acc_g[i][j][0], acc_g[i][j][1], acc_g[i][j][2], acc_g[i][j][3]);
                    mma_m16n8k8_f16(acc_g[i][j][0], acc_g[i][j][1], acc_g[i][j][2], acc_g[i][j][3],
                                    a_hi[i][0], a_hi[i][1], b_lo[j],
                                    acc_g[i][j][0], acc_g[i][j][1], acc_g[i][j][2], acc_g[i][j][3]);
                    mma_m16n8k8_f16(acc_g[i][j][0], acc_g[i][j][1], acc_g[i][j][2], acc_g[i][j][3],
                                    a_lo[i][0], a_lo[i][1], b_hi[j],
                                    acc_g[i][j][0], acc_g[i][j][1], acc_g[i][j][2], acc_g[i][j][3]);
                }
            }

            const int b_u_col = warp_n_base + 32 + ((lane >> 3) * 8);
            ldmatrix_x4_trans(b_hi[0], b_hi[1], b_hi[2], b_hi[3],
                              &sB_hi[b_k_row][b_u_col]);
            ldmatrix_x4_trans(b_lo[0], b_lo[1], b_lo[2], b_lo[3],
                              &sB_lo[b_k_row][b_u_col]);

            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    mma_m16n8k8_f16(acc_u[i][j][0], acc_u[i][j][1], acc_u[i][j][2], acc_u[i][j][3],
                                    a_hi[i][0], a_hi[i][1], b_hi[j],
                                    acc_u[i][j][0], acc_u[i][j][1], acc_u[i][j][2], acc_u[i][j][3]);
                    mma_m16n8k8_f16(acc_u[i][j][0], acc_u[i][j][1], acc_u[i][j][2], acc_u[i][j][3],
                                    a_hi[i][0], a_hi[i][1], b_lo[j],
                                    acc_u[i][j][0], acc_u[i][j][1], acc_u[i][j][2], acc_u[i][j][3]);
                    mma_m16n8k8_f16(acc_u[i][j][0], acc_u[i][j][1], acc_u[i][j][2], acc_u[i][j][3],
                                    a_lo[i][0], a_lo[i][1], b_hi[j],
                                    acc_u[i][j][0], acc_u[i][j][1], acc_u[i][j][2], acc_u[i][j][3]);
                }
            }
        }

        if (tile_idx + 1 < num_k_tiles) {
            __syncthreads();
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int r_local = a_r_base + s * 32;
                const HalfSplit2 ax0 = split_f32x2_to_f16_pair(pre_xv[s].x, pre_xv[s].y);
                const HalfSplit2 ax1 = split_f32x2_to_f16_pair(pre_xv[s].z, pre_xv[s].w);
                *reinterpret_cast<uint2*>(&sA_hi[r_local][a_col4]) = make_uint2(ax0.hi_u32, ax1.hi_u32);
                *reinterpret_cast<uint2*>(&sA_lo[r_local][a_col4]) = make_uint2(ax0.lo_u32, ax1.lo_u32);

                const int k_local = b_k_base + s * 8;
                const HalfSplit2 bw0 = split_f32x2_to_f16_pair(pre_wv[s].x, pre_wv[s].y);
                const HalfSplit2 bw1 = split_f32x2_to_f16_pair(pre_wv[s].z, pre_wv[s].w);
                *reinterpret_cast<uint2*>(&sB_hi[k_local][b_smem_col]) = make_uint2(bw0.hi_u32, bw1.hi_u32);
                *reinterpret_cast<uint2*>(&sB_lo[k_local][b_smem_col]) = make_uint2(bw0.lo_u32, bw1.lo_u32);
            }
            __syncthreads();
        }
    }

    const int group_id = lane >> 2;
    const int tid_in_group = lane & 3;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int m0 = block_m + warp_m + i * 16 + group_id;
        const int m1 = m0 + 8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i_col = block_i + warp_half * 32 + j * 8 + tid_in_group * 2;
            if (m0 < M) {
                const float2 r0 = make_float2(
                    silu_mul_val(acc_g[i][j][0], acc_u[i][j][0]),
                    silu_mul_val(acc_g[i][j][1], acc_u[i][j][1]));
                *reinterpret_cast<float2*>(output + static_cast<size_t>(m0) * I + i_col) = r0;
            }
            if (m1 < M) {
                const float2 r1 = make_float2(
                    silu_mul_val(acc_g[i][j][2], acc_u[i][j][2]),
                    silu_mul_val(acc_g[i][j][3], acc_u[i][j][3]));
                *reinterpret_cast<float2*>(output + static_cast<size_t>(m1) * I + i_col) = r1;
            }
        }
    }
#else
    (void)x; (void)W_gate_up; (void)output; (void)M; (void)H; (void)I; (void)grid_m; (void)grid_i;
#endif
}

// ============================================================================
// Engine 2 (Default `compute_52` PTX & SM75 Fallback):
// Double-Buffered 8x8 Register-Tiled FP32 SIMT Paired Gate+Up Kernel!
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
    swizzle_tile_2d(static_cast<int>(blockIdx.x), grid_m, grid_i, tile_m, tile_i);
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

    float acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[i][j] = 0.0f;
        }
    }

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

// ============================================================================
// Engine 3 (General Arbitrary-Shape Paired Shared-Memory Tiled Fallback):
// ============================================================================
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
        const cudaError_t err = cudaFuncGetAttributes(&attr, gate_up_tc_3mma_paired_kernel);
        if (err == cudaSuccess && attr.ptxVersion >= 75 && attr.sharedSizeBytes >= 16384) {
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
    if (aligned && ((I & 63) == 0) && ((H & 31) == 0) && tc_gate_up_compiled_in()) {
        const int grid_m = (M + kTcBM - 1) / kTcBM;
        const int grid_i = I / kTcBI;
        const unsigned int total_blocks = static_cast<unsigned int>(grid_m * grid_i);
        gate_up_tc_3mma_paired_kernel<<<total_blocks, 256>>>(
            x, W_gate_up, output, M, H, I, grid_m, grid_i);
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
