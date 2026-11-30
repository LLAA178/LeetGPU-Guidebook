#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace {

constexpr int kSwizzleGroupM = 8;

__host__ __device__ __forceinline__ bool is_aligned_8b(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u;
}

// Lossless branchless OCP E4M3FN -> IEEE-754 FP16 bit decoder (universal helper)
__device__ __forceinline__ uint16_t decode_e4m3_fp16_bits(uint8_t b) {
    const uint16_t sign = static_cast<uint16_t>(b & 0x80u) << 8;
    const uint32_t em = b & 0x7fu;
    if (em == 0x7fu) return 0x7e00u;
    const uint16_t norm = static_cast<uint16_t>((em << 7) + 0x2000u);
    const uint16_t sub = static_cast<uint16_t>(
        ((0x232221201e1c1800ULL >> (em * 8u)) & 0xffULL) << 8);
    return sign | ((em >= 8u) ? norm : sub);
}

__device__ __forceinline__ float decode_e4m3_f32(uint8_t b) {
    const uint16_t hbits = decode_e4m3_fp16_bits(b);
    __half h;
    memcpy(&h, &hbits, sizeof(uint16_t));
    return __half2float(h);
}

__device__ __forceinline__ void decode_swizzled_tile(int pid,
                                                     int grid_m,
                                                     int grid_n,
                                                     int& bm,
                                                     int& bn) {
    const int tiles_in_group = kSwizzleGroupM * grid_n;
    const int group_id = pid / tiles_in_group;
    const int first_m = group_id * kSwizzleGroupM;
    const int rem_m = grid_m - first_m;
    const int group_m = (rem_m < kSwizzleGroupM) ? rem_m : kSwizzleGroupM;
    const int in_group = pid - group_id * tiles_in_group;
    bm = first_m + (in_group % group_m);
    bn = in_group / group_m;
}

__device__ __forceinline__ uint2 load_fp8_u2_safe(const uint8_t* __restrict__ mat,
                                                  int rows,
                                                  int K,
                                                  int r,
                                                  int c,
                                                  bool aligned8) {
    if (r >= rows) {
        return make_uint2(0u, 0u);
    }
    const uint8_t* ptr = mat + static_cast<size_t>(r) * static_cast<size_t>(K) + c;
    if (aligned8) {
        return __ldg(reinterpret_cast<const uint2*>(ptr));
    }
    uint32_t w0 = 0u, w1 = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        w0 |= (static_cast<uint32_t>(__ldg(&ptr[i])) << (i * 8));
        w1 |= (static_cast<uint32_t>(__ldg(&ptr[4 + i])) << (i * 8));
    }
    return make_uint2(w0, w1);
}

// ============================================================================
// Path A (`__CUDA_ARCH__ >= 750`, Turing 1-MMA Exact FP16 Tensor Core):
//   1. `fp8_predecode_unscaled_kernel`: Bit-exact 4-instruction SIMD `half2`
//      decoder (`__byte_perm` + `__hmul2(..., 256.0f)`) converts `x_q [M, K]`
//      and `w_q [N, K]` ONCE into lossless `half` (`uint4` = 8 halves),
//      eliminating 64x/16x redundant per-CTA bit decoding!
//   2. `fp8_block_gemm_tc_sm75_kernel`: `BM = 128, BN = 128, BK = 32`
//      (`512` threads = `16` warps in `4x4` layout -> `32x32` per warp =
//      64 acc regs, `32.0 KiB` XOR-swizzled double-buffered smem, 50% SM
//      occupancy, 0 spills!) accumulating 4 tiles of `BK=32` in `sub_acc`
//      and flushing `1x128` FP32 block scales into `master_acc`!
// ============================================================================
constexpr int kTcBM = 128;
constexpr int kTcBN = 128;

struct Fp8TcWorkspace {
    uint4* x_h8 = nullptr;
    uint4* w_h8 = nullptr;
    size_t cap_x = 0;
    size_t cap_w = 0;
};

inline void ensure_fp8_ws(Fp8TcWorkspace& ws, size_t x_u4, size_t w_u4) {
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
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
__device__ __forceinline__ uint32_t decode_e4m3x2_simd_u32(uint32_t u01) {
    // u01 has bytes [0, b1, 0, b0]. Both normal and subnormal E4M3FN values
    // placed at bits [13:7] equal (true_val * 2^-8) in IEEE-754 FP16!
    const uint32_t s = ((u01 & 0x00800080u) << 8) | ((u01 & 0x007f007fu) << 7);
    const uint32_t kScale256 = 0x5c005c00u;  // half2(256.0, 256.0)
    half2 scale_h2, raw_h2;
    memcpy(&scale_h2, &kScale256, sizeof(uint32_t));
    memcpy(&raw_h2, &s, sizeof(uint32_t));
    const half2 prod = __hmul2(raw_h2, scale_h2);
    uint32_t res;
    memcpy(&res, &prod, sizeof(uint32_t));
    if ((u01 & 0x0000007fu) == 0x7fu) res = (res & 0xffff0000u) | 0x7e00u;
    if ((u01 & 0x007f0000u) == 0x007f0000u) res = (res & 0x0000ffffu) | 0x7e000000u;
    return res;
}

__device__ __forceinline__ uint4 decode_e4m3x8_simd(uint2 raw8) {
    return make_uint4(
        decode_e4m3x2_simd_u32(__byte_perm(raw8.x, 0u, 0x4140u)),
        decode_e4m3x2_simd_u32(__byte_perm(raw8.x, 0u, 0x4342u)),
        decode_e4m3x2_simd_u32(__byte_perm(raw8.y, 0u, 0x4140u)),
        decode_e4m3x2_simd_u32(__byte_perm(raw8.y, 0u, 0x4342u)));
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

__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0,
                                            uint32_t& r1,
                                            const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k8_acc(float (&d)[4],
                                                uint32_t a0,
                                                uint32_t a1,
                                                uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
}
#endif

__global__ __launch_bounds__(256) void fp8_predecode_unscaled_kernel(
    const uint8_t* __restrict__ q_ptr,
    uint4* __restrict__ out_h8,
    int rows,
    int K,
    bool aligned8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const int k8_cols = K >> 3;
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(k8_cols);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
         idx < total;
         idx += static_cast<size_t>(gridDim.x) * 256u) {
        const int r = static_cast<int>(idx / static_cast<size_t>(k8_cols));
        const int c8 = static_cast<int>(idx - static_cast<size_t>(r) * static_cast<size_t>(k8_cols));
        const uint2 raw8 = load_fp8_u2_safe(q_ptr, rows, K, r, c8 * 8, aligned8);
        out_h8[idx] = decode_e4m3x8_simd(raw8);
    }
#else
    (void)q_ptr; (void)out_h8; (void)rows; (void)K; (void)aligned8;
#endif
}

__global__ __launch_bounds__(512) void fp8_block_gemm_tc_sm75_kernel(
    const uint4* __restrict__ x_h8,
    const float* __restrict__ x_scales,
    const uint4* __restrict__ w_h8,
    const float* __restrict__ w_scales,
    __half* __restrict__ y,
    int M,
    int N,
    int K,
    int grid_m,
    int grid_n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    // 2 stages * (128 * 4 * 16B + 128 * 4 * 16B) = 32,768 B (32.0 KiB), 512 threads = 50% occupancy!
    __shared__ __align__(16) uint4 sA[2][kTcBM][4];
    __shared__ __align__(16) uint4 sB[2][kTcBN][4];

    int bm = 0, bn = 0;
    decode_swizzled_tile(static_cast<int>(blockIdx.x), grid_m, grid_n, bm, bn);
    const int block_m = bm * kTcBM;
    const int block_n = bn * kTcBN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;            // 0..15
    const int lane = tid & 31;
    const int warp_m = (warp_id >> 2) * 32;  // 0, 32, 64, 96
    const int warp_n = (warp_id & 3) * 32;   // 0, 32, 64, 96

    const int ld_r = tid >> 2;               // 0..127
    const int ld_c = tid & 3;                // 0..3
    const int swz = ld_c ^ ((ld_r >> 1) & 3);
    const int k8_cols = K >> 3;

    float master_acc[2][4][4] = {};
    float sub_acc[2][4][4] = {};

    const int num_k_tiles = K >> 5;          // K % 128 == 0 => K % 32 == 0 exact!
    const int scale_cols = K >> 7;
    const int gid = lane >> 2;
    const int tid_g = lane & 3;

    {
        sA[0][ld_r][swz] = (block_m + ld_r < M)
            ? __ldg(&x_h8[static_cast<size_t>(block_m + ld_r) * k8_cols + ld_c])
            : make_uint4(0, 0, 0, 0);
        sB[0][ld_r][swz] = (block_n + ld_r < N)
            ? __ldg(&w_h8[static_cast<size_t>(block_n + ld_r) * k8_cols + ld_c])
            : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    const int a_row_lane = warp_m + lane;
    const int b_row_lo = warp_n + (lane & 15);
    const int b_row_hi = warp_n + 16 + (lane & 15);

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        uint4 preA = make_uint4(0, 0, 0, 0);
        uint4 preB = make_uint4(0, 0, 0, 0);
        if (kt + 1 < num_k_tiles) {
            const int nc = (kt + 1) * 4 + ld_c;
            if (block_m + ld_r < M) {
                preA = __ldg(&x_h8[static_cast<size_t>(block_m + ld_r) * k8_cols + nc]);
            }
            if (block_n + ld_r < N) {
                preB = __ldg(&w_h8[static_cast<size_t>(block_n + ld_r) * k8_cols + nc]);
            }
        }

        if ((kt & 3) == 0) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    sub_acc[i][j][0] = 0.0f;
                    sub_acc[i][j][1] = 0.0f;
                    sub_acc[i][j][2] = 0.0f;
                    sub_acc[i][j][3] = 0.0f;
                }
            }
        }

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t fa[2][2], fb0, fb1;
            ldmatrix_x4(fa[0][0], fa[0][1], fa[1][0], fa[1][1],
                        &sA[cur][a_row_lane][ks ^ ((a_row_lane >> 1) & 3)]);

            ldmatrix_x2(fb0, fb1, &sB[cur][b_row_lo][ks ^ ((b_row_lo >> 1) & 3)]);
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                mma_m16n8k8_acc(sub_acc[i][0], fa[i][0], fa[i][1], fb0);
                mma_m16n8k8_acc(sub_acc[i][1], fa[i][0], fa[i][1], fb1);
            }

            ldmatrix_x2(fb0, fb1, &sB[cur][b_row_hi][ks ^ ((b_row_hi >> 1) & 3)]);
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                mma_m16n8k8_acc(sub_acc[i][2], fa[i][0], fa[i][1], fb0);
                mma_m16n8k8_acc(sub_acc[i][3], fa[i][0], fa[i][1], fb1);
            }
        }

        if ((kt & 3) == 3) {
            const int kb = kt >> 2;
            float ws_p[4][2];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int gc = block_n + warp_n + j * 8 + tid_g * 2;
                ws_p[j][0] = (gc < N) ? __ldg(&w_scales[static_cast<size_t>(gc) * scale_cols + kb]) : 0.0f;
                ws_p[j][1] = (gc + 1 < N) ? __ldg(&w_scales[static_cast<size_t>(gc + 1) * scale_cols + kb]) : 0.0f;
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int gr0 = block_m + warp_m + i * 16 + gid;
                const int gr1 = gr0 + 8;
                const float xs0 = (gr0 < M) ? __ldg(&x_scales[static_cast<size_t>(gr0) * scale_cols + kb]) : 0.0f;
                const float xs1 = (gr1 < M) ? __ldg(&x_scales[static_cast<size_t>(gr1) * scale_cols + kb]) : 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    master_acc[i][j][0] = fmaf(sub_acc[i][j][0], xs0 * ws_p[j][0], master_acc[i][j][0]);
                    master_acc[i][j][1] = fmaf(sub_acc[i][j][1], xs0 * ws_p[j][1], master_acc[i][j][1]);
                    master_acc[i][j][2] = fmaf(sub_acc[i][j][2], xs1 * ws_p[j][0], master_acc[i][j][2]);
                    master_acc[i][j][3] = fmaf(sub_acc[i][j][3], xs1 * ws_p[j][1], master_acc[i][j][3]);
                }
            }
        }

        if (kt + 1 < num_k_tiles) {
            sA[nxt][ld_r][swz] = preA;
            sB[nxt][ld_r][swz] = preB;
            __syncthreads();
        }
    }

    const bool vec2_out = ((N & 1) == 0) && ((reinterpret_cast<uintptr_t>(y) & 3u) == 0u);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int gr0 = block_m + warp_m + i * 16 + gid;
        const int gr1 = gr0 + 8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int gc = block_n + warp_n + j * 8 + tid_g * 2;
            if (gr0 < M) {
                __half* row0 = y + static_cast<size_t>(gr0) * static_cast<size_t>(N);
                if (vec2_out && (gc + 1 < N)) {
                    const half2 h = __floats2half2_rn(master_acc[i][j][0], master_acc[i][j][1]);
                    uint32_t u;
                    memcpy(&u, &h, sizeof(uint32_t));
                    asm volatile("st.global.cs.u32 [%0], %1;" : : "l"(row0 + gc), "r"(u) : "memory");
                } else {
                    if (gc < N) row0[gc] = __float2half_rn(master_acc[i][j][0]);
                    if (gc + 1 < N) row0[gc + 1] = __float2half_rn(master_acc[i][j][1]);
                }
            }
            if (gr1 < M) {
                __half* row1 = y + static_cast<size_t>(gr1) * static_cast<size_t>(N);
                if (vec2_out && (gc + 1 < N)) {
                    const half2 h = __floats2half2_rn(master_acc[i][j][2], master_acc[i][j][3]);
                    uint32_t u;
                    memcpy(&u, &h, sizeof(uint32_t));
                    asm volatile("st.global.cs.u32 [%0], %1;" : : "l"(row1 + gc), "r"(u) : "memory");
                } else {
                    if (gc < N) row1[gc] = __float2half_rn(master_acc[i][j][2]);
                    if (gc + 1 < N) row1[gc + 1] = __float2half_rn(master_acc[i][j][3]);
                }
            }
        }
    }
#else
    (void)x_h8; (void)x_scales; (void)w_h8; (void)w_scales; (void)y;
    (void)M; (void)N; (void)K; (void)grid_m; (void)grid_n;
#endif
}

// ============================================================================
// Path B (Default-Arch `compute_52` PTX Auto-Dispatched SIMT Path):
// ============================================================================
constexpr int kSimtBM = 128;
constexpr int kSimtBN = 128;
constexpr int kSimtBK = 16;

__device__ __forceinline__ void unpack_fp8_u2_scaled(float (&smem)[kSimtBK][kSimtBM + 4],
                                                     int k_base,
                                                     int r_loc,
                                                     uint2 raw8,
                                                     float scale) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint8_t b0 = static_cast<uint8_t>((raw8.x >> (i * 8)) & 0xffu);
        const uint8_t b1 = static_cast<uint8_t>((raw8.y >> (i * 8)) & 0xffu);
        smem[k_base + i][r_loc] = decode_e4m3_f32(b0) * scale;
        smem[k_base + 4 + i][r_loc] = decode_e4m3_f32(b1) * scale;
    }
}

__global__ __launch_bounds__(256) void fp8_block_gemm_simt_pipelined_kernel(
    const uint8_t* __restrict__ x_q,
    const float* __restrict__ x_scales,
    const uint8_t* __restrict__ w_q,
    const float* __restrict__ w_scales,
    __half* __restrict__ y,
    int M,
    int N,
    int K,
    int grid_m,
    int grid_n,
    bool aligned_x8,
    bool aligned_w8) {
    __shared__ __align__(16) float sA[2][kSimtBK][kSimtBM + 4];
    __shared__ __align__(16) float sB[2][kSimtBK][kSimtBN + 4];

    int bm = 0, bn = 0;
    decode_swizzled_tile(static_cast<int>(blockIdx.x), grid_m, grid_n, bm, bn);
    const int block_m = bm * kSimtBM;
    const int block_n = bn * kSimtBN;

    const int tid = static_cast<int>(threadIdx.x);
    const int ty = tid >> 4;
    const int tx = tid & 15;

    const int ld_row = tid >> 1;
    const int ld_k8 = (tid & 1) * 8;
    const int scale_cols = K >> 7;
    const int num_k_tiles = K / kSimtBK;

    float c00[4][4] = {}, c01[4][4] = {}, c10[4][4] = {}, c11[4][4] = {};

    {
        const uint2 pa = load_fp8_u2_safe(x_q, M, K, block_m + ld_row, ld_k8, aligned_x8);
        const uint2 pb = load_fp8_u2_safe(w_q, N, K, block_n + ld_row, ld_k8, aligned_w8);
        const float sa = (block_m + ld_row < M)
                             ? __ldg(&x_scales[static_cast<size_t>(block_m + ld_row) * scale_cols])
                             : 0.0f;
        const float sb = (block_n + ld_row < N)
                             ? __ldg(&w_scales[static_cast<size_t>(block_n + ld_row) * scale_cols])
                             : 0.0f;
        unpack_fp8_u2_scaled(sA[0], ld_k8, ld_row, pa, sa);
        unpack_fp8_u2_scaled(sB[0], ld_k8, ld_row, pb, sb);
    }
    __syncthreads();

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (kt + 1 < num_k_tiles);

        uint2 pre_a = make_uint2(0u, 0u), pre_b = make_uint2(0u, 0u);
        float pre_sa = 0.0f, pre_sb = 0.0f;
        if (has_next) {
            const int next_k = (kt + 1) * kSimtBK;
            const int kb = next_k >> 7;
            pre_a = load_fp8_u2_safe(x_q, M, K, block_m + ld_row, next_k + ld_k8, aligned_x8);
            pre_b = load_fp8_u2_safe(w_q, N, K, block_n + ld_row, next_k + ld_k8, aligned_w8);
            pre_sa = (block_m + ld_row < M)
                         ? __ldg(&x_scales[static_cast<size_t>(block_m + ld_row) * scale_cols + kb])
                         : 0.0f;
            pre_sb = (block_n + ld_row < N)
                         ? __ldg(&w_scales[static_cast<size_t>(block_n + ld_row) * scale_cols + kb])
                         : 0.0f;
        }

        #pragma unroll
        for (int kk = 0; kk < kSimtBK; ++kk) {
            const float4 a0 = *reinterpret_cast<const float4*>(&sA[cur][kk][ty * 4]);
            const float4 a1 = *reinterpret_cast<const float4*>(&sA[cur][kk][ty * 4 + 64]);
            const float4 b0 = *reinterpret_cast<const float4*>(&sB[cur][kk][tx * 4]);
            const float4 b1 = *reinterpret_cast<const float4*>(&sB[cur][kk][tx * 4 + 64]);

            const float av0[4] = {a0.x, a0.y, a0.z, a0.w};
            const float av1[4] = {a1.x, a1.y, a1.z, a1.w};
            const float bv0[4] = {b0.x, b0.y, b0.z, b0.w};
            const float bv1[4] = {b1.x, b1.y, b1.z, b1.w};

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    c00[i][j] = fmaf(av0[i], bv0[j], c00[i][j]);
                    c01[i][j] = fmaf(av0[i], bv1[j], c01[i][j]);
                    c10[i][j] = fmaf(av1[i], bv0[j], c10[i][j]);
                    c11[i][j] = fmaf(av1[i], bv1[j], c11[i][j]);
                }
            }
        }

        if (has_next) {
            unpack_fp8_u2_scaled(sA[nxt], ld_k8, ld_row, pre_a, pre_sa);
            unpack_fp8_u2_scaled(sB[nxt], ld_k8, ld_row, pre_b, pre_sb);
            __syncthreads();
        }
    }

    const int col0 = block_n + tx * 4;
    const int col1 = col0 + 64;
    const bool vec4_out = ((N & 3) == 0) && is_aligned_8b(y);

    auto write_sub = [&](int r_off, const float (&s0)[4][4], const float (&s1)[4][4]) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int gr = block_m + r_off + i;
            if (gr < M) {
                __half* row_out = y + static_cast<size_t>(gr) * static_cast<size_t>(N);
                if (vec4_out && (col0 + 4 <= N)) {
                    const half2 h0 = __floats2half2_rn(s0[i][0], s0[i][1]);
                    const half2 h1 = __floats2half2_rn(s0[i][2], s0[i][3]);
                    uint2 packed;
                    memcpy(&packed.x, &h0, 4);
                    memcpy(&packed.y, &h1, 4);
#ifdef __CUDA_ARCH__
                    asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};"
                                 :
                                 : "l"(row_out + col0), "r"(packed.x), "r"(packed.y)
                                 : "memory");
#else
                    *reinterpret_cast<uint2*>(&row_out[col0]) = packed;
#endif
                } else {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (col0 + j < N) row_out[col0 + j] = __float2half_rn(s0[i][j]);
                    }
                }
                if (vec4_out && (col1 + 4 <= N)) {
                    const half2 h0 = __floats2half2_rn(s1[i][0], s1[i][1]);
                    const half2 h1 = __floats2half2_rn(s1[i][2], s1[i][3]);
                    uint2 packed;
                    memcpy(&packed.x, &h0, 4);
                    memcpy(&packed.y, &h1, 4);
#ifdef __CUDA_ARCH__
                    asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};"
                                 :
                                 : "l"(row_out + col1), "r"(packed.x), "r"(packed.y)
                                 : "memory");
#else
                    *reinterpret_cast<uint2*>(&row_out[col1]) = packed;
#endif
                } else {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (col1 + j < N) row_out[col1 + j] = __float2half_rn(s1[i][j]);
                    }
                }
            }
        }
    };
    write_sub(ty * 4, c00, c01);
    write_sub(ty * 4 + 64, c10, c11);
}

}  // namespace

// x_q, x_scales, w_q, w_scales, y are device pointers
extern "C" void solve(const uint8_t* x_q, const float* x_scales, const uint8_t* w_q,
                      const float* w_scales, __half* y, int M, int N, int K) {
    if (M <= 0 || N <= 0 || K <= 0) {
        return;
    }

    static int s_use_tc = -1;
    if (s_use_tc < 0) {
        cudaFuncAttributes attr{};
        if (cudaFuncGetAttributes(&attr, fp8_block_gemm_tc_sm75_kernel) == cudaSuccess &&
            attr.ptxVersion >= 75 && attr.binaryVersion >= 75) {
            s_use_tc = 1;
        } else {
            s_use_tc = 0;
        }
    }

    const bool aligned_x8 = is_aligned_8b(x_q);
    const bool aligned_w8 = is_aligned_8b(w_q);

    if (s_use_tc == 1) {
        const size_t x_u4 = static_cast<size_t>(M) * static_cast<size_t>(K >> 3);
        const size_t w_u4 = static_cast<size_t>(N) * static_cast<size_t>(K >> 3);
        static Fp8TcWorkspace ws;
        ensure_fp8_ws(ws, x_u4, w_u4);

        const unsigned int bx = static_cast<unsigned int>((x_u4 + 255u) / 256u);
        const unsigned int bw = static_cast<unsigned int>((w_u4 + 255u) / 256u);
        fp8_predecode_unscaled_kernel<<<bx, 256>>>(x_q, ws.x_h8, M, K, aligned_x8);
        fp8_predecode_unscaled_kernel<<<bw, 256>>>(w_q, ws.w_h8, N, K, aligned_w8);

        const int grid_m = (M + kTcBM - 1) / kTcBM;
        const int grid_n = (N + kTcBN - 1) / kTcBN;
        fp8_block_gemm_tc_sm75_kernel<<<static_cast<unsigned int>(grid_m * grid_n), 512>>>(
            ws.x_h8, x_scales, ws.w_h8, w_scales, y, M, N, K, grid_m, grid_n);
    } else {
        const int grid_m = (M + kSimtBM - 1) / kSimtBM;
        const int grid_n = (N + kSimtBN - 1) / kSimtBN;
        fp8_block_gemm_simt_pipelined_kernel<<<static_cast<unsigned int>(grid_m * grid_n), 256>>>(
            x_q, x_scales, w_q, w_scales, y, M, N, K, grid_m, grid_n, aligned_x8, aligned_w8);
    }
}
