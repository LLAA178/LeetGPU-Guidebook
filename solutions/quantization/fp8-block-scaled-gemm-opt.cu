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

// Lossless branchless OCP E4M3FN -> IEEE-754 FP16 bit decoder:
// Every finite E4M3FN value (including all 7 subnormals 2^-9 .. 7*2^-9 and
// all normals up to 448.0) is 100% bit-exactly representable in FP16!
__device__ __forceinline__ uint16_t decode_e4m3_fp16_bits(uint8_t b) {
    const uint16_t sign = static_cast<uint16_t>(b & 0x80u) << 8;
    const uint32_t em = b & 0x7fu;
    if (em == 0x7fu) return 0x7e00u;
    const uint16_t norm = static_cast<uint16_t>((em << 7) + 0x2000u);
    const uint16_t sub = static_cast<uint16_t>(
        ((0x232221201e1c1800ULL >> (em * 8u)) & 0xffULL) << 8);
    return sign | ((em >= 8u) ? norm : sub);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
__device__ __forceinline__ uint32_t decode_e4m3x2_fp16x2(uint32_t pair_bytes) {
    const uint32_t lo = decode_e4m3_fp16_bits(static_cast<uint8_t>(pair_bytes & 0xffu));
    const uint32_t hi = decode_e4m3_fp16_bits(static_cast<uint8_t>((pair_bytes >> 8) & 0xffu));
    return lo | (hi << 16);
}

__device__ __forceinline__ uint4 decode_e4m3x8_to_h8(uint2 raw8) {
    uint4 out;
    out.x = decode_e4m3x2_fp16x2(raw8.x);
    out.y = decode_e4m3x2_fp16x2(raw8.x >> 16);
    out.z = decode_e4m3x2_fp16x2(raw8.y);
    out.w = decode_e4m3x2_fp16x2(raw8.y >> 16);
    return out;
}
#endif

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
// - Tile `BM = 64, BN = 64, BK = 32` (`128` threads = `4` warps -> `32 x 32`
//   per warp, `16,384 B` (16 KiB) zero-padding XOR-swizzled smem -> 3-4 blocks/SM,
//   0 stack frame, 0 spills!).
// - Exploits lossless E4M3FN -> FP16 decoding + 1x128 block scale factoring:
//   accumulates 4 tiles of `BK = 32` (`128` K-elements) in `sub_acc` via exact
//   1-MMA Tensor Core (`65 TFLOPS` peak!), then multiplies by
//   `x_scales[m, kb] * w_scales[n, kb]` and flushes into `master_acc`!
// ============================================================================
constexpr int kTcBM = 64;
constexpr int kTcBN = 64;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
constexpr int kTcBK = 32;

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

__global__ __launch_bounds__(128) void fp8_block_gemm_tc_sm75_kernel(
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    // 2 stages * (64 * 4 * 16B + 64 * 4 * 16B) = 16,384 B (16.0 KiB) -> 3-4 blocks/SM!
    __shared__ __align__(16) uint4 sA[2][kTcBM][4];
    __shared__ __align__(16) uint4 sB[2][kTcBN][4];

    int bm = 0, bn = 0;
    decode_swizzled_tile(static_cast<int>(blockIdx.x), grid_m, grid_n, bm, bn);
    const int block_m = bm * kTcBM;
    const int block_n = bn * kTcBN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = (warp_id >> 1) * 32;  // 0 or 32
    const int warp_n = (warp_id & 1) * 32;   // 0 or 32

    // 128 threads load [64 x 32 bytes] = 256 uint2s (2 uint2s of A + 2 uint2s of B per thread!)
    const int ld_r0 = tid >> 2;              // 0..31
    const int ld_r1 = ld_r0 + 32;            // 32..63
    const int ld_c4 = tid & 3;               // 0..3 (each is 8 FP8 bytes -> 1 uint4 of FP16)
    const int swz0 = ld_c4 ^ ((ld_r0 >> 1) & 3);
    const int swz1 = ld_c4 ^ ((ld_r1 >> 1) & 3);

    float master_acc[2][4][4] = {};
    float sub_acc[2][4][4] = {};

    const int num_k_tiles = K / kTcBK;  // K % 128 == 0 => K % 32 == 0 exact!
    const int scale_cols = K >> 7;
    const int gid = lane >> 2;
    const int tid_g = lane & 3;

    // Prologue: load tile 0 into stage 0
    {
        const int c_off = ld_c4 * 8;
        const uint2 xa0 = load_fp8_u2_safe(x_q, M, K, block_m + ld_r0, c_off, aligned_x8);
        const uint2 xa1 = load_fp8_u2_safe(x_q, M, K, block_m + ld_r1, c_off, aligned_x8);
        const uint2 wb0 = load_fp8_u2_safe(w_q, N, K, block_n + ld_r0, c_off, aligned_w8);
        const uint2 wb1 = load_fp8_u2_safe(w_q, N, K, block_n + ld_r1, c_off, aligned_w8);

        sA[0][ld_r0][swz0] = decode_e4m3x8_to_h8(xa0);
        sA[0][ld_r1][swz1] = decode_e4m3x8_to_h8(xa1);
        sB[0][ld_r0][swz0] = decode_e4m3x8_to_h8(wb0);
        sB[0][ld_r1][swz1] = decode_e4m3x8_to_h8(wb1);
    }
    __syncthreads();

    const int a_row_lane = warp_m + lane;
    const int b_row_lane = warp_n + lane;

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (kt + 1 < num_k_tiles);

        uint2 preA0, preA1, preB0, preB1;
        if (has_next) {
            const int next_c = (kt + 1) * kTcBK + ld_c4 * 8;
            preA0 = load_fp8_u2_safe(x_q, M, K, block_m + ld_r0, next_c, aligned_x8);
            preA1 = load_fp8_u2_safe(x_q, M, K, block_m + ld_r1, next_c, aligned_x8);
            preB0 = load_fp8_u2_safe(w_q, N, K, block_n + ld_r0, next_c, aligned_w8);
            preB1 = load_fp8_u2_safe(w_q, N, K, block_n + ld_r1, next_c, aligned_w8);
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
            const int swz_a = ks ^ ((a_row_lane >> 1) & 3);
            const int swz_b = ks ^ ((b_row_lane >> 1) & 3);

            uint32_t frag_a[2][2];
            uint32_t frag_b[4];
            ldmatrix_x4(frag_a[0][0], frag_a[0][1], frag_a[1][0], frag_a[1][1],
                        &sA[cur][a_row_lane][swz_a]);
            ldmatrix_x4(frag_b[0], frag_b[1], frag_b[2], frag_b[3],
                        &sB[cur][b_row_lane][swz_b]);

            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    mma_m16n8k8_acc(sub_acc[i][j], frag_a[i][0], frag_a[i][1], frag_b[j]);
                }
            }
        }

        // Flush 1x128 block scales at the end of every 4 tiles (128 K elements)
        if ((kt & 3) == 3) {
            const int kb = kt >> 2;
            float ws_p[4][2];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int gc = block_n + warp_n + j * 8 + tid_g * 2;
                ws_p[j][0] = (gc < N)
                                 ? __ldg(&w_scales[static_cast<size_t>(gc) * scale_cols + kb])
                                 : 0.0f;
                ws_p[j][1] = (gc + 1 < N)
                                 ? __ldg(&w_scales[static_cast<size_t>(gc + 1) * scale_cols + kb])
                                 : 0.0f;
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int gr0 = block_m + warp_m + i * 16 + gid;
                const int gr1 = gr0 + 8;
                const float xs0 =
                    (gr0 < M) ? __ldg(&x_scales[static_cast<size_t>(gr0) * scale_cols + kb]) : 0.0f;
                const float xs1 =
                    (gr1 < M) ? __ldg(&x_scales[static_cast<size_t>(gr1) * scale_cols + kb]) : 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    master_acc[i][j][0] =
                        fmaf(sub_acc[i][j][0], xs0 * ws_p[j][0], master_acc[i][j][0]);
                    master_acc[i][j][1] =
                        fmaf(sub_acc[i][j][1], xs0 * ws_p[j][1], master_acc[i][j][1]);
                    master_acc[i][j][2] =
                        fmaf(sub_acc[i][j][2], xs1 * ws_p[j][0], master_acc[i][j][2]);
                    master_acc[i][j][3] =
                        fmaf(sub_acc[i][j][3], xs1 * ws_p[j][1], master_acc[i][j][3]);
                }
            }
        }

        if (has_next) {
            sA[nxt][ld_r0][swz0] = decode_e4m3x8_to_h8(preA0);
            sA[nxt][ld_r1][swz1] = decode_e4m3x8_to_h8(preA1);
            sB[nxt][ld_r0][swz0] = decode_e4m3x8_to_h8(preB0);
            sB[nxt][ld_r1][swz1] = decode_e4m3x8_to_h8(preB1);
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
                    *reinterpret_cast<half2*>(&row0[gc]) =
                        __floats2half2_rn(master_acc[i][j][0], master_acc[i][j][1]);
                } else {
                    if (gc < N) row0[gc] = __float2half_rn(master_acc[i][j][0]);
                    if (gc + 1 < N) row0[gc + 1] = __float2half_rn(master_acc[i][j][1]);
                }
            }
            if (gr1 < M) {
                __half* row1 = y + static_cast<size_t>(gr1) * static_cast<size_t>(N);
                if (vec2_out && (gc + 1 < N)) {
                    *reinterpret_cast<half2*>(&row1[gc]) =
                        __floats2half2_rn(master_acc[i][j][2], master_acc[i][j][3]);
                } else {
                    if (gc < N) row1[gc] = __float2half_rn(master_acc[i][j][2]);
                    if (gc + 1 < N) row1[gc + 1] = __float2half_rn(master_acc[i][j][3]);
                }
            }
        }
    }
#else
    (void)x_q; (void)x_scales; (void)w_q; (void)w_scales; (void)y;
    (void)M; (void)N; (void)K; (void)grid_m; (void)grid_n; (void)aligned_x8; (void)aligned_w8;
#endif
}

// ============================================================================
// Path B (Default-Arch `compute_52` PTX Auto-Dispatched SIMT Path):
// Double-Buffered `128 x 128 x 16` Register-Tiled `8 x 8` FP32 SGEMM with
// 8-byte (`uint2`) FP8 Global Prefetch + On-the-Fly Dequantization!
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

    const int ld_row = tid >> 1;          // 0..127
    const int ld_k8 = (tid & 1) * 8;      // 0 or 8
    const int scale_cols = K >> 7;
    const int num_k_tiles = K / kSimtBK;  // K % 128 == 0 => K % 16 == 0 exact!

    float c00[4][4] = {}, c01[4][4] = {}, c10[4][4] = {}, c11[4][4] = {};

    // Prologue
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
                    *reinterpret_cast<uint2*>(&row_out[col0]) = packed;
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
                    *reinterpret_cast<uint2*>(&row_out[col1]) = packed;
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

    // K is guaranteed divisible by 128 => row stride is always divisible by 16!
    const bool aligned_x8 = is_aligned_8b(x_q);
    const bool aligned_w8 = is_aligned_8b(w_q);

    if (s_use_tc == 1) {
        const int grid_m = (M + kTcBM - 1) / kTcBM;
        const int grid_n = (N + kTcBN - 1) / kTcBN;
        fp8_block_gemm_tc_sm75_kernel<<<static_cast<unsigned int>(grid_m * grid_n), 128>>>(
            x_q, x_scales, w_q, w_scales, y, M, N, K, grid_m, grid_n, aligned_x8, aligned_w8);
    } else {
        const int grid_m = (M + kSimtBM - 1) / kSimtBM;
        const int grid_n = (N + kSimtBN - 1) / kSimtBN;
        fp8_block_gemm_simt_pipelined_kernel<<<static_cast<unsigned int>(grid_m * grid_n), 256>>>(
            x_q, x_scales, w_q, w_scales, y, M, N, K, grid_m, grid_n, aligned_x8, aligned_w8);
    }
}
