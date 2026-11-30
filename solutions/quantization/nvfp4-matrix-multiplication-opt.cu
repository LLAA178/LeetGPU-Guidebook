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

// Lossless branchless OCP FP4_E2M1 -> IEEE-754 FP16 bit decoder
__device__ __forceinline__ uint16_t decode_fp4_fp16_bits(uint32_t nib) {
    const uint16_t sign = static_cast<uint16_t>(nib & 8u) << 12;
    const uint32_t mag = nib & 7u;
    const uint16_t body = static_cast<uint16_t>(
        ((0x464442403e3c3800ULL >> (mag * 8u)) & 0xffULL) << 8);
    return sign | body;
}

// Lossless branchless OCP E4M3FN -> IEEE-754 FP16 bit decoder
__device__ __forceinline__ uint16_t decode_e4m3_fp16_bits(uint8_t b) {
    const uint16_t sign = static_cast<uint16_t>(b & 0x80u) << 8;
    const uint32_t em = b & 0x7fu;
    if (em == 0x7fu) return 0x7e00u;
    const uint16_t norm = static_cast<uint16_t>((em << 7) + 0x2000u);
    const uint16_t sub = static_cast<uint16_t>(
        ((0x232221201e1c1800ULL >> (em * 8u)) & 0xffULL) << 8);
    return sign | ((em >= 8u) ? norm : sub);
}

__device__ __forceinline__ float decode_fp4_f32(uint32_t nib) {
    const uint16_t hbits = decode_fp4_fp16_bits(nib);
    __half h;
    memcpy(&h, &hbits, sizeof(uint16_t));
    return __half2float(h);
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

// Loads 8 packed bytes (16 FP4 elements = 1 NVFP4 block); K is always a multiple of 16,
// so K/2 is always a multiple of 8 bytes!
__device__ __forceinline__ uint2 load_nvfp4_block8(const uint8_t* __restrict__ q,
                                                   int rows,
                                                   int k_bytes_stride,
                                                   int r,
                                                   int byte_col,
                                                   bool aligned8) {
    if (r >= rows || byte_col >= k_bytes_stride) {
        return make_uint2(0u, 0u);
    }
    const uint8_t* ptr = q + static_cast<size_t>(r) * static_cast<size_t>(k_bytes_stride) + byte_col;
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
// - Mathematical key: every dequantized NVFP4 product `FP4_E2M1 * E4M3FN` has
//   at most 4 mantissa bits and exponent in `[2^-10, 2688]`, so it is 100%
//   bit-exactly representable in a single IEEE-754 `__half` (`FP16`) with ZERO
//   rounding error!
// - Tile `BM = 128, BN = 128, BK = 32` (`256` threads = `8` warps -> `32 x 64`
//   per warp, `32.0 KiB` zero-padding XOR-swizzled smem -> 2 blocks/SM, 0 spills):
//   unpacks 8 packed bytes + 1 E4M3 scale -> 16 exact `__half`s via native
//   `__hmul2`, loads fragments via `ldmatrix.x4` (`no .trans` needed!), and
//   runs full-rate 1-MMA `mma.m16n8k8.row.col.f32.f16.f16.f32`!
// ============================================================================
constexpr int kTcBM = 128;
constexpr int kTcBN = 128;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
constexpr int kTcBK = 32;

__device__ __forceinline__ uint32_t decode_fp4_byte_scaled_h2(uint8_t byte_val, half2 scale_h2) {
    // High nibble -> even element (low half); low nibble -> odd element (high half)
    const uint32_t lo16 = decode_fp4_fp16_bits((byte_val >> 4) & 0x0fu);
    const uint32_t hi16 = decode_fp4_fp16_bits(byte_val & 0x0fu);
    const uint32_t raw = lo16 | (hi16 << 16);
    half2 pair_h2;
    memcpy(&pair_h2, &raw, sizeof(uint32_t));
    const half2 prod = __hmul2(pair_h2, scale_h2);
    uint32_t out_u32;
    memcpy(&out_u32, &prod, sizeof(uint32_t));
    return out_u32;
}

__device__ __forceinline__ void unpack_nvfp4_block16_to_h16(uint2 raw8,
                                                            uint8_t scale_b,
                                                            uint4& out0,
                                                            uint4& out1) {
    const uint16_t sc16 = decode_e4m3_fp16_bits(scale_b);
    const uint32_t sc32 = static_cast<uint32_t>(sc16) | (static_cast<uint32_t>(sc16) << 16);
    half2 sc_h2;
    memcpy(&sc_h2, &sc32, sizeof(uint32_t));

    out0.x = decode_fp4_byte_scaled_h2(static_cast<uint8_t>(raw8.x & 0xffu), sc_h2);
    out0.y = decode_fp4_byte_scaled_h2(static_cast<uint8_t>((raw8.x >> 8) & 0xffu), sc_h2);
    out0.z = decode_fp4_byte_scaled_h2(static_cast<uint8_t>((raw8.x >> 16) & 0xffu), sc_h2);
    out0.w = decode_fp4_byte_scaled_h2(static_cast<uint8_t>((raw8.x >> 24) & 0xffu), sc_h2);

    out1.x = decode_fp4_byte_scaled_h2(static_cast<uint8_t>(raw8.y & 0xffu), sc_h2);
    out1.y = decode_fp4_byte_scaled_h2(static_cast<uint8_t>((raw8.y >> 8) & 0xffu), sc_h2);
    out1.z = decode_fp4_byte_scaled_h2(static_cast<uint8_t>((raw8.y >> 16) & 0xffu), sc_h2);
    out1.w = decode_fp4_byte_scaled_h2(static_cast<uint8_t>((raw8.y >> 24) & 0xffu), sc_h2);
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

__global__ __launch_bounds__(256) void nvfp4_gemm_tc_sm75_kernel(
    const uint8_t* __restrict__ x_q,
    const uint8_t* __restrict__ x_scales,
    const uint8_t* __restrict__ w_q,
    const uint8_t* __restrict__ w_scales,
    float alpha,
    __half* __restrict__ y,
    int M,
    int N,
    int K,
    int grid_m,
    int grid_n,
    bool aligned_x8,
    bool aligned_w8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    // 2 stages * (128 * 4 * 16B + 128 * 4 * 16B) = 32,768 B (32.0 KiB) -> 2 blocks/SM!
    __shared__ __align__(16) uint4 sA[2][kTcBM][4];
    __shared__ __align__(16) uint4 sB[2][kTcBN][4];

    int bm = 0, bn = 0;
    decode_swizzled_tile(static_cast<int>(blockIdx.x), grid_m, grid_n, bm, bn);
    const int block_m = bm * kTcBM;
    const int block_n = bn * kTcBN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = (warp_id >> 1) * 32;  // 0, 32, 64, 96
    const int warp_n = (warp_id & 1) * 64;   // 0, 64

    // 256 threads load 128 rows x 2 NVFP4 blocks of A and 128 rows x 2 NVFP4 blocks of B!
    const int ld_r = tid >> 1;               // 0..127
    const int ld_g16 = tid & 1;              // 0 (k=0..15) or 1 (k=16..31)
    const int swz0 = (ld_g16 * 2 + 0) ^ ((ld_r >> 1) & 3);
    const int swz1 = (ld_g16 * 2 + 1) ^ ((ld_r >> 1) & 3);

    const int k_bytes = K >> 1;
    const int k_blocks = K >> 4;
    const int num_k_tiles = (K + kTcBK - 1) / kTcBK;

    float acc[2][8][4] = {};

    // Prologue: load tile 0 into stage 0
    {
        const int byte_col = ld_g16 * 8;
        const int sc_col = ld_g16;
        const uint2 qa = load_nvfp4_block8(x_q, M, k_bytes, block_m + ld_r, byte_col, aligned_x8);
        const uint2 qb = load_nvfp4_block8(w_q, N, k_bytes, block_n + ld_r, byte_col, aligned_w8);
        const uint8_t sa = (block_m + ld_r < M && sc_col < k_blocks)
                               ? __ldg(&x_scales[static_cast<size_t>(block_m + ld_r) * k_blocks + sc_col])
                               : 0u;
        const uint8_t sb = (block_n + ld_r < N && sc_col < k_blocks)
                               ? __ldg(&w_scales[static_cast<size_t>(block_n + ld_r) * k_blocks + sc_col])
                               : 0u;
        unpack_nvfp4_block16_to_h16(qa, sa, sA[0][ld_r][swz0], sA[0][ld_r][swz1]);
        unpack_nvfp4_block16_to_h16(qb, sb, sB[0][ld_r][swz0], sB[0][ld_r][swz1]);
    }
    __syncthreads();

    const int a_row_lane = warp_m + lane;
    const int b_row0_lane = warp_n + lane;
    const int b_row1_lane = warp_n + 32 + lane;

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (kt + 1 < num_k_tiles);

        uint2 preAq = make_uint2(0u, 0u), preBq = make_uint2(0u, 0u);
        uint32_t preSc = 0u;
        if (has_next) {
            const int next_byte_col = (kt + 1) * 16 + ld_g16 * 8;
            const int next_sc_col = (kt + 1) * 2 + ld_g16;
            preAq = load_nvfp4_block8(x_q, M, k_bytes, block_m + ld_r, next_byte_col, aligned_x8);
            preBq = load_nvfp4_block8(w_q, N, k_bytes, block_n + ld_r, next_byte_col, aligned_w8);
            const uint32_t sa =
                (block_m + ld_r < M && next_sc_col < k_blocks)
                    ? __ldg(&x_scales[static_cast<size_t>(block_m + ld_r) * k_blocks + next_sc_col])
                    : 0u;
            const uint32_t sb =
                (block_n + ld_r < N && next_sc_col < k_blocks)
                    ? __ldg(&w_scales[static_cast<size_t>(block_n + ld_r) * k_blocks + next_sc_col])
                    : 0u;
            preSc = sa | (sb << 8);
        }

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int swz_a = ks ^ ((a_row_lane >> 1) & 3);
            const int swz_b0 = ks ^ ((b_row0_lane >> 1) & 3);
            const int swz_b1 = ks ^ ((b_row1_lane >> 1) & 3);

            uint32_t frag_a[2][2];
            uint32_t frag_b[8];
            ldmatrix_x4(frag_a[0][0], frag_a[0][1], frag_a[1][0], frag_a[1][1],
                        &sA[cur][a_row_lane][swz_a]);
            ldmatrix_x4(frag_b[0], frag_b[1], frag_b[2], frag_b[3],
                        &sB[cur][b_row0_lane][swz_b0]);
            ldmatrix_x4(frag_b[4], frag_b[5], frag_b[6], frag_b[7],
                        &sB[cur][b_row1_lane][swz_b1]);

            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    mma_m16n8k8_acc(acc[i][j], frag_a[i][0], frag_a[i][1], frag_b[j]);
                }
            }
        }

        if (has_next) {
            unpack_nvfp4_block16_to_h16(preAq, static_cast<uint8_t>(preSc & 0xffu),
                                        sA[nxt][ld_r][swz0], sA[nxt][ld_r][swz1]);
            unpack_nvfp4_block16_to_h16(preBq, static_cast<uint8_t>((preSc >> 8) & 0xffu),
                                        sB[nxt][ld_r][swz0], sB[nxt][ld_r][swz1]);
            __syncthreads();
        }
    }

    const int gid = lane >> 2;
    const int tid_g = lane & 3;
    const bool vec2_out = ((N & 1) == 0) && ((reinterpret_cast<uintptr_t>(y) & 3u) == 0u);

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int gr0 = block_m + warp_m + i * 16 + gid;
        const int gr1 = gr0 + 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int gc = block_n + warp_n + j * 8 + tid_g * 2;
            const float v00 = alpha * acc[i][j][0];
            const float v01 = alpha * acc[i][j][1];
            const float v10 = alpha * acc[i][j][2];
            const float v11 = alpha * acc[i][j][3];
            if (gr0 < M) {
                __half* row0 = y + static_cast<size_t>(gr0) * static_cast<size_t>(N);
                if (vec2_out && (gc + 1 < N)) {
                    *reinterpret_cast<half2*>(&row0[gc]) = __floats2half2_rn(v00, v01);
                } else {
                    if (gc < N) row0[gc] = __float2half_rn(v00);
                    if (gc + 1 < N) row0[gc + 1] = __float2half_rn(v01);
                }
            }
            if (gr1 < M) {
                __half* row1 = y + static_cast<size_t>(gr1) * static_cast<size_t>(N);
                if (vec2_out && (gc + 1 < N)) {
                    *reinterpret_cast<half2*>(&row1[gc]) = __floats2half2_rn(v10, v11);
                } else {
                    if (gc < N) row1[gc] = __float2half_rn(v10);
                    if (gc + 1 < N) row1[gc + 1] = __float2half_rn(v11);
                }
            }
        }
    }
#else
    (void)x_q; (void)x_scales; (void)w_q; (void)w_scales; (void)alpha; (void)y;
    (void)M; (void)N; (void)K; (void)grid_m; (void)grid_n; (void)aligned_x8; (void)aligned_w8;
#endif
}

// ============================================================================
// Path B (Default-Arch `compute_52` PTX Auto-Dispatched SIMT Path):
// Double-Buffered `128 x 128 x 16` Register-Tiled `8 x 8` FP32 SGEMM!
// Every `BK = 16` step is EXACTLY ONE NVFP4 block (`8` bytes = `uint2` + `1`
// E4M3 scale byte!), loaded by `tid < 128` for A and `tid >= 128` for B!
// ============================================================================
constexpr int kSimtBM = 128;
constexpr int kSimtBN = 128;
constexpr int kSimtBK = 16;

__device__ __forceinline__ void unpack_nvfp4_simt_col(float (&smem)[kSimtBK][kSimtBM + 4],
                                                      int r_loc,
                                                      uint2 raw8,
                                                      uint8_t scale_b) {
    const float sc = decode_e4m3_f32(scale_b);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint8_t b_lo = static_cast<uint8_t>((raw8.x >> (i * 8)) & 0xffu);
        const uint8_t b_hi = static_cast<uint8_t>((raw8.y >> (i * 8)) & 0xffu);
        smem[i * 2 + 0][r_loc] = decode_fp4_f32((b_lo >> 4) & 0x0fu) * sc;
        smem[i * 2 + 1][r_loc] = decode_fp4_f32(b_lo & 0x0fu) * sc;
        smem[8 + i * 2 + 0][r_loc] = decode_fp4_f32((b_hi >> 4) & 0x0fu) * sc;
        smem[8 + i * 2 + 1][r_loc] = decode_fp4_f32(b_hi & 0x0fu) * sc;
    }
}

__global__ __launch_bounds__(256) void nvfp4_gemm_simt_pipelined_kernel(
    const uint8_t* __restrict__ x_q,
    const uint8_t* __restrict__ x_scales,
    const uint8_t* __restrict__ w_q,
    const uint8_t* __restrict__ w_scales,
    float alpha,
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

    // tid < 128 loads 1 row of A (8 bytes + 1 scale); tid >= 128 loads 1 row of B!
    const bool is_b = (tid >= 128);
    const int ld_r = tid & 127;
    const int glob_r = (is_b ? block_n : block_m) + ld_r;
    const int max_r = is_b ? N : M;
    const uint8_t* __restrict__ q_ptr = is_b ? w_q : x_q;
    const uint8_t* __restrict__ s_ptr = is_b ? w_scales : x_scales;
    const bool aligned8 = is_b ? aligned_w8 : aligned_x8;

    const int k_bytes = K >> 1;
    const int k_blocks = K >> 4;
    const int num_k_tiles = k_blocks;  // K % 16 == 0 exact!

    float c00[4][4] = {}, c01[4][4] = {}, c10[4][4] = {}, c11[4][4] = {};

    // Prologue
    {
        const uint2 qv = load_nvfp4_block8(q_ptr, max_r, k_bytes, glob_r, 0, aligned8);
        const uint8_t sv =
            (glob_r < max_r) ? __ldg(&s_ptr[static_cast<size_t>(glob_r) * k_blocks]) : 0u;
        if (is_b) {
            unpack_nvfp4_simt_col(sB[0], ld_r, qv, sv);
        } else {
            unpack_nvfp4_simt_col(sA[0], ld_r, qv, sv);
        }
    }
    __syncthreads();

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (kt + 1 < num_k_tiles);

        uint2 pre_q = make_uint2(0u, 0u);
        uint8_t pre_s = 0u;
        if (has_next) {
            const int nb = kt + 1;
            pre_q = load_nvfp4_block8(q_ptr, max_r, k_bytes, glob_r, nb * 8, aligned8);
            pre_s = (glob_r < max_r) ? __ldg(&s_ptr[static_cast<size_t>(glob_r) * k_blocks + nb]) : 0u;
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
            if (is_b) {
                unpack_nvfp4_simt_col(sB[nxt], ld_r, pre_q, pre_s);
            } else {
                unpack_nvfp4_simt_col(sA[nxt], ld_r, pre_q, pre_s);
            }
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
                    const half2 h0 = __floats2half2_rn(alpha * s0[i][0], alpha * s0[i][1]);
                    const half2 h1 = __floats2half2_rn(alpha * s0[i][2], alpha * s0[i][3]);
                    uint2 packed;
                    memcpy(&packed.x, &h0, 4);
                    memcpy(&packed.y, &h1, 4);
                    *reinterpret_cast<uint2*>(&row_out[col0]) = packed;
                } else {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (col0 + j < N) row_out[col0 + j] = __float2half_rn(alpha * s0[i][j]);
                    }
                }
                if (vec4_out && (col1 + 4 <= N)) {
                    const half2 h0 = __floats2half2_rn(alpha * s1[i][0], alpha * s1[i][1]);
                    const half2 h1 = __floats2half2_rn(alpha * s1[i][2], alpha * s1[i][3]);
                    uint2 packed;
                    memcpy(&packed.x, &h0, 4);
                    memcpy(&packed.y, &h1, 4);
                    *reinterpret_cast<uint2*>(&row_out[col1]) = packed;
                } else {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (col1 + j < N) row_out[col1 + j] = __float2half_rn(alpha * s1[i][j]);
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
extern "C" void solve(const uint8_t* x_q, const uint8_t* x_scales, const uint8_t* w_q,
                      const uint8_t* w_scales, float alpha, __half* y, int M, int N, int K) {
    if (M <= 0 || N <= 0 || K <= 0) {
        return;
    }

    static int s_use_tc = -1;
    if (s_use_tc < 0) {
        cudaFuncAttributes attr{};
        if (cudaFuncGetAttributes(&attr, nvfp4_gemm_tc_sm75_kernel) == cudaSuccess &&
            attr.ptxVersion >= 75 && attr.binaryVersion >= 75) {
            s_use_tc = 1;
        } else {
            s_use_tc = 0;
        }
    }

    // K % 16 == 0 => row byte stride K/2 is always a multiple of 8 bytes!
    const bool aligned_x8 = is_aligned_8b(x_q);
    const bool aligned_w8 = is_aligned_8b(w_q);

    if (s_use_tc == 1) {
        const int grid_m = (M + kTcBM - 1) / kTcBM;
        const int grid_n = (N + kTcBN - 1) / kTcBN;
        nvfp4_gemm_tc_sm75_kernel<<<static_cast<unsigned int>(grid_m * grid_n), 256>>>(
            x_q, x_scales, w_q, w_scales, alpha, y, M, N, K, grid_m, grid_n, aligned_x8, aligned_w8);
    } else {
        const int grid_m = (M + kSimtBM - 1) / kSimtBM;
        const int grid_n = (N + kSimtBN - 1) / kSimtBN;
        nvfp4_gemm_simt_pipelined_kernel<<<static_cast<unsigned int>(grid_m * grid_n), 256>>>(
            x_q, x_scales, w_q, w_scales, alpha, y, M, N, K, grid_m, grid_n, aligned_x8, aligned_w8);
    }
}
