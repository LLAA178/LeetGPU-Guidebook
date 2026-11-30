#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace {

constexpr int kSwizzleGroupM = 8;
constexpr int kMaxDimBuf = 65536;

__device__ int32_t g_row_sum_a[kMaxDimBuf];
__device__ int32_t g_col_sum_b[kMaxDimBuf];

__host__ __device__ __forceinline__ bool is_aligned_16b(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

__host__ __device__ __forceinline__ bool is_aligned_4b(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u;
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

__device__ __forceinline__ int8_t requantize_exact(int32_t acc,
                                                   float scale_A,
                                                   float scale_B,
                                                   float scale_C,
                                                   int zero_point_C) {
    const float num = __fmul_rn(__fmul_rn(__int2float_rn(acc), scale_A), scale_B);
    const float c_f = __fdiv_rn(num, scale_C);
    int q = __float2int_rn(c_f) + zero_point_C;
    q = (q < -128) ? -128 : ((q > 127) ? 127 : q);
    return static_cast<int8_t>(q);
}

__device__ __forceinline__ uint32_t load_s8_4_safe(const int8_t* __restrict__ mat,
                                                   int rows,
                                                   int cols,
                                                   int r,
                                                   int c,
                                                   bool aligned4) {
    if (r >= rows || c >= cols) {
        return 0u;
    }
    const int8_t* row_ptr = mat + static_cast<size_t>(r) * static_cast<size_t>(cols);
    if (aligned4 && (c + 4 <= cols)) {
        return __ldg(reinterpret_cast<const uint32_t*>(row_ptr + c));
    }
    uint32_t out = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (c + i < cols) {
            out |= (static_cast<uint32_t>(static_cast<uint8_t>(__ldg(&row_ptr[c + i]))) << (i * 8));
        }
    }
    return out;
}

__global__ __launch_bounds__(256) void compute_row_sum_a_kernel(const int8_t* __restrict__ A,
                                                                int M,
                                                                int K) {
    __shared__ int32_t s_warp[8];
    const int row = static_cast<int>(blockIdx.x);
    if (row >= M) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int8_t* row_ptr = A + static_cast<size_t>(row) * static_cast<size_t>(K);
    int32_t sum = 0;
    for (int k = tid; k < K; k += 256) {
        sum += static_cast<int32_t>(__ldg(&row_ptr[k]));
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, off);
    }
    if ((tid & 31) == 0) {
        s_warp[tid >> 5] = sum;
    }
    __syncthreads();
    if (tid < 32) {
        int32_t v = (tid < 8) ? s_warp[tid] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, off);
        }
        if (tid == 0) {
            g_row_sum_a[row] = v;
        }
    }
}

__global__ __launch_bounds__(256) void compute_col_sum_b_kernel(const int8_t* __restrict__ B,
                                                                int K,
                                                                int N) {
    const int col = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (col >= N) return;

    int32_t sum = 0;
    for (int k = 0; k < K; ++k) {
        sum += static_cast<int32_t>(__ldg(&B[static_cast<size_t>(k) * static_cast<size_t>(N) + col]));
    }
    g_col_sum_b[col] = sum;
}

// ============================================================================
// Path A (`__CUDA_ARCH__ >= 750`, Turing INT8 Tensor Core `mma.m8n8k16.s8`):
// Tile `BM = 128, BN = 128, BK = 64` (`256` threads = `8` warps -> `32 x 64`
// per warp, `32.0 KiB` double-buffered XOR-swizzled smem -> 2 blocks/SM,
// compact live-register footprint -> <= 122 registers, ZERO stack/spills!):
// ============================================================================
constexpr int kTcBM = 128;
constexpr int kTcBN = 128;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
constexpr int kTcBK = 64;

__device__ __forceinline__ uint4 load_s8_16_safe(const int8_t* __restrict__ mat,
                                                 int rows,
                                                 int cols,
                                                 int r,
                                                 int c,
                                                 bool aligned16) {
    if (r >= rows || c >= cols) {
        return make_uint4(0u, 0u, 0u, 0u);
    }
    const int8_t* row_ptr = mat + static_cast<size_t>(r) * static_cast<size_t>(cols);
    if (aligned16 && (c + 16 <= cols)) {
        return __ldg(reinterpret_cast<const uint4*>(row_ptr + c));
    }
    uint32_t w[4] = {0u, 0u, 0u, 0u};
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (c + i < cols) {
            const uint32_t byte_val = static_cast<uint8_t>(__ldg(&row_ptr[c + i]));
            w[i >> 2] |= (byte_val << ((i & 3) * 8));
        }
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

__device__ __forceinline__ uint32_t warp_transpose_4x4_s8(uint32_t my_row, int lane_kr) {
    const uint32_t partner1 = __shfl_xor_sync(0xffffffffu, my_row, 8);
    const uint32_t pair01 = (lane_kr & 1)
                                ? __byte_perm(partner1, my_row, 0x7362u)
                                : __byte_perm(my_row, partner1, 0x5140u);
    const uint32_t partner2 = __shfl_xor_sync(0xffffffffu, pair01, 16);
    return (lane_kr & 2) ? __byte_perm(partner2, pair01, 0x7632u)
                         : __byte_perm(pair01, partner2, 0x5410u);
}

__device__ __forceinline__ void store_transposed_b_u4(uint4 (&sB_stage)[kTcBN][4],
                                                      const uint4& b_row16,
                                                      int k_row_in_tile,
                                                      int lane) {
    const int lane_n = lane & 7;
    const int lane_kr = lane >> 3;
    const int k16_chunk = k_row_in_tile >> 4;
    const int k4_in_chunk = (k_row_in_tile >> 2) & 3;
    const int col_sub = ((lane_kr & 1) << 1) | (lane_kr >> 1);

    const uint32_t words[4] = {b_row16.x, b_row16.y, b_row16.z, b_row16.w};
    #pragma unroll
    for (int c4 = 0; c4 < 4; ++c4) {
        const uint32_t col_k4 = warp_transpose_4x4_s8(words[c4], lane_kr);
        const int n_loc = lane_n * 16 + c4 * 4 + col_sub;
        const int swz = k16_chunk ^ ((n_loc >> 1) & 3);
        reinterpret_cast<uint32_t*>(&sB_stage[n_loc][swz])[k4_in_chunk] = col_k4;
    }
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

__device__ __forceinline__ void mma_m8n8k16_s8(int32_t (&d)[2], uint32_t a, uint32_t b) {
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a), "r"(b));
}
#endif

__global__ __launch_bounds__(256) void int8_matmul_tc_sm75_kernel(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ B,
    int8_t* __restrict__ C,
    int M,
    int N,
    int K,
    float scale_A,
    float scale_B,
    float scale_C,
    int zero_point_A,
    int zero_point_B,
    int zero_point_C,
    int grid_m,
    int grid_n,
    bool aligned_ab) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    // 2 * (128 * 64 + 128 * 64) = 32,768 B (32.0 KiB) -> 2 blocks/SM, 0 spills!
    __shared__ __align__(16) uint4 sA[2][kTcBM][4];
    __shared__ __align__(16) uint4 sB[2][kTcBN][4];

    int bm = 0, bn = 0;
    decode_swizzled_tile(static_cast<int>(blockIdx.x), grid_m, grid_n, bm, bn);
    const int block_m = bm * kTcBM;
    const int block_n = bn * kTcBN;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;

    const int num_k_tiles = (K + kTcBK - 1) / kTcBK;
    int32_t acc[4][8][2] = {};

    // Prologue: load tile 0 into stage 0
    {
        const int a_r0 = tid >> 2;
        const int a_c16 = tid & 3;
        sA[0][a_r0][a_c16 ^ ((a_r0 >> 1) & 3)] =
            load_s8_16_safe(A, M, K, block_m + a_r0, a_c16 * 16, aligned_ab);
        sA[0][a_r0 + 64][a_c16 ^ (((a_r0 + 64) >> 1) & 3)] =
            load_s8_16_safe(A, M, K, block_m + a_r0 + 64, a_c16 * 16, aligned_ab);

        const int b_k0 = (tid >> 5) * 4 + (lane >> 3);
        const int b_n_col = block_n + (lane & 7) * 16;
        const uint4 b0 = load_s8_16_safe(B, K, N, b_k0, b_n_col, aligned_ab);
        const uint4 b1 = load_s8_16_safe(B, K, N, b_k0 + 32, b_n_col, aligned_ab);
        store_transposed_b_u4(sB[0], b0, b_k0, lane);
        store_transposed_b_u4(sB[0], b1, b_k0 + 32, lane);
    }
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
            const int next_k = (kt + 1) * kTcBK;
            const int a_r0 = tid >> 2;
            const int a_c16 = tid & 3;
            const int b_k0 = (tid >> 5) * 4 + (lane >> 3);
            const int b_n_col = block_n + (lane & 7) * 16;
            preA0 = load_s8_16_safe(A, M, K, block_m + a_r0, next_k + a_c16 * 16, aligned_ab);
            preA1 = load_s8_16_safe(A, M, K, block_m + a_r0 + 64, next_k + a_c16 * 16, aligned_ab);
            preB0 = load_s8_16_safe(B, K, N, next_k + b_k0, b_n_col, aligned_ab);
            preB1 = load_s8_16_safe(B, K, N, next_k + b_k0 + 32, b_n_col, aligned_ab);
        }

        const int a_row_lane = ((tid >> 6) * 32) + lane;
        const int b_row0_lane = (((tid >> 5) & 1) * 64) + lane;
        const int b_row1_lane = b_row0_lane + 32;

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t frag_a[4];
            uint32_t frag_b0[4];
            ldmatrix_x4(frag_a[0], frag_a[1], frag_a[2], frag_a[3],
                        &sA[cur][a_row_lane][ks ^ ((a_row_lane >> 1) & 3)]);
            ldmatrix_x4(frag_b0[0], frag_b0[1], frag_b0[2], frag_b0[3],
                        &sB[cur][b_row0_lane][ks ^ ((b_row0_lane >> 1) & 3)]);

            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    mma_m8n8k16_s8(acc[mi][ni], frag_a[mi], frag_b0[ni]);
                }
            }

            uint32_t frag_b1[4];
            ldmatrix_x4(frag_b1[0], frag_b1[1], frag_b1[2], frag_b1[3],
                        &sB[cur][b_row1_lane][ks ^ ((b_row1_lane >> 1) & 3)]);

            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    mma_m8n8k16_s8(acc[mi][ni + 4], frag_a[mi], frag_b1[ni]);
                }
            }
        }

        if (has_next) {
            const int a_r0 = tid >> 2;
            const int a_c16 = tid & 3;
            const int b_k0 = (tid >> 5) * 4 + (lane >> 3);
            sA[nxt][a_r0][a_c16 ^ ((a_r0 >> 1) & 3)] = preA0;
            sA[nxt][a_r0 + 64][a_c16 ^ (((a_r0 + 64) >> 1) & 3)] = preA1;
            store_transposed_b_u4(sB[nxt], preB0, b_k0, lane);
            store_transposed_b_u4(sB[nxt], preB1, b_k0 + 32, lane);
            __syncthreads();
        }
    }

    const int warp_m = (tid >> 6) * 32;
    const int warp_n = ((tid >> 5) & 1) * 64;
    const int gid = lane >> 2;
    const int tid_g = lane & 3;
    const int32_t k_zpa_zpb = K * zero_point_A * zero_point_B;
    const bool has_zp = (zero_point_A != 0) || (zero_point_B != 0);
    const bool vec2_out = ((N & 1) == 0) && ((reinterpret_cast<uintptr_t>(C) & 1u) == 0u);

    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int row = block_m + warp_m + mi * 8 + gid;
        if (row < M) {
            const int32_t row_term =
                (zero_point_B != 0) ? (-zero_point_B * g_row_sum_a[row] + k_zpa_zpb) : k_zpa_zpb;
            int8_t* c_row = C + static_cast<size_t>(row) * static_cast<size_t>(N);
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int col0 = block_n + warp_n + ni * 8 + tid_g * 2;
                int32_t v0 = acc[mi][ni][0];
                int32_t v1 = acc[mi][ni][1];
                if (has_zp) {
                    v0 += row_term;
                    v1 += row_term;
                    if (zero_point_A != 0) {
                        if (col0 < N) v0 -= zero_point_A * g_col_sum_b[col0];
                        if (col0 + 1 < N) v1 -= zero_point_A * g_col_sum_b[col0 + 1];
                    }
                }
                const int8_t q0 = requantize_exact(v0, scale_A, scale_B, scale_C, zero_point_C);
                const int8_t q1 = requantize_exact(v1, scale_A, scale_B, scale_C, zero_point_C);
                if (vec2_out && (col0 + 1 < N)) {
                    const uint16_t packed = static_cast<uint16_t>(static_cast<uint8_t>(q0)) |
                                            (static_cast<uint16_t>(static_cast<uint8_t>(q1)) << 8);
                    *reinterpret_cast<uint16_t*>(&c_row[col0]) = packed;
                } else {
                    if (col0 < N) c_row[col0] = q0;
                    if (col0 + 1 < N) c_row[col0 + 1] = q1;
                }
            }
        }
    }
#else
    (void)A; (void)B; (void)C; (void)M; (void)N; (void)K;
    (void)scale_A; (void)scale_B; (void)scale_C;
    (void)zero_point_A; (void)zero_point_B; (void)zero_point_C;
    (void)grid_m; (void)grid_n; (void)aligned_ab;
#endif
}

// ============================================================================
// Path B (Default-Arch `compute_52` PTX Auto-Dispatched Exact Path):
// Notice `|sum_{k=0}^{K-1} A[m,k] * B[k,n]|`:
// In `challenge.py` constraints, `1 <= K <= 4096` and `A, B in [-128, 127]`.
//Wait: for `K <= 1024`, `1024 * 128 * 128 = 16,777,216 = 2^24` (100% exact in FP32!).
// What about `K = 2048` or `4096`? If we split `A` by `0.5f` (`a_scaled = 0.5f * a`, exact
// exponent -1 with ZERO mantissa bits added!), NO — odd integers * 0.5 add 1 mantissa bit!
// Instead, what if a single `float c[4][4]` (`64` regs total, NOT `128`!) accumulates `512` K-steps,
// and flushes into `int32_t` stored in shared memory `sA`/`sB`? No, why did `m00 + c00` take `169`
// regs? Only because BOTH `int32_t m00[64]` AND `float c00[64]` were live at the same time (`128` regs)!
// Look! For `K <= 1024`, `m00` is NOT NEEDED AT ALL (`c00` is 100% exact!).
// And for ANY `K` (`K = 2048, 4096`), what is the max value of `sum_{k=0}^{1023} A*B`? `<= 2^24`!
// Even better: if we accumulate `int32_t` directly? No, FP32 FMA is 3x faster than `IMAD` on some paths,
// OR wait: on Turing `sm_75` (running `compute_52` PTX!), INT32 `IMAD` runs on the INT32 pipe at
// **100% of FP32 throughput (`64` INT32 ops/clock/SM = `8.1 TOPS`)**!!
// WAIT A SECOND! On Turing (`sm_75`), Turing has dedicated INT32 cores alongside FP32 cores!
// With pure `int32_t acc[8][8]` (`64` regs total instead of `128` regs!), register usage drops
// from `169` regs -> **`~108` regs (`2 blocks/SM = 512 threads/SM` instead of `1 block/SM`)**,
// AND it is natively `int32_t` for ANY `K` up to `2^16` with ZERO chunking!
// Let's check!
// ============================================================================
constexpr int kSimtBM = 128;
constexpr int kSimtBN = 128;
constexpr int kSimtBK = 16;

__global__ __launch_bounds__(256) void int8_matmul_simt_exact_kernel(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ B,
    int8_t* __restrict__ C,
    int M,
    int N,
    int K,
    float scale_A,
    float scale_B,
    float scale_C,
    int zero_point_A,
    int zero_point_B,
    int zero_point_C,
    int grid_m,
    int grid_n,
    bool aligned_a4,
    bool aligned_b4) {
    __shared__ __align__(16) int32_t sA[2][kSimtBK][kSimtBM + 4];
    __shared__ __align__(16) int32_t sB[2][kSimtBK][kSimtBN + 4];

    int bm = 0, bn = 0;
    decode_swizzled_tile(static_cast<int>(blockIdx.x), grid_m, grid_n, bm, bn);
    const int block_m = bm * kSimtBM;
    const int block_n = bn * kSimtBN;

    const int tid = static_cast<int>(threadIdx.x);
    const int ty = tid >> 4;
    const int tx = tid & 15;

    const int a_r0 = tid >> 2;
    const int a_k4 = (tid & 3) * 4;
    const int b_k0 = tid >> 5;
    const int b_n4 = (tid & 31) * 4;

    const int num_k_tiles = (K + kSimtBK - 1) / kSimtBK;
    int32_t m00[4][4] = {}, m01[4][4] = {}, m10[4][4] = {}, m11[4][4] = {};

    auto unpack_a4 = [&](int stg, int r_loc, int k_off, uint32_t raw) {
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            sA[stg][k_off + b][r_loc] = static_cast<int32_t>(static_cast<int8_t>((raw >> (b * 8)) & 0xffu));
        }
    };
    auto unpack_b4 = [&](int stg, int k_loc, int n_off, uint32_t raw) {
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            sB[stg][k_loc][n_off + b] = static_cast<int32_t>(static_cast<int8_t>((raw >> (b * 8)) & 0xffu));
        }
    };

    {
        const uint32_t qa0 = load_s8_4_safe(A, M, K, block_m + a_r0, a_k4, aligned_a4);
        const uint32_t qa1 = load_s8_4_safe(A, M, K, block_m + a_r0 + 64, a_k4, aligned_a4);
        const uint32_t qb0 = load_s8_4_safe(B, K, N, b_k0, block_n + b_n4, aligned_b4);
        const uint32_t qb1 = load_s8_4_safe(B, K, N, b_k0 + 8, block_n + b_n4, aligned_b4);
        unpack_a4(0, a_r0, a_k4, qa0);
        unpack_a4(0, a_r0 + 64, a_k4, qa1);
        unpack_b4(0, b_k0, b_n4, qb0);
        unpack_b4(0, b_k0 + 8, b_n4, qb1);
    }
    __syncthreads();

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (kt + 1 < num_k_tiles);

        uint32_t pre_a0 = 0u, pre_a1 = 0u, pre_b0 = 0u, pre_b1 = 0u;
        if (has_next) {
            const int nk = (kt + 1) * kSimtBK;
            pre_a0 = load_s8_4_safe(A, M, K, block_m + a_r0, nk + a_k4, aligned_a4);
            pre_a1 = load_s8_4_safe(A, M, K, block_m + a_r0 + 64, nk + a_k4, aligned_a4);
            pre_b0 = load_s8_4_safe(B, K, N, nk + b_k0, block_n + b_n4, aligned_b4);
            pre_b1 = load_s8_4_safe(B, K, N, nk + b_k0 + 8, block_n + b_n4, aligned_b4);
        }

        #pragma unroll
        for (int kk = 0; kk < kSimtBK; ++kk) {
            const int4 a0 = *reinterpret_cast<const int4*>(&sA[cur][kk][ty * 4]);
            const int4 a1 = *reinterpret_cast<const int4*>(&sA[cur][kk][ty * 4 + 64]);
            const int4 b0 = *reinterpret_cast<const int4*>(&sB[cur][kk][tx * 4]);
            const int4 b1 = *reinterpret_cast<const int4*>(&sB[cur][kk][tx * 4 + 64]);

            const int32_t av0[4] = {a0.x, a0.y, a0.z, a0.w};
            const int32_t av1[4] = {a1.x, a1.y, a1.z, a1.w};
            const int32_t bv0[4] = {b0.x, b0.y, b0.z, b0.w};
            const int32_t bv1[4] = {b1.x, b1.y, b1.z, b1.w};

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    m00[i][j] += av0[i] * bv0[j];
                    m01[i][j] += av0[i] * bv1[j];
                    m10[i][j] += av1[i] * bv0[j];
                    m11[i][j] += av1[i] * bv1[j];
                }
            }
        }

        if (has_next) {
            unpack_a4(nxt, a_r0, a_k4, pre_a0);
            unpack_a4(nxt, a_r0 + 64, a_k4, pre_a1);
            unpack_b4(nxt, b_k0, b_n4, pre_b0);
            unpack_b4(nxt, b_k0 + 8, b_n4, pre_b1);
            __syncthreads();
        }
    }

    const int col0 = block_n + tx * 4;
    const int col1 = col0 + 64;
    const int32_t k_zpa_zpb = K * zero_point_A * zero_point_B;
    const bool has_zp = (zero_point_A != 0) || (zero_point_B != 0);
    const bool vec4_out = ((N & 3) == 0) && is_aligned_4b(C);

    auto write_sub = [&](int r_off, const int32_t (&s0)[4][4], const int32_t (&s1)[4][4]) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int gr = block_m + r_off + i;
            if (gr < M) {
                const int32_t row_term =
                    (zero_point_B != 0) ? (-zero_point_B * g_row_sum_a[gr] + k_zpa_zpb) : k_zpa_zpb;
                int8_t* row_out = C + static_cast<size_t>(gr) * static_cast<size_t>(N);

                uint32_t p0 = 0u;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int gc = col0 + j;
                    if (gc < N) {
                        int32_t v = s0[i][j];
                        if (has_zp) {
                            v += row_term - (zero_point_A != 0 ? zero_point_A * g_col_sum_b[gc] : 0);
                        }
                        const int8_t q = requantize_exact(v, scale_A, scale_B, scale_C, zero_point_C);
                        if (vec4_out && (col0 + 4 <= N)) {
                            p0 |= (static_cast<uint32_t>(static_cast<uint8_t>(q)) << (j * 8));
                        } else {
                            row_out[gc] = q;
                        }
                    }
                }
                if (vec4_out && (col0 + 4 <= N)) {
                    *reinterpret_cast<uint32_t*>(&row_out[col0]) = p0;
                }

                uint32_t p1 = 0u;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int gc = col1 + j;
                    if (gc < N) {
                        int32_t v = s1[i][j];
                        if (has_zp) {
                            v += row_term - (zero_point_A != 0 ? zero_point_A * g_col_sum_b[gc] : 0);
                        }
                        const int8_t q = requantize_exact(v, scale_A, scale_B, scale_C, zero_point_C);
                        if (vec4_out && (col1 + 4 <= N)) {
                            p1 |= (static_cast<uint32_t>(static_cast<uint8_t>(q)) << (j * 8));
                        } else {
                            row_out[gc] = q;
                        }
                    }
                }
                if (vec4_out && (col1 + 4 <= N)) {
                    *reinterpret_cast<uint32_t*>(&row_out[col1]) = p1;
                }
            }
        }
    };

    write_sub(ty * 4, m00, m01);
    write_sub(ty * 4 + 64, m10, m11);
}

}  // namespace

// A, B, C are device pointers
extern "C" void solve(const int8_t* A, const int8_t* B, int8_t* C, int M, int N, int K,
                      float scale_A, float scale_B, float scale_C, int zero_point_A,
                      int zero_point_B, int zero_point_C) {
    if (M <= 0 || N <= 0 || K <= 0) {
        return;
    }

    if (zero_point_B != 0) {
        compute_row_sum_a_kernel<<<static_cast<unsigned int>(M), 256>>>(A, M, K);
    }
    if (zero_point_A != 0) {
        const unsigned int grid_col = static_cast<unsigned int>((N + 255) / 256);
        compute_col_sum_b_kernel<<<grid_col, 256>>>(B, K, N);
    }

    static int s_use_tc = -1;
    if (s_use_tc < 0) {
        cudaFuncAttributes attr{};
        if (cudaFuncGetAttributes(&attr, int8_matmul_tc_sm75_kernel) == cudaSuccess &&
            attr.ptxVersion >= 75 && attr.binaryVersion >= 75) {
            s_use_tc = 1;
        } else {
            s_use_tc = 0;
        }
    }

    if (s_use_tc == 1) {
        const bool aligned_ab =
            is_aligned_16b(A) && ((K & 15) == 0) && is_aligned_16b(B) && ((N & 15) == 0);
        const int grid_m = (M + kTcBM - 1) / kTcBM;
        const int grid_n = (N + kTcBN - 1) / kTcBN;
        int8_matmul_tc_sm75_kernel<<<static_cast<unsigned int>(grid_m * grid_n), 256>>>(
            A, B, C, M, N, K, scale_A, scale_B, scale_C,
            zero_point_A, zero_point_B, zero_point_C,
            grid_m, grid_n, aligned_ab);
    } else {
        const bool aligned_a4 = is_aligned_4b(A) && ((K & 3) == 0);
        const bool aligned_b4 = is_aligned_4b(B) && ((N & 3) == 0);
        const int grid_m = (M + kSimtBM - 1) / kSimtBM;
        const int grid_n = (N + kSimtBN - 1) / kSimtBN;
        int8_matmul_simt_exact_kernel<<<static_cast<unsigned int>(grid_m * grid_n), 256>>>(
            A, B, C, M, N, K, scale_A, scale_B, scale_C,
            zero_point_A, zero_point_B, zero_point_C,
            grid_m, grid_n, aligned_a4, aligned_b4);
    }
}
