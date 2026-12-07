#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace {

constexpr int kMaxSmallE = 256;

struct MoeOptWorkspace {
    int* offsets = nullptr;      // [E + 1]
    int* cursor = nullptr;       // [E]
    int* sorted_tok = nullptr;   // [M_total]
    float* sorted_wt = nullptr;  // [M_total]
    int* inv_pos = nullptr;      // [M_total]
    uint4* x_h8 = nullptr;       // [T * H_u4] (SM75 pre-cast X)
    float* hidden = nullptr;     // [M_total * I_stride] (reused as uint4* hidden_h8 on SM75!)
    float* exp_out = nullptr;    // [M_total * H_stride]
    size_t cap_e = 0;
    size_t cap_m = 0;
    size_t cap_xh8 = 0;
    size_t cap_hidden = 0;
    size_t cap_exp_out = 0;
};

void ensure_moe_workspace(MoeOptWorkspace& ws,
                          size_t e_cnt,
                          size_t m_total,
                          size_t x_h8_elems,
                          size_t hidden_elems,
                          size_t exp_out_elems) {
    if (e_cnt + 1 > ws.cap_e) {
        if (ws.offsets) cudaFree(ws.offsets);
        if (ws.cursor) cudaFree(ws.cursor);
        cudaMalloc(&ws.offsets, (e_cnt + 1) * sizeof(int));
        cudaMalloc(&ws.cursor, e_cnt * sizeof(int));
        ws.cap_e = e_cnt + 1;
    }
    if (m_total > ws.cap_m) {
        if (ws.sorted_tok) cudaFree(ws.sorted_tok);
        if (ws.sorted_wt) cudaFree(ws.sorted_wt);
        if (ws.inv_pos) cudaFree(ws.inv_pos);
        cudaMalloc(&ws.sorted_tok, m_total * sizeof(int));
        cudaMalloc(&ws.sorted_wt, m_total * sizeof(float));
        cudaMalloc(&ws.inv_pos, m_total * sizeof(int));
        ws.cap_m = m_total;
    }
    if (x_h8_elems > ws.cap_xh8) {
        if (ws.x_h8) cudaFree(ws.x_h8);
        cudaMalloc(&ws.x_h8, x_h8_elems * sizeof(uint4));
        ws.cap_xh8 = x_h8_elems;
    }
    if (hidden_elems > ws.cap_hidden) {
        if (ws.hidden) cudaFree(ws.hidden);
        cudaMalloc(&ws.hidden, hidden_elems * sizeof(float));
        ws.cap_hidden = hidden_elems;
    }
    if (exp_out_elems > ws.cap_exp_out) {
        if (ws.exp_out) cudaFree(ws.exp_out);
        cudaMalloc(&ws.exp_out, exp_out_elems * sizeof(float));
        ws.cap_exp_out = exp_out_elems;
    }
}

__host__ __device__ __forceinline__ bool is_aligned_16b(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

__device__ __forceinline__ float silu_exact_f32(float v) {
#ifdef __CUDA_ARCH__
    return v / (1.0f + __expf(-v));
#else
    return v / (1.0f + expf(-v));
#endif
}

// ============================================================================
// Step 1A: Fused Single-Block Counting Sort (`E <= 256`) + Pre-cast X -> FP16x8!
// ============================================================================
__global__ __launch_bounds__(256) void moe_build_route_single_kernel(
    const int* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    int* __restrict__ offsets,
    int* __restrict__ sorted_tok,
    float* __restrict__ sorted_wt,
    int* __restrict__ inv_pos,
    int M_total,
    int E,
    int K) {
    __shared__ int s_counts[kMaxSmallE];
    __shared__ int s_cursor[kMaxSmallE];

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < E) {
        s_counts[tid] = 0;
    }
    __syncthreads();

    for (int idx = tid; idx < M_total; idx += 256) {
        const int e = __ldg(&topk_ids[idx]);
        if (e >= 0 && e < E) {
            atomicAdd(&s_counts[e], 1);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int sum = 0;
        for (int e = 0; e < E; ++e) {
            offsets[e] = sum;
            s_cursor[e] = sum;
            sum += s_counts[e];
        }
        offsets[E] = sum;
    }
    __syncthreads();

    for (int idx = tid; idx < M_total; idx += 256) {
        const int e = __ldg(&topk_ids[idx]);
        const int pos = atomicAdd(&s_cursor[e], 1);
        sorted_tok[pos] = idx / K;
        sorted_wt[pos] = __ldg(&topk_weights[idx]);
        inv_pos[idx] = pos;
    }
}

__global__ __launch_bounds__(256) void moe_zero_counts_kernel(int* offsets, int E) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i <= E) offsets[i] = 0;
}

__global__ __launch_bounds__(256) void moe_hist_global_kernel(const int* __restrict__ topk_ids,
                                                              int* __restrict__ counts,
                                                              int M_total,
                                                              int E) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx < M_total) {
        const int e = __ldg(&topk_ids[idx]);
        if (e >= 0 && e < E) atomicAdd(&counts[e], 1);
    }
}

__global__ __launch_bounds__(1) void moe_scan_global_kernel(int* offsets, int* cursor, int E) {
    int sum = 0;
    for (int e = 0; e < E; ++e) {
        const int c = cursor[e];
        offsets[e] = sum;
        cursor[e] = sum;
        sum += c;
    }
    offsets[E] = sum;
}

__global__ __launch_bounds__(256) void moe_scatter_global_kernel(
    const int* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    int* __restrict__ cursor,
    int* __restrict__ sorted_tok,
    float* __restrict__ sorted_wt,
    int* __restrict__ inv_pos,
    int M_total,
    int K) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx < M_total) {
        const int e = __ldg(&topk_ids[idx]);
        const int pos = atomicAdd(&cursor[e], 1);
        sorted_tok[pos] = idx / K;
        sorted_wt[pos] = __ldg(&topk_weights[idx]);
        inv_pos[idx] = pos;
    }
}

__device__ __forceinline__ bool resolve_group_tile_m(const int* __restrict__ offsets,
                                                     int E,
                                                     int tile_m,
                                                     int BM,
                                                     int& out_e,
                                                     int& out_start,
                                                     int& out_end,
                                                     int& out_block_m) {
    int acc_tiles = 0;
    int s = __ldg(&offsets[0]);
    for (int e = 0; e < E; ++e) {
        const int end_e = __ldg(&offsets[e + 1]);
        const int rows = end_e - s;
        if (rows > 0) {
            const int tiles = (rows + BM - 1) / BM;
            if (tile_m < acc_tiles + tiles) {
                out_e = e;
                out_start = s;
                out_end = end_e;
                out_block_m = s + (tile_m - acc_tiles) * BM;
                return true;
            }
            acc_tiles += tiles;
        }
        s = end_e;
    }
    return false;
}

// ============================================================================
// Turing SM 7.5+ 1-MMA Double-Buffered XOR-Swizzled Tensor Core Path (`atol=rtol=1e-3`):
//   1. `moe_precast_x_h8_kernel`: Converts `x [T, H]` ONCE into padded `uint4` (8 x FP16).
//   2. `moe_stage1_paired_tc_1mma_kernel`: `BM=64, BN=64, BK=32` (`256` threads = `8` warps,
//      `32.0 KiB` XOR-swizzled 2-stage smem -> 2 blocks/SM, 0 spills, `blockIdx.x = tile_m`
//      M-innermost L2 weight reuse!) computes BOTH `gate` & `up` with 1-MMA and writes
//      fused `silu(gate) * up` directly as `uint32_t` (`half2`) into `hidden_h8`!
//   3. `moe_stage2_down_tc_1mma_kernel`: `BM=64, BN=128, BK=32` (`256` threads = `8` warps,
//      `24.0 KiB` XOR-swizzled 2-stage smem -> 2 blocks/SM, 0 spills, `blockIdx.x = tile_m`
//      M-innermost L2 weight reuse!) computes `hidden_h8 @ w_down[e]` with 1-MMA and
//      multiplies by `sorted_wt[m]` in the epilogue!
// ============================================================================
constexpr int kTcBM = 128;
constexpr int kTcBN1 = 64;
constexpr int kTcBN2 = 128;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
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

__device__ __forceinline__ uint4 load_pack_row_f16x8(const float* __restrict__ mat,
                                                     int row,
                                                     int cols,
                                                     int c,
                                                     bool valid_row,
                                                     bool aligned16_div8) {
    if (!valid_row || c >= cols) {
        return make_uint4(0u, 0u, 0u, 0u);
    }
    const float* ptr = mat + static_cast<size_t>(row) * static_cast<size_t>(cols) + c;
    if (aligned16_div8 && (c + 8 <= cols)) {
        const float4 v0 = __ldg(reinterpret_cast<const float4*>(ptr));
        const float4 v1 = __ldg(reinterpret_cast<const float4*>(ptr + 4));
        return make_uint4(
            pack_half2_u32(v0.x, v0.y),
            pack_half2_u32(v0.z, v0.w),
            pack_half2_u32(v1.x, v1.y),
            pack_half2_u32(v1.z, v1.w));
    }
    float vals[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (c + i < cols) vals[i] = __ldg(&ptr[i]);
    }
    return make_uint4(
        pack_half2_u32(vals[0], vals[1]),
        pack_half2_u32(vals[2], vals[3]),
        pack_half2_u32(vals[4], vals[5]),
        pack_half2_u32(vals[6], vals[7]));
}
#endif

__global__ __launch_bounds__(256) void moe_precast_x_h8_kernel(
    const float* __restrict__ x,
    uint4* __restrict__ x_h8,
    const int* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    int* __restrict__ offsets,
    int* __restrict__ sorted_tok,
    float* __restrict__ sorted_wt,
    int* __restrict__ inv_pos,
    int T,
    int H,
    int H_u4,
    int M_total,
    int E,
    int K,
    bool aligned_x8,
    bool fuse_small_route) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    if (fuse_small_route && blockIdx.x == 0) {
        __shared__ int s_counts[kMaxSmallE];
        __shared__ int s_cursor[kMaxSmallE];
        const int tid = static_cast<int>(threadIdx.x);
        if (tid < E) s_counts[tid] = 0;
        __syncthreads();
        for (int idx = tid; idx < M_total; idx += 256) {
            const int e = __ldg(&topk_ids[idx]);
            if (e >= 0 && e < E) atomicAdd(&s_counts[e], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int sum = 0;
            for (int e = 0; e < E; ++e) {
                offsets[e] = sum;
                s_cursor[e] = sum;
                sum += s_counts[e];
            }
            offsets[E] = sum;
        }
        __syncthreads();
        for (int idx = tid; idx < M_total; idx += 256) {
            const int e = __ldg(&topk_ids[idx]);
            const int pos = atomicAdd(&s_cursor[e], 1);
            sorted_tok[pos] = idx / K;
            sorted_wt[pos] = __ldg(&topk_weights[idx]);
            inv_pos[idx] = pos;
        }
        return;
    }

    const unsigned int first_blk = fuse_small_route ? 1u : 0u;
    const unsigned int eff_grid = gridDim.x - first_blk;
    const unsigned int eff_bidx = blockIdx.x - first_blk;

    const size_t total = static_cast<size_t>(T) * static_cast<size_t>(H_u4);
    for (size_t idx = static_cast<size_t>(eff_bidx) * 256u + static_cast<size_t>(threadIdx.x);
         idx < total;
         idx += static_cast<size_t>(eff_grid) * 256u) {
        const int r = static_cast<int>(idx / static_cast<size_t>(H_u4));
        const int c_u4 = static_cast<int>(idx - static_cast<size_t>(r) * static_cast<size_t>(H_u4));
        x_h8[idx] = load_pack_row_f16x8(x, r, H, c_u4 * 8, true, aligned_x8);
    }
#else
    (void)x; (void)x_h8; (void)topk_ids; (void)topk_weights;
    (void)offsets; (void)sorted_tok; (void)sorted_wt; (void)inv_pos;
    (void)T; (void)H; (void)H_u4; (void)M_total; (void)E; (void)K;
    (void)aligned_x8; (void)fuse_small_route;
#endif
}

__global__ __launch_bounds__(256, 2) void moe_stage1_paired_tc_1mma_kernel(
    const uint4* __restrict__ x_h8,
    const int* __restrict__ offsets,
    const int* __restrict__ sorted_tok,
    const float* __restrict__ w_gate,
    const float* __restrict__ w_up,
    uint4* __restrict__ hidden_h8,
    int E,
    int H,
    int H_u4,
    int I,
    int I_u4,
    bool aligned_w8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    // Total shared memory: sX (16 KiB) + sG (8 KiB) + sU (8 KiB) = 32.0 KiB -> 2 blocks/SM!
    __shared__ __align__(16) uint4 sX[2][kTcBM][4];   // [2][128][32 half] = 16 KiB
    __shared__ __align__(16) uint4 sG[2][32][8];      // [2][32][64 half]  = 8 KiB
    __shared__ __align__(16) uint4 sU[2][32][8];      // [2][32][64 half]  = 8 KiB

    // Expert-local N-outer, M-inner swizzle!
    // Keeps ONE expert's weight strip (W_gate+W_up [1024, 64] = 0.5 MiB) resident in
    // T4's 4 MiB L2 across ALL M-tiles of that expert before moving to the next strip/expert!
    const int pid = static_cast<int>(blockIdx.x);
    int e = 0, m_end = 0, block_m = 0, block_n = 0;
    {
        const int n_tiles = (I + kTcBN1 - 1) / kTcBN1;
        int acc_blocks = 0;
        int s = __ldg(&offsets[0]);
        bool found = false;
        for (int exp_id = 0; exp_id < E; ++exp_id) {
            const int end_e = __ldg(&offsets[exp_id + 1]);
            const int rows = end_e - s;
            if (rows > 0) {
                const int m_tiles_e = (rows + kTcBM - 1) / kTcBM;
                const int blocks_e = m_tiles_e * n_tiles;
                if (pid < acc_blocks + blocks_e) {
                    const int local = pid - acc_blocks;
                    const int tn = local / m_tiles_e;
                    const int tm = local - tn * m_tiles_e;
                    e = exp_id;
                    m_end = end_e;
                    block_m = s + tm * kTcBM;
                    block_n = tn * kTcBN1;
                    found = true;
                    break;
                }
                acc_blocks += blocks_e;
            }
            s = end_e;
        }
        if (!found) return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;            // 0..7
    const int lane = tid & 31;

    float acc_g[2][4][4] = {};
    float acc_u[2][4][4] = {};

    const int num_k_tiles = H_u4 >> 2;      // H_u4 = num_k_tiles * 4

    // Zero tail columns of `hidden_h8` once if this block spans the last N-tile and I % 64 != 0
    if (block_n + kTcBN1 > I) {
        for (int idx = tid; idx < kTcBM * 8; idx += 256) {
            const int zr = idx >> 3;
            const int zc = (block_n >> 3) + (idx & 7);
            if (block_m + zr < m_end && zc < I_u4) {
                hidden_h8[static_cast<size_t>(block_m + zr) * static_cast<size_t>(I_u4) + zc] =
                    make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }

    // X [128][4] uint4s = 512 uint4s -> 2 uint4s per thread!
    const int x_r0 = tid >> 2;               // 0..63
    const int x_c  = tid & 3;                // 0..3
    const int x_swz0 = x_c ^ ((x_r0 >> 1) & 3);
    const int src_tok0 = (block_m + x_r0 < m_end) ? __ldg(&sorted_tok[block_m + x_r0]) : -1;
    const int src_tok1 = (block_m + x_r0 + 64 < m_end) ? __ldg(&sorted_tok[block_m + x_r0 + 64]) : -1;

    // W [32][8] uint4s = 256 uint4s -> 1 uint4 of W_gate + 1 uint4 of W_up per thread!
    const int w_r = tid >> 3;               // 0..31
    const int w_c = tid & 7;                // 0..7
    const int w_swz = w_c ^ (w_r & 7);
    const float* __restrict__ wg_e =
        w_gate + static_cast<size_t>(e) * static_cast<size_t>(H) * static_cast<size_t>(I);
    const float* __restrict__ wu_e =
        w_up + static_cast<size_t>(e) * static_cast<size_t>(H) * static_cast<size_t>(I);

    // Prologue load stage 0
    sX[0][x_r0][x_swz0] = (src_tok0 >= 0)
        ? __ldg(&x_h8[static_cast<size_t>(src_tok0) * static_cast<size_t>(H_u4) + x_c])
        : make_uint4(0u, 0u, 0u, 0u);
    sX[0][x_r0 + 64][x_swz0] = (src_tok1 >= 0)
        ? __ldg(&x_h8[static_cast<size_t>(src_tok1) * static_cast<size_t>(H_u4) + x_c])
        : make_uint4(0u, 0u, 0u, 0u);
    sG[0][w_r][w_swz] = load_pack_row_f16x8(wg_e, w_r, I, block_n + w_c * 8, w_r < H, aligned_w8);
    sU[0][w_r][w_swz] = load_pack_row_f16x8(wu_e, w_r, I, block_n + w_c * 8, w_r < H, aligned_w8);
    __syncthreads();

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (kt + 1 < num_k_tiles);

        uint4 preX0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 preX1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 preG  = make_uint4(0u, 0u, 0u, 0u);
        uint4 preU  = make_uint4(0u, 0u, 0u, 0u);
        if (has_next) {
            const int next_ku4 = (kt + 1) * 4;
            const int next_kr = (kt + 1) * 32 + w_r;
            if (src_tok0 >= 0) {
                preX0 = __ldg(&x_h8[static_cast<size_t>(src_tok0) * static_cast<size_t>(H_u4) + next_ku4 + x_c]);
            }
            if (src_tok1 >= 0) {
                preX1 = __ldg(&x_h8[static_cast<size_t>(src_tok1) * static_cast<size_t>(H_u4) + next_ku4 + x_c]);
            }
            preG = load_pack_row_f16x8(wg_e, next_kr, I, block_n + w_c * 8, next_kr < H, aligned_w8);
            preU = load_pack_row_f16x8(wu_e, next_kr, I, block_n + w_c * 8, next_kr < H, aligned_w8);
        }

        const int a_row0 = ((warp_id >> 1) * 32) + (lane & 15);
        const int warp_n_u4 = (warp_id & 1) * 4;
        #pragma unroll 1
        for (int kh = 0; kh < 2; ++kh) {
            uint32_t fa0[4], fa1[4];
            const int ac = kh * 2 + (lane >> 4);
            const int a_swz = ac ^ ((a_row0 >> 1) & 3);
            ldmatrix_x4(fa0[0], fa0[1], fa0[2], fa0[3], &sX[cur][a_row0][a_swz]);
            ldmatrix_x4(fa1[0], fa1[1], fa1[2], fa1[3], &sX[cur][a_row0 + 16][a_swz]);

            const int br = kh * 16 + (lane & 15);
            #pragma unroll
            for (int np = 0; np < 2; ++np) {
                const int bc = (warp_n_u4 + np * 2 + (lane >> 4)) ^ (br & 7);
                uint32_t fg[4];
                ldmatrix_tr_x4(fg[0], fg[1], fg[2], fg[3], &sG[cur][br][bc]);
                mma_m16n8k16_acc(acc_g[0][np * 2 + 0], fa0[0], fa0[1], fa0[2], fa0[3], fg[0], fg[1]);
                mma_m16n8k16_acc(acc_g[0][np * 2 + 1], fa0[0], fa0[1], fa0[2], fa0[3], fg[2], fg[3]);
                mma_m16n8k16_acc(acc_g[1][np * 2 + 0], fa1[0], fa1[1], fa1[2], fa1[3], fg[0], fg[1]);
                mma_m16n8k16_acc(acc_g[1][np * 2 + 1], fa1[0], fa1[1], fa1[2], fa1[3], fg[2], fg[3]);

                uint32_t fu[4];
                ldmatrix_tr_x4(fu[0], fu[1], fu[2], fu[3], &sU[cur][br][bc]);
                mma_m16n8k16_acc(acc_u[0][np * 2 + 0], fa0[0], fa0[1], fa0[2], fa0[3], fu[0], fu[1]);
                mma_m16n8k16_acc(acc_u[0][np * 2 + 1], fa0[0], fa0[1], fa0[2], fa0[3], fu[2], fu[3]);
                mma_m16n8k16_acc(acc_u[1][np * 2 + 0], fa1[0], fa1[1], fa1[2], fa1[3], fu[0], fu[1]);
                mma_m16n8k16_acc(acc_u[1][np * 2 + 1], fa1[0], fa1[1], fa1[2], fa1[3], fu[2], fu[3]);
            }
        }

        if (has_next) {
            sX[nxt][x_r0][x_swz0] = preX0;
            sX[nxt][x_r0 + 64][x_swz0] = preX1;
            sG[nxt][w_r][w_swz] = preG;
            sU[nxt][w_r][w_swz] = preU;
            __syncthreads();
        }
    }

    const int warp_m = (warp_id >> 1) * 32;
    const int warp_n_u4 = (warp_id & 1) * 4;

    const int gid = lane >> 2;
    const int tid_g = lane & 3;
    const int warp_n = warp_n_u4 * 8;
    uint32_t* hidden_h2 = reinterpret_cast<uint32_t*>(hidden_h8);
    const int I_h2_stride = I_u4 * 4;

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int gm0 = block_m + warp_m + mi * 16 + gid;
        const int gm1 = gm0 + 8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int gn = block_n + warp_n + j * 8 + tid_g * 2;
            const int gn_h2 = gn >> 1;
            if (gn_h2 < I_h2_stride) {
                const float v00 = (gn < I)     ? (silu_exact_f32(acc_g[mi][j][0]) * acc_u[mi][j][0]) : 0.0f;
                const float v01 = (gn + 1 < I) ? (silu_exact_f32(acc_g[mi][j][1]) * acc_u[mi][j][1]) : 0.0f;
                const float v10 = (gn < I)     ? (silu_exact_f32(acc_g[mi][j][2]) * acc_u[mi][j][2]) : 0.0f;
                const float v11 = (gn + 1 < I) ? (silu_exact_f32(acc_g[mi][j][3]) * acc_u[mi][j][3]) : 0.0f;
                if (gm0 < m_end) {
                    hidden_h2[static_cast<size_t>(gm0) * static_cast<size_t>(I_h2_stride) + gn_h2] =
                        pack_half2_u32(v00, v01);
                }
                if (gm1 < m_end) {
                    hidden_h2[static_cast<size_t>(gm1) * static_cast<size_t>(I_h2_stride) + gn_h2] =
                        pack_half2_u32(v10, v11);
                }
            }
        }
    }
#else
    (void)x_h8; (void)offsets; (void)sorted_tok; (void)w_gate; (void)w_up; (void)hidden_h8;
    (void)E; (void)H; (void)H_u4; (void)I; (void)I_u4; (void)aligned_w8;
#endif
}

__global__ __launch_bounds__(256, 2) void moe_stage2_down_tc_1mma_kernel(
    const uint4* __restrict__ hidden_h8,
    const int* __restrict__ offsets,
    const float* __restrict__ sorted_wt,
    const float* __restrict__ w_down,
    float* __restrict__ exp_out,
    int E,
    int I,
    int I_u4,
    int H,
    int H_stride,
    bool aligned_w8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    // Total shared memory: sA (16 KiB) + sB (16 KiB) = 32.0 KiB -> 2 blocks/SM!
    __shared__ __align__(16) uint4 sA[2][kTcBM][4];   // [2][128][32 half] = 16 KiB
    __shared__ __align__(16) uint4 sB[2][32][16];     // [2][32][128 half] = 16 KiB

    // Expert-local N-outer, M-inner swizzle!
    // Keeps ONE expert's W_down [1408, 128] strip (0.72 MiB) resident in T4's 4 MiB L2
    // across ALL M-tiles of that expert!
    const int pid = static_cast<int>(blockIdx.x);
    int e = 0, m_end = 0, block_m = 0, block_n = 0;
    {
        const int n_tiles = (H + kTcBN2 - 1) / kTcBN2;
        int acc_blocks = 0;
        int s = __ldg(&offsets[0]);
        bool found = false;
        for (int exp_id = 0; exp_id < E; ++exp_id) {
            const int end_e = __ldg(&offsets[exp_id + 1]);
            const int rows = end_e - s;
            if (rows > 0) {
                const int m_tiles_e = (rows + kTcBM - 1) / kTcBM;
                const int blocks_e = m_tiles_e * n_tiles;
                if (pid < acc_blocks + blocks_e) {
                    const int local = pid - acc_blocks;
                    const int tn = local / m_tiles_e;
                    const int tm = local - tn * m_tiles_e;
                    e = exp_id;
                    m_end = end_e;
                    block_m = s + tm * kTcBM;
                    block_n = tn * kTcBN2;
                    found = true;
                    break;
                }
                acc_blocks += blocks_e;
            }
            s = end_e;
        }
        if (!found) return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;            // 0..7
    const int lane = tid & 31;

    // A [128][4] = 512 uint4s -> 2 uint4s per thread!
    const int a_r0 = tid >> 2;               // 0..63
    const int a_c  = tid & 3;                // 0..3
    const int a_swz0 = a_c ^ ((a_r0 >> 1) & 3);
    const uint4* __restrict__ ha_base =
        hidden_h8 + static_cast<size_t>(block_m) * static_cast<size_t>(I_u4);

    // B [32][16] = 512 uint4s -> 2 uint4s per thread!
    const int b_r0 = tid >> 4;               // 0..15
    const int b_c  = tid & 15;               // 0..15
    const int b_swz0 = b_c ^ (b_r0 & 7);

    const float* __restrict__ wd_e =
        w_down + static_cast<size_t>(e) * static_cast<size_t>(I) * static_cast<size_t>(H);

    float acc[2][8][4] = {};
    const int num_k_tiles = I_u4 >> 2;

    // Prologue stage 0
    sA[0][a_r0][a_swz0] = (block_m + a_r0 < m_end)
        ? __ldg(&ha_base[a_r0 * I_u4 + a_c])
        : make_uint4(0u, 0u, 0u, 0u);
    sA[0][a_r0 + 64][a_swz0] = (block_m + a_r0 + 64 < m_end)
        ? __ldg(&ha_base[(a_r0 + 64) * I_u4 + a_c])
        : make_uint4(0u, 0u, 0u, 0u);
    sB[0][b_r0][b_swz0] = load_pack_row_f16x8(wd_e, b_r0, H, block_n + b_c * 8, b_r0 < I, aligned_w8);
    sB[0][b_r0 + 16][b_swz0] = load_pack_row_f16x8(wd_e, b_r0 + 16, H, block_n + b_c * 8, b_r0 + 16 < I, aligned_w8);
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
            if (block_m + a_r0 < m_end) {
                preA0 = __ldg(&ha_base[a_r0 * I_u4 + next_ku4 + a_c]);
            }
            if (block_m + a_r0 + 64 < m_end) {
                preA1 = __ldg(&ha_base[(a_r0 + 64) * I_u4 + next_ku4 + a_c]);
            }
            preB0 = load_pack_row_f16x8(wd_e, next_kr0, H, block_n + b_c * 8, next_kr0 < I, aligned_w8);
            preB1 = load_pack_row_f16x8(wd_e, next_kr0 + 16, H, block_n + b_c * 8, next_kr0 + 16 < I, aligned_w8);
        }

        const int a_row0 = ((warp_id >> 1) * 32) + (lane & 15);
        const int warp_n_u4 = (warp_id & 1) * 8;
        #pragma unroll 1
        for (int kh = 0; kh < 2; ++kh) {
            uint32_t fa0[4], fa1[4];
            const int ac = kh * 2 + (lane >> 4);
            const int a_swz = ac ^ ((a_row0 >> 1) & 3);
            ldmatrix_x4(fa0[0], fa0[1], fa0[2], fa0[3], &sA[cur][a_row0][a_swz]);
            ldmatrix_x4(fa1[0], fa1[1], fa1[2], fa1[3], &sA[cur][a_row0 + 16][a_swz]);

            const int br = kh * 16 + (lane & 15);
            #pragma unroll
            for (int np = 0; np < 4; ++np) {
                const int bc = (warp_n_u4 + np * 2 + (lane >> 4)) ^ (br & 7);
                uint32_t fb[4];
                ldmatrix_tr_x4(fb[0], fb[1], fb[2], fb[3], &sB[cur][br][bc]);
                mma_m16n8k16_acc(acc[0][np * 2 + 0], fa0[0], fa0[1], fa0[2], fa0[3], fb[0], fb[1]);
                mma_m16n8k16_acc(acc[0][np * 2 + 1], fa0[0], fa0[1], fa0[2], fa0[3], fb[2], fb[3]);
                mma_m16n8k16_acc(acc[1][np * 2 + 0], fa1[0], fa1[1], fa1[2], fa1[3], fb[0], fb[1]);
                mma_m16n8k16_acc(acc[1][np * 2 + 1], fa1[0], fa1[1], fa1[2], fa1[3], fb[2], fb[3]);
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

    const int warp_m = (warp_id >> 1) * 32;
    const int warp_n_u4 = (warp_id & 1) * 8;

    const int gid = lane >> 2;
    const int tid_g = lane & 3;
    const int warp_n = warp_n_u4 * 8;

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int gm0 = block_m + warp_m + mi * 16 + gid;
        const int gm1 = gm0 + 8;
        const float wt0 = (gm0 < m_end) ? __ldg(&sorted_wt[gm0]) : 0.0f;
        const float wt1 = (gm1 < m_end) ? __ldg(&sorted_wt[gm1]) : 0.0f;

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int gn = block_n + warp_n + j * 8 + tid_g * 2;
            if (gn + 1 < H_stride) {
                const float v00 = (gn < H)     ? (wt0 * acc[mi][j][0]) : 0.0f;
                const float v01 = (gn + 1 < H) ? (wt0 * acc[mi][j][1]) : 0.0f;
                const float v10 = (gn < H)     ? (wt1 * acc[mi][j][2]) : 0.0f;
                const float v11 = (gn + 1 < H) ? (wt1 * acc[mi][j][3]) : 0.0f;
                if (gm0 < m_end) {
                    *reinterpret_cast<float2*>(&exp_out[static_cast<size_t>(gm0) * static_cast<size_t>(H_stride) + gn]) =
                        make_float2(v00, v01);
                }
                if (gm1 < m_end) {
                    *reinterpret_cast<float2*>(&exp_out[static_cast<size_t>(gm1) * static_cast<size_t>(H_stride) + gn]) =
                        make_float2(v10, v11);
                }
            }
        }
    }
#else
    (void)hidden_h8; (void)offsets; (void)sorted_wt; (void)w_down; (void)exp_out;
    (void)E; (void)I; (void)I_u4; (void)H; (void)H_stride; (void)aligned_w8;
#endif
}

// ============================================================================
// Stage 2B & 3B (Default-Arch `compute_52` PTX Auto-Dispatched SIMT Path):
// ============================================================================
constexpr int kSimtBM = 128;
constexpr int kSimtBK = 8;

__device__ __forceinline__ float4 load_simt_row_f4(const float* __restrict__ mat,
                                                   int row,
                                                   int cols,
                                                   int c,
                                                   bool valid_row,
                                                   bool aligned_vec4) {
    if (!valid_row || c >= cols) {
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    const float* ptr = mat + static_cast<size_t>(row) * static_cast<size_t>(cols) + c;
    if (aligned_vec4 && (c + 4 <= cols)) {
        return __ldg(reinterpret_cast<const float4*>(ptr));
    }
    float out[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (c + i < cols) out[i] = __ldg(&ptr[i]);
    }
    return make_float4(out[0], out[1], out[2], out[3]);
}

__global__ __launch_bounds__(256) void moe_stage1_paired_simt_kernel(
    const float* __restrict__ x,
    const int* __restrict__ offsets,
    const int* __restrict__ sorted_tok,
    const float* __restrict__ w_gate,
    const float* __restrict__ w_up,
    float* __restrict__ hidden,
    int E,
    int H,
    int I,
    int I_stride,
    bool aligned_x,
    bool aligned_w) {
    constexpr int BN = 64;
    __shared__ __align__(16) float sX[2][kSimtBK][kSimtBM + 4];
    __shared__ __align__(16) float sG[2][kSimtBK][BN];
    __shared__ __align__(16) float sU[2][kSimtBK][BN];

    int e = 0, m_start = 0, m_end = 0, block_m = 0;
    if (!resolve_group_tile_m(offsets, E, static_cast<int>(blockIdx.y), kSimtBM,
                              e, m_start, m_end, block_m)) {
        return;
    }

    const int block_n = static_cast<int>(blockIdx.x) * BN;
    const int tid = static_cast<int>(threadIdx.x);
    const int ty = tid >> 4;
    const int tx = tid & 15;

    const int x_r = tid >> 1;
    const int x_c4 = (tid & 1) * 4;
    const bool x_valid = (block_m + x_r < m_end);
    const int src_tok = x_valid ? __ldg(&sorted_tok[block_m + x_r]) : 0;

    const int w_r = tid >> 4;
    const int w_c4 = (tid & 15) * 4;
    const float* __restrict__ wg_e =
        w_gate + static_cast<size_t>(e) * static_cast<size_t>(H) * static_cast<size_t>(I);
    const float* __restrict__ wu_e =
        w_up + static_cast<size_t>(e) * static_cast<size_t>(H) * static_cast<size_t>(I);

    float g0[4][4] = {}, g1[4][4] = {};
    float u0[4][4] = {}, u1[4][4] = {};

    const int num_k_tiles = (H + kSimtBK - 1) / kSimtBK;

    {
        const float4 vx = load_simt_row_f4(x, src_tok, H, x_c4, x_valid, aligned_x);
        sX[0][x_c4 + 0][x_r] = vx.x;
        sX[0][x_c4 + 1][x_r] = vx.y;
        sX[0][x_c4 + 2][x_r] = vx.z;
        sX[0][x_c4 + 3][x_r] = vx.w;
        if (tid < 128) {
            *reinterpret_cast<float4*>(&sG[0][w_r][w_c4]) =
                load_simt_row_f4(wg_e, w_r, I, block_n + w_c4, w_r < H, aligned_w);
            *reinterpret_cast<float4*>(&sU[0][w_r][w_c4]) =
                load_simt_row_f4(wu_e, w_r, I, block_n + w_c4, w_r < H, aligned_w);
        }
    }
    __syncthreads();

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (kt + 1 < num_k_tiles);

        float4 preX = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 preG = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 preU = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (has_next) {
            const int next_k = (kt + 1) * kSimtBK;
            preX = load_simt_row_f4(x, src_tok, H, next_k + x_c4, x_valid, aligned_x);
            if (tid < 128) {
                preG = load_simt_row_f4(wg_e, next_k + w_r, I, block_n + w_c4, next_k + w_r < H, aligned_w);
                preU = load_simt_row_f4(wu_e, next_k + w_r, I, block_n + w_c4, next_k + w_r < H, aligned_w);
            }
        }

        #pragma unroll
        for (int kk = 0; kk < kSimtBK; ++kk) {
            const float4 xa0 = *reinterpret_cast<const float4*>(&sX[cur][kk][ty * 4]);
            const float4 xa1 = *reinterpret_cast<const float4*>(&sX[cur][kk][ty * 4 + 64]);
            const float4 gb = *reinterpret_cast<const float4*>(&sG[cur][kk][tx * 4]);
            const float4 ub = *reinterpret_cast<const float4*>(&sU[cur][kk][tx * 4]);

            const float xv0[4] = {xa0.x, xa0.y, xa0.z, xa0.w};
            const float xv1[4] = {xa1.x, xa1.y, xa1.z, xa1.w};
            const float gv[4] = {gb.x, gb.y, gb.z, gb.w};
            const float uv[4] = {ub.x, ub.y, ub.z, ub.w};

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    g0[i][j] = fmaf(xv0[i], gv[j], g0[i][j]);
                    g1[i][j] = fmaf(xv1[i], gv[j], g1[i][j]);
                    u0[i][j] = fmaf(xv0[i], uv[j], u0[i][j]);
                    u1[i][j] = fmaf(xv1[i], uv[j], u1[i][j]);
                }
            }
        }

        if (has_next) {
            sX[nxt][x_c4 + 0][x_r] = preX.x;
            sX[nxt][x_c4 + 1][x_r] = preX.y;
            sX[nxt][x_c4 + 2][x_r] = preX.z;
            sX[nxt][x_c4 + 3][x_r] = preX.w;
            if (tid < 128) {
                *reinterpret_cast<float4*>(&sG[nxt][w_r][w_c4]) = preG;
                *reinterpret_cast<float4*>(&sU[nxt][w_r][w_c4]) = preU;
            }
            __syncthreads();
        }
    }

    const int gn = block_n + tx * 4;
    auto write_rows = [&](int r_off, const float (&ga)[4][4], const float (&ua)[4][4]) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int gm = block_m + r_off + i;
            if (gm < m_end && gn + 3 < I_stride) {
                float4 out4;
                out4.x = (gn + 0 < I) ? (silu_exact_f32(ga[i][0]) * ua[i][0]) : 0.0f;
                out4.y = (gn + 1 < I) ? (silu_exact_f32(ga[i][1]) * ua[i][1]) : 0.0f;
                out4.z = (gn + 2 < I) ? (silu_exact_f32(ga[i][2]) * ua[i][2]) : 0.0f;
                out4.w = (gn + 3 < I) ? (silu_exact_f32(ga[i][3]) * ua[i][3]) : 0.0f;
                *reinterpret_cast<float4*>(
                    &hidden[static_cast<size_t>(gm) * static_cast<size_t>(I_stride) + gn]) = out4;
            }
        }
    };
    write_rows(ty * 4, g0, u0);
    write_rows(ty * 4 + 64, g1, u1);
}

__global__ __launch_bounds__(256) void moe_stage2_down_simt_kernel(
    const float* __restrict__ hidden,
    const int* __restrict__ offsets,
    const float* __restrict__ sorted_wt,
    const float* __restrict__ w_down,
    float* __restrict__ exp_out,
    int E,
    int I,
    int I_stride,
    int H,
    int H_stride,
    bool aligned_w) {
    constexpr int BN = 128;
    __shared__ __align__(16) float sA[2][kSimtBK][kSimtBM + 4];
    __shared__ __align__(16) float sB[2][kSimtBK][BN];

    int e = 0, m_start = 0, m_end = 0, block_m = 0;
    if (!resolve_group_tile_m(offsets, E, static_cast<int>(blockIdx.y), kSimtBM,
                              e, m_start, m_end, block_m)) {
        return;
    }

    const int block_n = static_cast<int>(blockIdx.x) * BN;
    const int tid = static_cast<int>(threadIdx.x);
    const int ty = tid >> 4;
    const int tx = tid & 15;

    const int a_r = tid >> 1;
    const int a_c4 = (tid & 1) * 4;
    const int b_r = tid >> 5;
    const int b_c4 = (tid & 31) * 4;

    const float* __restrict__ wd_e =
        w_down + static_cast<size_t>(e) * static_cast<size_t>(I) * static_cast<size_t>(H);

    float c00[4][4] = {}, c01[4][4] = {}, c10[4][4] = {}, c11[4][4] = {};
    const int num_k_tiles = (I + kSimtBK - 1) / kSimtBK;

    {
        const float4 va = load_simt_row_f4(hidden, block_m + a_r, I_stride, a_c4,
                                           block_m + a_r < m_end, true);
        sA[0][a_c4 + 0][a_r] = va.x;
        sA[0][a_c4 + 1][a_r] = va.y;
        sA[0][a_c4 + 2][a_r] = va.z;
        sA[0][a_c4 + 3][a_r] = va.w;
        *reinterpret_cast<float4*>(&sB[0][b_r][b_c4]) =
            load_simt_row_f4(wd_e, b_r, H, block_n + b_c4, b_r < I, aligned_w);
    }
    __syncthreads();

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (kt + 1 < num_k_tiles);

        float4 preA = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 preB = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (has_next) {
            const int next_k = (kt + 1) * kSimtBK;
            preA = load_simt_row_f4(hidden, block_m + a_r, I_stride, next_k + a_c4,
                                    block_m + a_r < m_end, true);
            preB = load_simt_row_f4(wd_e, next_k + b_r, H, block_n + b_c4,
                                    next_k + b_r < I, aligned_w);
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
            sA[nxt][a_c4 + 0][a_r] = preA.x;
            sA[nxt][a_c4 + 1][a_r] = preA.y;
            sA[nxt][a_c4 + 2][a_r] = preA.z;
            sA[nxt][a_c4 + 3][a_r] = preA.w;
            *reinterpret_cast<float4*>(&sB[nxt][b_r][b_c4]) = preB;
            __syncthreads();
        }
    }

    const int col0 = block_n + tx * 4;
    const int col1 = col0 + 64;
    auto write_sub = [&](int r_off, const float (&s0)[4][4], const float (&s1)[4][4]) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int gm = block_m + r_off + i;
            if (gm < m_end) {
                const float wt = __ldg(&sorted_wt[gm]);
                float* row_out = exp_out + static_cast<size_t>(gm) * static_cast<size_t>(H_stride);
                if (col0 + 3 < H_stride) {
                    *reinterpret_cast<float4*>(&row_out[col0]) =
                        make_float4(wt * s0[i][0], wt * s0[i][1], wt * s0[i][2], wt * s0[i][3]);
                }
                if (col1 + 3 < H_stride) {
                    *reinterpret_cast<float4*>(&row_out[col1]) =
                        make_float4(wt * s1[i][0], wt * s1[i][1], wt * s1[i][2], wt * s1[i][3]);
                }
            }
        }
    };
    write_sub(ty * 4, c00, c01);
    write_sub(ty * 4 + 64, c10, c11);
}

__global__ __launch_bounds__(256) void moe_combine_output_kernel(
    const float* __restrict__ exp_out,
    const int* __restrict__ inv_pos,
    float* __restrict__ output,
    int T,
    int H,
    int H_stride,
    int K,
    bool vec4_out) {
    if (vec4_out) {
        const int vecs_per_row = H >> 2;
        const int total_vecs = T * vecs_per_row;
        const int gid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
        if (gid >= total_vecs) return;

        const int t = gid / vecs_per_row;
        const int c4 = (gid - t * vecs_per_row) << 2;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int k = 0; k < K; ++k) {
            const int pos = __ldg(&inv_pos[t * K + k]);
            const float4 v = __ldg(reinterpret_cast<const float4*>(
                exp_out + static_cast<size_t>(pos) * static_cast<size_t>(H_stride) + c4));
            acc.x += v.x;
            acc.y += v.y;
            acc.z += v.z;
            acc.w += v.w;
        }
        *reinterpret_cast<float4*>(output + static_cast<size_t>(t) * static_cast<size_t>(H) + c4) =
            acc;
    } else {
        const int total = T * H;
        const int gid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
        if (gid >= total) return;

        const int t = gid / H;
        const int h = gid - t * H;
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            const int pos = __ldg(&inv_pos[t * K + k]);
            acc += __ldg(&exp_out[static_cast<size_t>(pos) * static_cast<size_t>(H_stride) + h]);
        }
        output[gid] = acc;
    }
}

}  // namespace

extern "C" void solve(const float* x, const int* topk_ids, const float* topk_weights,
                      const float* w_gate, const float* w_up, const float* w_down, float* output,
                      int T, int H, int I, int E, int K) {
    if (T <= 0 || H <= 0 || I <= 0 || E <= 0) {
        return;
    }
    if (K <= 0) {
        cudaMemset(output, 0, static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float));
        return;
    }

    static int s_use_tc = -1;
    if (s_use_tc < 0) {
        cudaFuncAttributes attr{};
        if (cudaFuncGetAttributes(&attr, moe_stage1_paired_tc_1mma_kernel) == cudaSuccess &&
            attr.ptxVersion >= 75 && attr.binaryVersion >= 75) {
            s_use_tc = 1;
        } else {
            s_use_tc = 0;
        }
    }

    const int M_total = T * K;
    const int H_u4 = ((H + 31) / 32) * 4;
    const int I_u4 = ((I + 31) / 32) * 4;
    const int I_stride = (I + 63) & ~63;
    const int H_stride = (H + 127) & ~127;

    static MoeOptWorkspace ws;
    const size_t x_h8_elems = (s_use_tc == 1) ? (static_cast<size_t>(T) * static_cast<size_t>(H_u4)) : 0u;
    const size_t hidden_floats = static_cast<size_t>(M_total) *
        static_cast<size_t>((I_stride > I_u4 * 4) ? I_stride : (I_u4 * 4));
    ensure_moe_workspace(ws,
                         static_cast<size_t>(E),
                         static_cast<size_t>(M_total),
                         x_h8_elems,
                         hidden_floats,
                         static_cast<size_t>(M_total) * static_cast<size_t>(H_stride));

    // 1. Build expert permutation & inverse map (fused into moe_precast_x_h8_kernel on SM75 when E <= 256!)
    const bool fuse_small_tc = (s_use_tc == 1) && (E <= kMaxSmallE);
    if (!fuse_small_tc) {
        if (E <= kMaxSmallE) {
            moe_build_route_single_kernel<<<1, 256>>>(
                topk_ids, topk_weights, ws.offsets, ws.sorted_tok, ws.sorted_wt, ws.inv_pos,
                M_total, E, K);
        } else {
            moe_zero_counts_kernel<<<static_cast<unsigned int>((E + 256) / 256), 256>>>(ws.cursor, E);
            const unsigned int route_blocks = static_cast<unsigned int>((M_total + 255) / 256);
            moe_hist_global_kernel<<<route_blocks, 256>>>(topk_ids, ws.cursor, M_total, E);
            moe_scan_global_kernel<<<1, 1>>>(ws.offsets, ws.cursor, E);
            moe_scatter_global_kernel<<<route_blocks, 256>>>(
                topk_ids, topk_weights, ws.cursor, ws.sorted_tok, ws.sorted_wt, ws.inv_pos, M_total, K);
        }
    }

    // 2 & 3. Paired Gate+Up SwiGLU GEMM + Down GEMM
    if (s_use_tc == 1) {
        const bool aligned_x8 = is_aligned_16b(x) && ((H & 7) == 0);
        const bool aligned_w1_8 = is_aligned_16b(w_gate) && is_aligned_16b(w_up) && ((I & 7) == 0);
        const bool aligned_w2_8 = is_aligned_16b(w_down) && ((H & 7) == 0);

        unsigned int x_blocks = static_cast<unsigned int>((x_h8_elems + 255u) / 256u);
        if (x_blocks == 0u) x_blocks = 1u;
        if (x_blocks > 1280u) x_blocks = 1280u;
        if (fuse_small_tc) x_blocks += 1u;
        moe_precast_x_h8_kernel<<<x_blocks, 256>>>(
            x, ws.x_h8, topk_ids, topk_weights, ws.offsets, ws.sorted_tok, ws.sorted_wt, ws.inv_pos,
            T, H, H_u4, M_total, E, K, aligned_x8, fuse_small_tc);

        uint4* hidden_h8 = reinterpret_cast<uint4*>(ws.hidden);
        const unsigned int max_m_tiles = static_cast<unsigned int>((M_total + kTcBM - 1) / kTcBM + E);
        const unsigned int n_tiles1 = static_cast<unsigned int>((I + kTcBN1 - 1) / kTcBN1);
        const unsigned int n_tiles2 = static_cast<unsigned int>((H + kTcBN2 - 1) / kTcBN2);

        moe_stage1_paired_tc_1mma_kernel<<<max_m_tiles * n_tiles1, 256>>>(
            ws.x_h8, ws.offsets, ws.sorted_tok, w_gate, w_up, hidden_h8,
            E, H, H_u4, I, I_u4, aligned_w1_8);

        moe_stage2_down_tc_1mma_kernel<<<max_m_tiles * n_tiles2, 256>>>(
            hidden_h8, ws.offsets, ws.sorted_wt, w_down, ws.exp_out,
            E, I, I_u4, H, H_stride, aligned_w2_8);
    } else {
        const bool aligned_x = is_aligned_16b(x) && ((H & 3) == 0);
        const bool aligned_w1 = is_aligned_16b(w_gate) && is_aligned_16b(w_up) && ((I & 3) == 0);
        const bool aligned_w2 = is_aligned_16b(w_down) && ((H & 3) == 0);

        const unsigned int max_m_tiles =
            static_cast<unsigned int>((M_total + kSimtBM - 1) / kSimtBM + E);
        const dim3 grid1(static_cast<unsigned int>((I + 63) / 64), max_m_tiles);
        moe_stage1_paired_simt_kernel<<<grid1, 256>>>(
            x, ws.offsets, ws.sorted_tok, w_gate, w_up, ws.hidden, E, H, I, I_stride,
            aligned_x, aligned_w1);

        const dim3 grid2(static_cast<unsigned int>((H + 127) / 128), max_m_tiles);
        moe_stage2_down_simt_kernel<<<grid2, 256>>>(
            ws.hidden, ws.offsets, ws.sorted_wt, w_down, ws.exp_out, E, I, I_stride, H, H_stride,
            aligned_w2);
    }

    // 4. Atomic-free combine into output[T, H]
    const bool vec4_out = is_aligned_16b(output) && ((H & 3) == 0);
    const int combine_elems = vec4_out ? (T * (H >> 2)) : (T * H);
    const unsigned int combine_blocks = static_cast<unsigned int>((combine_elems + 255) / 256);
    moe_combine_output_kernel<<<combine_blocks, 256>>>(
        ws.exp_out, ws.inv_pos, output, T, H, H_stride, K, vec4_out);
}
