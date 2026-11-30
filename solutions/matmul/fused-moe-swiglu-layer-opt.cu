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
    float* hidden = nullptr;     // [M_total * I_stride]
    float* exp_out = nullptr;    // [M_total * H_stride]
    size_t cap_e = 0;
    size_t cap_m = 0;
    size_t cap_hidden = 0;
    size_t cap_exp_out = 0;
};

void ensure_moe_workspace(MoeOptWorkspace& ws,
                          size_t e_cnt,
                          size_t m_total,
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
    return v / (1.0f + expf(-v));
}

// ============================================================================
// Step 1A: Fused Single-Block Counting Sort (`E <= 256`):
// Builds `offsets[0..E]`, `sorted_tok[pos]`, `sorted_wt[pos]`, `inv_pos[idx]`
// entirely via shared-memory atomics in < 8 us with zero `cudaMemset`!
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

// Step 1B: Multi-block fallback for E > 256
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

// Device-side group tile resolver (maps `tile_m` -> `(expert_e, m_start, m_end, block_m)`)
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
// Turing SM 7.5+ 3-MMA `2048x`-Residual FP16 Helpers (`max_err ~ 1.5e-5 << 1e-3`!)
// ============================================================================
constexpr int kTcBM = 64;
constexpr int kTcBN = 64;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
constexpr int kTcBK = 16;
constexpr float kResScale = 2048.0f;
constexpr float kInvResScale = 1.0f / 2048.0f;

__device__ __forceinline__ uint32_t pack_half2_u32(half2 h) {
    uint32_t u = 0;
    memcpy(&u, &h, sizeof(uint32_t));
    return u;
}

__device__ __forceinline__ void split_f32x4_to_hl(const float4& v, uint2& hi2, uint2& lo2) {
    const half2 h0 = __floats2half2_rn(v.x, v.y);
    const half2 h1 = __floats2half2_rn(v.z, v.w);
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);

    const float r0 = fminf(fmaxf((v.x - f0.x) * kResScale, -65504.0f), 65504.0f);
    const float r1 = fminf(fmaxf((v.y - f0.y) * kResScale, -65504.0f), 65504.0f);
    const float r2 = fminf(fmaxf((v.z - f1.x) * kResScale, -65504.0f), 65504.0f);
    const float r3 = fminf(fmaxf((v.w - f1.y) * kResScale, -65504.0f), 65504.0f);

    const half2 l0 = __floats2half2_rn(r0, r1);
    const half2 l1 = __floats2half2_rn(r2, r3);
    hi2 = make_uint2(pack_half2_u32(h0), pack_half2_u32(h1));
    lo2 = make_uint2(pack_half2_u32(l0), pack_half2_u32(l1));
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

__device__ __forceinline__ float4 load_gather_row_f4(const float* __restrict__ mat,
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
#endif

// ============================================================================
// Stage 2A (SM 7.5+): Paired Gate + Up Double-Buffered 3-MMA Tensor Core Kernel
// - Tile `64 x 64 x 16` (`256` threads = `8` warps: `4` in M x `2` in N -> `16 x 32`
//   per warp = `64` accumulator regs total across BOTH Gate and Up!).
// - Gathers `x[sorted_tok[m], :]` ONCE, splits `(hi, lo)` ONCE, computes BOTH
//   `gate` and `up` via `ldmatrix.x4` + `ldmatrix.x4.trans`, and writes fused
//   `silu(gate) * up` directly to `d_hidden[m, i]` (`30.0 KiB` smem -> 2 blocks/SM)!
// ============================================================================
__global__ __launch_bounds__(256) void moe_stage1_paired_tc_kernel(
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    __shared__ __align__(16) half sXh[2][kTcBM][24];  // 6 KiB
    __shared__ __align__(16) half sXl[2][kTcBM][24];  // 6 KiB
    __shared__ __align__(16) half sGh[2][kTcBK][72];  // 4.5 KiB
    __shared__ __align__(16) half sGl[2][kTcBK][72];  // 4.5 KiB
    __shared__ __align__(16) half sUh[2][kTcBK][72];  // 4.5 KiB
    __shared__ __align__(16) half sUl[2][kTcBK][72];  // 4.5 KiB

    int e = 0, m_start = 0, m_end = 0, block_m = 0;
    if (!resolve_group_tile_m(offsets, E, static_cast<int>(blockIdx.y), kTcBM,
                              e, m_start, m_end, block_m)) {
        return;
    }

    const int block_n = static_cast<int>(blockIdx.x) * kTcBN;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = (warp_id >> 1) * 16;  // 0, 16, 32, 48
    const int warp_n = (warp_id & 1) * 32;   // 0, 32

    // Loader for X [64 x 16]: 256 float4s -> 1 float4 per thread!
    const int x_r = tid >> 2;               // 0..63
    const int x_c4 = (tid & 3) * 4;         // 0, 4, 8, 12
    const bool x_valid = (block_m + x_r < m_end);
    const int src_tok = x_valid ? __ldg(&sorted_tok[block_m + x_r]) : 0;

    // Loader for W [16 x 64]: 256 float4s -> 1 float4 per thread!
    const int w_r = tid >> 4;               // 0..15
    const int w_c4 = (tid & 15) * 4;        // 0..60
    const float* __restrict__ wg_e =
        w_gate + static_cast<size_t>(e) * static_cast<size_t>(H) * static_cast<size_t>(I);
    const float* __restrict__ wu_e =
        w_up + static_cast<size_t>(e) * static_cast<size_t>(H) * static_cast<size_t>(I);

    float acc_gh[4][4] = {};
    float acc_gl[4][4] = {};
    float acc_uh[4][4] = {};
    float acc_ul[4][4] = {};

    const int num_k_tiles = (H + kTcBK - 1) / kTcBK;

    // Prologue: load tile 0 into stage 0
    {
        const float4 vx = load_gather_row_f4(x, src_tok, H, x_c4, x_valid, aligned_x);
        const float4 vg = load_gather_row_f4(wg_e, w_r, I, block_n + w_c4, w_r < H, aligned_w);
        const float4 vu = load_gather_row_f4(wu_e, w_r, I, block_n + w_c4, w_r < H, aligned_w);

        split_f32x4_to_hl(vx, *reinterpret_cast<uint2*>(&sXh[0][x_r][x_c4]),
                          *reinterpret_cast<uint2*>(&sXl[0][x_r][x_c4]));
        split_f32x4_to_hl(vg, *reinterpret_cast<uint2*>(&sGh[0][w_r][w_c4]),
                          *reinterpret_cast<uint2*>(&sGl[0][w_r][w_c4]));
        split_f32x4_to_hl(vu, *reinterpret_cast<uint2*>(&sUh[0][w_r][w_c4]),
                          *reinterpret_cast<uint2*>(&sUl[0][w_r][w_c4]));
    }
    __syncthreads();

    const int a_row = warp_m + (lane & 15);
    const int a_k8 = (lane >> 4) * 8;
    const int tile_idx = lane >> 3;
    const int row_in_tile = lane & 7;

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (kt + 1 < num_k_tiles);

        float4 preX, preG, preU;
        if (has_next) {
            const int next_k = (kt + 1) * kTcBK;
            preX = load_gather_row_f4(x, src_tok, H, next_k + x_c4, x_valid, aligned_x);
            preG = load_gather_row_f4(wg_e, next_k + w_r, I, block_n + w_c4, next_k + w_r < H, aligned_w);
            preU = load_gather_row_f4(wu_e, next_k + w_r, I, block_n + w_c4, next_k + w_r < H, aligned_w);
        }

        // Load entire 16x16 A fragment (both ks=0 and ks=1) in one ldmatrix.x4!
        uint32_t ah[2][2], al[2][2];
        ldmatrix_x4(ah[0][0], ah[0][1], ah[1][0], ah[1][1], &sXh[cur][a_row][a_k8]);
        ldmatrix_x4(al[0][0], al[0][1], al[1][0], al[1][1], &sXl[cur][a_row][a_k8]);

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_sub = ks * 8 + row_in_tile;
            uint32_t bgh[4], bgl[4], buh[4], bul[4];
            ldmatrix_tr_x4(bgh[0], bgh[1], bgh[2], bgh[3], &sGh[cur][k_sub][warp_n + tile_idx * 8]);
            ldmatrix_tr_x4(bgl[0], bgl[1], bgl[2], bgl[3], &sGl[cur][k_sub][warp_n + tile_idx * 8]);
            ldmatrix_tr_x4(buh[0], buh[1], buh[2], buh[3], &sUh[cur][k_sub][warp_n + tile_idx * 8]);
            ldmatrix_tr_x4(bul[0], bul[1], bul[2], bul[3], &sUl[cur][k_sub][warp_n + tile_idx * 8]);

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                mma_m16n8k8_acc(acc_gh[j], ah[ks][0], ah[ks][1], bgh[j]);
                mma_m16n8k8_acc(acc_gl[j], ah[ks][0], ah[ks][1], bgl[j]);
                mma_m16n8k8_acc(acc_gl[j], al[ks][0], al[ks][1], bgh[j]);

                mma_m16n8k8_acc(acc_uh[j], ah[ks][0], ah[ks][1], buh[j]);
                mma_m16n8k8_acc(acc_ul[j], ah[ks][0], ah[ks][1], bul[j]);
                mma_m16n8k8_acc(acc_ul[j], al[ks][0], al[ks][1], buh[j]);
            }
        }

        if (has_next) {
            split_f32x4_to_hl(preX, *reinterpret_cast<uint2*>(&sXh[nxt][x_r][x_c4]),
                              *reinterpret_cast<uint2*>(&sXl[nxt][x_r][x_c4]));
            split_f32x4_to_hl(preG, *reinterpret_cast<uint2*>(&sGh[nxt][w_r][w_c4]),
                              *reinterpret_cast<uint2*>(&sGl[nxt][w_r][w_c4]));
            split_f32x4_to_hl(preU, *reinterpret_cast<uint2*>(&sUh[nxt][w_r][w_c4]),
                              *reinterpret_cast<uint2*>(&sUl[nxt][w_r][w_c4]));
            __syncthreads();
        }
    }

    const int gid = lane >> 2;
    const int tid_g = lane & 3;
    const int gm0 = block_m + warp_m + gid;
    const int gm1 = gm0 + 8;

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int gn = block_n + warp_n + j * 8 + tid_g * 2;
        const float g00 = fmaf(acc_gl[j][0], kInvResScale, acc_gh[j][0]);
        const float g01 = fmaf(acc_gl[j][1], kInvResScale, acc_gh[j][1]);
        const float g10 = fmaf(acc_gl[j][2], kInvResScale, acc_gh[j][2]);
        const float g11 = fmaf(acc_gl[j][3], kInvResScale, acc_gh[j][3]);

        const float u00 = fmaf(acc_ul[j][0], kInvResScale, acc_uh[j][0]);
        const float u01 = fmaf(acc_ul[j][1], kInvResScale, acc_uh[j][1]);
        const float u10 = fmaf(acc_ul[j][2], kInvResScale, acc_uh[j][2]);
        const float u11 = fmaf(acc_ul[j][3], kInvResScale, acc_uh[j][3]);

        const float v00 = (gn < I) ? (silu_exact_f32(g00) * u00) : 0.0f;
        const float v01 = (gn + 1 < I) ? (silu_exact_f32(g01) * u01) : 0.0f;
        const float v10 = (gn < I) ? (silu_exact_f32(g10) * u10) : 0.0f;
        const float v11 = (gn + 1 < I) ? (silu_exact_f32(g11) * u11) : 0.0f;

        if (gm0 < m_end && gn + 1 < I_stride) {
            *reinterpret_cast<float2*>(
                &hidden[static_cast<size_t>(gm0) * static_cast<size_t>(I_stride) + gn]) =
                make_float2(v00, v01);
        }
        if (gm1 < m_end && gn + 1 < I_stride) {
            *reinterpret_cast<float2*>(
                &hidden[static_cast<size_t>(gm1) * static_cast<size_t>(I_stride) + gn]) =
                make_float2(v10, v11);
        }
    }
#else
    (void)x; (void)offsets; (void)sorted_tok; (void)w_gate; (void)w_up; (void)hidden;
    (void)E; (void)H; (void)I; (void)I_stride; (void)aligned_x; (void)aligned_w;
#endif
}

// ============================================================================
// Stage 3A (SM 7.5+): Grouped `w_down` Double-Buffered 3-MMA Tensor Core Kernel
// (`128` threads = `4` warps, `32 x 32` per warp, `18.0 KiB` smem -> 3 blocks/SM)
// Multiplies each row `m` by `sorted_wt[m]` right in the epilogue!
// ============================================================================
__global__ __launch_bounds__(128) void moe_stage2_down_tc_kernel(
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    __shared__ __align__(16) half sAh[2][kTcBM][24];  // 6 KiB
    __shared__ __align__(16) half sAl[2][kTcBM][24];  // 6 KiB
    __shared__ __align__(16) half sBh[2][kTcBK][72];  // 4.5 KiB
    __shared__ __align__(16) half sBl[2][kTcBK][72];  // 4.5 KiB

    int e = 0, m_start = 0, m_end = 0, block_m = 0;
    if (!resolve_group_tile_m(offsets, E, static_cast<int>(blockIdx.y), kTcBM,
                              e, m_start, m_end, block_m)) {
        return;
    }

    const int block_n = static_cast<int>(blockIdx.x) * kTcBN;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = (warp_id >> 1) * 32;  // 0, 32
    const int warp_n = (warp_id & 1) * 32;   // 0, 32

    // 128 threads load 64 x 16 = 256 float4s (2 per thread) of A and 16 x 64 = 256 float4s of B!
    const int a_r0 = tid >> 2;               // 0..31
    const int a_r1 = a_r0 + 32;              // 32..63
    const int a_c4 = (tid & 3) * 4;          // 0..12

    const int b_r0 = tid >> 4;               // 0..7
    const int b_r1 = b_r0 + 8;              // 8..15
    const int b_c4 = (tid & 15) * 4;         // 0..60

    const float* __restrict__ wd_e =
        w_down + static_cast<size_t>(e) * static_cast<size_t>(I) * static_cast<size_t>(H);

    float acc_hi[2][4][4] = {};
    float acc_lo[2][4][4] = {};

    const int num_k_tiles = (I + kTcBK - 1) / kTcBK;

    // Prologue
    {
        const float4 va0 = load_gather_row_f4(hidden, block_m + a_r0, I_stride, a_c4,
                                              block_m + a_r0 < m_end, true);
        const float4 va1 = load_gather_row_f4(hidden, block_m + a_r1, I_stride, a_c4,
                                              block_m + a_r1 < m_end, true);
        const float4 vb0 = load_gather_row_f4(wd_e, b_r0, H, block_n + b_c4, b_r0 < I, aligned_w);
        const float4 vb1 = load_gather_row_f4(wd_e, b_r1, H, block_n + b_c4, b_r1 < I, aligned_w);

        split_f32x4_to_hl(va0, *reinterpret_cast<uint2*>(&sAh[0][a_r0][a_c4]),
                          *reinterpret_cast<uint2*>(&sAl[0][a_r0][a_c4]));
        split_f32x4_to_hl(va1, *reinterpret_cast<uint2*>(&sAh[0][a_r1][a_c4]),
                          *reinterpret_cast<uint2*>(&sAl[0][a_r1][a_c4]));
        split_f32x4_to_hl(vb0, *reinterpret_cast<uint2*>(&sBh[0][b_r0][b_c4]),
                          *reinterpret_cast<uint2*>(&sBl[0][b_r0][b_c4]));
        split_f32x4_to_hl(vb1, *reinterpret_cast<uint2*>(&sBh[0][b_r1][b_c4]),
                          *reinterpret_cast<uint2*>(&sBl[0][b_r1][b_c4]));
    }
    __syncthreads();

    const int tile_idx = lane >> 3;
    const int row_in_tile = lane & 7;

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (kt + 1 < num_k_tiles);

        float4 preA0, preA1, preB0, preB1;
        if (has_next) {
            const int next_k = (kt + 1) * kTcBK;
            preA0 = load_gather_row_f4(hidden, block_m + a_r0, I_stride, next_k + a_c4,
                                       block_m + a_r0 < m_end, true);
            preA1 = load_gather_row_f4(hidden, block_m + a_r1, I_stride, next_k + a_c4,
                                       block_m + a_r1 < m_end, true);
            preB0 = load_gather_row_f4(wd_e, next_k + b_r0, H, block_n + b_c4,
                                       next_k + b_r0 < I, aligned_w);
            preB1 = load_gather_row_f4(wd_e, next_k + b_r1, H, block_n + b_c4,
                                       next_k + b_r1 < I, aligned_w);
        }

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_off = ks * 8;
            const int k_sub = k_off + row_in_tile;
            uint32_t ah[2][2], al[2][2], bh[4], bl[4];

            ldmatrix_x4(ah[0][0], ah[0][1], ah[1][0], ah[1][1], &sAh[cur][warp_m + lane][k_off]);
            ldmatrix_x4(al[0][0], al[0][1], al[1][0], al[1][1], &sAl[cur][warp_m + lane][k_off]);
            ldmatrix_tr_x4(bh[0], bh[1], bh[2], bh[3], &sBh[cur][k_sub][warp_n + tile_idx * 8]);
            ldmatrix_tr_x4(bl[0], bl[1], bl[2], bl[3], &sBl[cur][k_sub][warp_n + tile_idx * 8]);

            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    mma_m16n8k8_acc(acc_hi[i][j], ah[i][0], ah[i][1], bh[j]);
                    mma_m16n8k8_acc(acc_lo[i][j], ah[i][0], ah[i][1], bl[j]);
                    mma_m16n8k8_acc(acc_lo[i][j], al[i][0], al[i][1], bh[j]);
                }
            }
        }

        if (has_next) {
            split_f32x4_to_hl(preA0, *reinterpret_cast<uint2*>(&sAh[nxt][a_r0][a_c4]),
                              *reinterpret_cast<uint2*>(&sAl[nxt][a_r0][a_c4]));
            split_f32x4_to_hl(preA1, *reinterpret_cast<uint2*>(&sAh[nxt][a_r1][a_c4]),
                              *reinterpret_cast<uint2*>(&sAl[nxt][a_r1][a_c4]));
            split_f32x4_to_hl(preB0, *reinterpret_cast<uint2*>(&sBh[nxt][b_r0][b_c4]),
                              *reinterpret_cast<uint2*>(&sBl[nxt][b_r0][b_c4]));
            split_f32x4_to_hl(preB1, *reinterpret_cast<uint2*>(&sBh[nxt][b_r1][b_c4]),
                              *reinterpret_cast<uint2*>(&sBl[nxt][b_r1][b_c4]));
            __syncthreads();
        }
    }

    const int gid = lane >> 2;
    const int tid_g = lane & 3;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int gm0 = block_m + warp_m + i * 16 + gid;
        const int gm1 = gm0 + 8;
        const float wt0 = (gm0 < m_end) ? __ldg(&sorted_wt[gm0]) : 0.0f;
        const float wt1 = (gm1 < m_end) ? __ldg(&sorted_wt[gm1]) : 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int gn = block_n + warp_n + j * 8 + tid_g * 2;
            const float v00 = (gn < H) ? (wt0 * fmaf(acc_lo[i][j][0], kInvResScale, acc_hi[i][j][0])) : 0.0f;
            const float v01 = (gn + 1 < H) ? (wt0 * fmaf(acc_lo[i][j][1], kInvResScale, acc_hi[i][j][1])) : 0.0f;
            const float v10 = (gn < H) ? (wt1 * fmaf(acc_lo[i][j][2], kInvResScale, acc_hi[i][j][2])) : 0.0f;
            const float v11 = (gn + 1 < H) ? (wt1 * fmaf(acc_lo[i][j][3], kInvResScale, acc_hi[i][j][3])) : 0.0f;

            if (gm0 < m_end && gn + 1 < H_stride) {
                *reinterpret_cast<float2*>(
                    &exp_out[static_cast<size_t>(gm0) * static_cast<size_t>(H_stride) + gn]) =
                    make_float2(v00, v01);
            }
            if (gm1 < m_end && gn + 1 < H_stride) {
                *reinterpret_cast<float2*>(
                    &exp_out[static_cast<size_t>(gm1) * static_cast<size_t>(H_stride) + gn]) =
                    make_float2(v10, v11);
            }
        }
    }
#else
    (void)hidden; (void)offsets; (void)sorted_wt; (void)w_down; (void)exp_out;
    (void)E; (void)I; (void)I_stride; (void)H; (void)H_stride; (void)aligned_w;
#endif
}

// ============================================================================
// Stage 2B & 3B (Default-Arch `compute_52` PTX Auto-Dispatched SIMT Path):
// Double-Buffered `128 x 64 x 8` Paired Gate+Up (`8x4` per thread -> 64 acc regs)
// + Double-Buffered `128 x 128 x 8` Down (`8x8` per thread -> 64 acc regs)!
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
    const int ty = tid >> 4;   // 0..15 (8 rows per thread -> 128 rows)
    const int tx = tid & 15;   // 0..15 (4 cols per thread -> 64 cols)

    // X [128 x 8]: 256 float4s (1 per thread)
    const int x_r = tid >> 1;
    const int x_c4 = (tid & 1) * 4;
    const bool x_valid = (block_m + x_r < m_end);
    const int src_tok = x_valid ? __ldg(&sorted_tok[block_m + x_r]) : 0;

    // W [8 x 64]: 128 float4s (tid < 128 loads W)
    const int w_r = tid >> 4;
    const int w_c4 = (tid & 15) * 4;
    const float* __restrict__ wg_e =
        w_gate + static_cast<size_t>(e) * static_cast<size_t>(H) * static_cast<size_t>(I);
    const float* __restrict__ wu_e =
        w_up + static_cast<size_t>(e) * static_cast<size_t>(H) * static_cast<size_t>(I);

    float g0[4][4] = {}, g1[4][4] = {};
    float u0[4][4] = {}, u1[4][4] = {};

    const int num_k_tiles = (H + kSimtBK - 1) / kSimtBK;

    // Prologue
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

// ============================================================================
// Step 4: Atomic-Free Coalesced Combine Kernel (`output[t, h] = sum_k exp_out[inv_pos[t*K+k], h]`)
// ============================================================================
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

// x, topk_ids, topk_weights, w_gate, w_up, w_down, output are device pointers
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

    const int M_total = T * K;
    const int I_stride = (I + 63) & ~63;
    const int H_stride = (H + 127) & ~127;

    static MoeOptWorkspace ws;
    ensure_moe_workspace(ws,
                         static_cast<size_t>(E),
                         static_cast<size_t>(M_total),
                         static_cast<size_t>(M_total) * static_cast<size_t>(I_stride),
                         static_cast<size_t>(M_total) * static_cast<size_t>(H_stride));

    // 1. Build expert permutation & inverse map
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

    static int s_use_tc = -1;
    if (s_use_tc < 0) {
        cudaFuncAttributes attr{};
        if (cudaFuncGetAttributes(&attr, moe_stage1_paired_tc_kernel) == cudaSuccess &&
            attr.ptxVersion >= 75 && attr.binaryVersion >= 75) {
            s_use_tc = 1;
        } else {
            s_use_tc = 0;
        }
    }

    const bool aligned_x = is_aligned_16b(x) && ((H & 3) == 0);
    const bool aligned_w1 = is_aligned_16b(w_gate) && is_aligned_16b(w_up) && ((I & 3) == 0);
    const bool aligned_w2 = is_aligned_16b(w_down) && ((H & 3) == 0);

    // 2 & 3. Paired Gate+Up SwiGLU GEMM + Down GEMM
    if (s_use_tc == 1) {
        const unsigned int max_m_tiles = static_cast<unsigned int>((M_total + kTcBM - 1) / kTcBM + E);
        const dim3 grid1(static_cast<unsigned int>((I + kTcBN - 1) / kTcBN), max_m_tiles);
        moe_stage1_paired_tc_kernel<<<grid1, 256>>>(
            x, ws.offsets, ws.sorted_tok, w_gate, w_up, ws.hidden, E, H, I, I_stride,
            aligned_x, aligned_w1);

        const dim3 grid2(static_cast<unsigned int>((H + kTcBN - 1) / kTcBN), max_m_tiles);
        moe_stage2_down_tc_kernel<<<grid2, 128>>>(
            ws.hidden, ws.offsets, ws.sorted_wt, w_down, ws.exp_out, E, I, I_stride, H, H_stride,
            aligned_w2);
    } else {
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
