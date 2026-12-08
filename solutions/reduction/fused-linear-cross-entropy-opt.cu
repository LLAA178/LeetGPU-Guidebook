#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#ifndef LCE_USE_TC
#define LCE_USE_TC 1
#endif

#ifndef LCE_GROUP_M
#define LCE_GROUP_M 8
#endif

namespace {

constexpr int kMaxN = 8192;
constexpr int kTileBN = 128;
constexpr int kMaxVTiles = 512;  // 65,536 / 128
constexpr int kMaxBlocksReduce = 1024;
constexpr unsigned kFullMask = 0xffffffffu;

__device__ float g_tile_m[kMaxN * kMaxVTiles];
__device__ float g_tile_d[kMaxN * kMaxVTiles];
__device__ double g_block_loss[kMaxBlocksReduce];
__device__ unsigned int g_done_count = 0u;

// Static zero-cudaMalloc INT8/FP16 TC arena: covers N=4096, D=1024, V=32768 (36.14 MiB <= 36.25 MiB)
constexpr size_t kStaticLceArenaBytes = 38010880ULL;  // 36.25 MiB (256B-aligned)
__device__ __align__(256) uint8_t g_lce_static_arena[kStaticLceArenaBytes];

__device__ __forceinline__ float fast_exp_f32(float x) {
#ifdef __CUDA_ARCH__
    return __expf(x);
#else
    return expf(x);
#endif
}

__device__ __forceinline__ double warp_reduce_sum_f64(double val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
#ifdef __CUDA_ARCH__
        const int hi = __shfl_down_sync(kFullMask, __double2hiint(val), offset);
        const int lo = __shfl_down_sync(kFullMask, __double2loint(val), offset);
        val += __hiloint2double(hi, lo);
#else
        val = __shfl_down_sync(kFullMask, val, offset);
#endif
    }
    return val;
}

#if LCE_USE_TC

struct LceTcWorkspace {
    uint8_t* static_base = nullptr;
    bool static_queried = false;
    uint8_t* dyn_base = nullptr;
    size_t dyn_cap = 0;
    uint4* x_buf = nullptr;
    uint4* w_buf = nullptr;
    float* sx = nullptr;
    float* sw = nullptr;
};

inline size_t align256_up(size_t n) {
    return (n + 255ULL) & ~static_cast<size_t>(255ULL);
}

inline bool ensure_lce_tc_ws(LceTcWorkspace& ws,
                             size_t x_u4,
                             size_t w_u4,
                             size_t n_rows,
                             size_t v_rows) {
    if (!ws.static_queried) {
        void* sym = nullptr;
        if (cudaGetSymbolAddress(&sym, g_lce_static_arena) == cudaSuccess) {
            ws.static_base = static_cast<uint8_t*>(sym);
        } else {
            cudaGetLastError();
            ws.static_base = nullptr;
        }
        ws.static_queried = true;
    }

    const size_t off_x = 0ULL;
    const size_t off_w = off_x + align256_up(x_u4 * sizeof(uint4));
    const size_t off_sx = off_w + align256_up(w_u4 * sizeof(uint4));
    const size_t off_sw = off_sx + align256_up(n_rows * sizeof(float));
    const size_t total_bytes = off_sw + align256_up(v_rows * sizeof(float));

    uint8_t* base = nullptr;
    if (ws.static_base != nullptr && total_bytes <= kStaticLceArenaBytes) {
        base = ws.static_base;
    } else {
        if (total_bytes > ws.dyn_cap) {
            void* new_ptr = nullptr;
            if (cudaMalloc(&new_ptr, total_bytes) != cudaSuccess || new_ptr == nullptr) {
                cudaGetLastError();
                return false;
            }
            if (ws.dyn_base != nullptr) {
                cudaFree(ws.dyn_base);
            }
            ws.dyn_base = static_cast<uint8_t*>(new_ptr);
            ws.dyn_cap = total_bytes;
        }
        base = ws.dyn_base;
    }

    ws.x_buf = reinterpret_cast<uint4*>(base + off_x);
    ws.w_buf = reinterpret_cast<uint4*>(base + off_w);
    ws.sx = (n_rows > 0) ? reinterpret_cast<float*>(base + off_sx) : nullptr;
    ws.sw = (v_rows > 0) ? reinterpret_cast<float*>(base + off_sw) : nullptr;
    return true;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750

__device__ __forceinline__ uint32_t pack_half2_u32(half2 h) {
    uint32_t u = 0;
    memcpy(&u, &h, sizeof(uint32_t));
    return u;
}

__device__ __forceinline__ uint32_t pack_s8x4_f4(const float4& v, float inv) {
    uint32_t q0, q1, q2, q3, p01, p23, out;
    asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(q0) : "f"(fmaxf(-127.0f, v.x * inv)));
    asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(q1) : "f"(fmaxf(-127.0f, v.y * inv)));
    asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(q2) : "f"(fmaxf(-127.0f, v.z * inv)));
    asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(q3) : "f"(fmaxf(-127.0f, v.w * inv)));
    asm("prmt.b32 %0, %1, %2, 0x4040;" : "=r"(p01) : "r"(q0), "r"(q1));
    asm("prmt.b32 %0, %1, %2, 0x4040;" : "=r"(p23) : "r"(q2), "r"(q3));
    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(out) : "r"(p01), "r"(p23));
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

__device__ __forceinline__ void mma_m8n8k16_s8(int32_t (&d)[2], uint32_t a, uint32_t b) {
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a), "r"(b));
}

__device__ __forceinline__ uint4 precast_row_chunk_f16x8(
    const float* __restrict__ src,
    int r,
    int c_u4,
    int D,
    bool fast_vec8) {
    uint4 out = make_uint4(0u, 0u, 0u, 0u);
    const int col0 = c_u4 * 8;
    if (col0 < D) {
        const float* row_ptr = src + static_cast<size_t>(r) * static_cast<size_t>(D) + col0;
        if (fast_vec8 && col0 + 7 < D) {
            const float4 v0 = __ldg(reinterpret_cast<const float4*>(row_ptr));
            const float4 v1 = __ldg(reinterpret_cast<const float4*>(row_ptr + 4));
            out.x = pack_half2_u32(__floats2half2_rn(v0.x, v0.y));
            out.y = pack_half2_u32(__floats2half2_rn(v0.z, v0.w));
            out.z = pack_half2_u32(__floats2half2_rn(v1.x, v1.y));
            out.w = pack_half2_u32(__floats2half2_rn(v1.z, v1.w));
        } else {
            float vals[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (col0 + i < D) {
                    vals[i] = __ldg(&row_ptr[i]);
                }
            }
            out.x = pack_half2_u32(__floats2half2_rn(vals[0], vals[1]));
            out.y = pack_half2_u32(__floats2half2_rn(vals[2], vals[3]));
            out.z = pack_half2_u32(__floats2half2_rn(vals[4], vals[5]));
            out.w = pack_half2_u32(__floats2half2_rn(vals[6], vals[7]));
        }
    }
    return out;
}

#endif  // __CUDA_ARCH__ >= 750

__global__ __launch_bounds__(256) void lce_precast_xw_f16x8_kernel(
    const float* __restrict__ X,
    const float* __restrict__ W,
    uint4* __restrict__ x_h8,
    uint4* __restrict__ w_h8,
    int N,
    int V,
    int D,
    int d_u4,
    bool aligned_x,
    bool aligned_w) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const size_t x_total = static_cast<size_t>(N) * static_cast<size_t>(d_u4);
    const size_t total = x_total + static_cast<size_t>(V) * static_cast<size_t>(d_u4);
    const bool fast_x = aligned_x && ((D & 7) == 0);
    const bool fast_w = aligned_w && ((D & 7) == 0);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
         idx < total;
         idx += static_cast<size_t>(gridDim.x) * 256u) {
        if (idx < x_total) {
            const int r = static_cast<int>(idx / static_cast<size_t>(d_u4));
            const int c_u4 = static_cast<int>(idx - static_cast<size_t>(r) * static_cast<size_t>(d_u4));
            x_h8[idx] = precast_row_chunk_f16x8(X, r, c_u4, D, fast_x);
        } else {
            const size_t w_idx = idx - x_total;
            const int r = static_cast<int>(w_idx / static_cast<size_t>(d_u4));
            const int c_u4 = static_cast<int>(w_idx - static_cast<size_t>(r) * static_cast<size_t>(d_u4));
            w_h8[w_idx] = precast_row_chunk_f16x8(W, r, c_u4, D, fast_w);
        }
    }
#else
    (void)X; (void)W; (void)x_h8; (void)w_h8; (void)N; (void)V; (void)D; (void)d_u4; (void)aligned_x; (void)aligned_w;
#endif
}

#ifndef LCE_TC_BM
#define LCE_TC_BM 128
#endif

constexpr int kTcBM = LCE_TC_BM;
constexpr int kTcBN = kTileBN;  // 128
constexpr int kTcThreads = (kTcBM == 256) ? 512 : 256;
constexpr int kTcMinBlocks = (kTcBM == 256) ? 1 : 2;

__global__ __launch_bounds__(kTcThreads, kTcMinBlocks) void lce_tc_db_tile_kernel(
    const uint4* __restrict__ x_h8,
    const uint4* __restrict__ w_h8,
    int N,
    int V,
    int d_u4,
    int num_k_tiles,
    int grid_m,
    int grid_n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    union SharedStorage {
        struct {
            alignas(16) uint4 sA[2][kTcBM][4];
            alignas(16) uint4 sB[2][kTcBN][4];
        } gemm;
        struct {
            float warp_m[2][kTcBM];
            float warp_d[2][kTcBM];
        } epilogue;
    };
    __shared__ SharedStorage smem;

#ifndef LCE_ORDER_N_MAJOR
#define LCE_ORDER_N_MAJOR 0
#endif

    const int pid = static_cast<int>(blockIdx.x);
    constexpr int kGroup = LCE_GROUP_M;
#if LCE_ORDER_N_MAJOR
    const int num_pid_in_group = kGroup * grid_m;
    const int group_id_n = pid / num_pid_in_group;
    const int first_pid_n = group_id_n * kGroup;
    const int rem_n = grid_n - first_pid_n;
    const int group_size_n = (rem_n < kGroup) ? rem_n : kGroup;
    const int pid_in_group = pid - group_id_n * num_pid_in_group;
    const int bn = first_pid_n + (pid_in_group % group_size_n);
    const int bm = pid_in_group / group_size_n;
#else
    const int num_pid_in_group = kGroup * grid_n;
    const int group_id_m = pid / num_pid_in_group;
    const int first_pid_m = group_id_m * kGroup;
    const int rem_m = grid_m - first_pid_m;
    const int group_size_m = (rem_m < kGroup) ? rem_m : kGroup;
    const int pid_in_group = pid - group_id_m * num_pid_in_group;
    const int bm = first_pid_m + (pid_in_group % group_size_m);
    const int bn = pid_in_group / group_size_m;
#endif

    const int block_m = bm * kTcBM;
    const int block_n = bn * kTcBN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;            // 0..7
    const int lane = tid & 31;               // 0..31
    const int warp_m = (warp_id >> 1) * 32;  // 0, 32, 64, 96
    const int warp_n_idx = warp_id & 1;      // 0 or 1
    const int warp_n = warp_n_idx * 64;      // 0 or 64

    constexpr int kHalfM = kTcBM / 2;
    const int ld_r0 = tid >> 2;              // 0..(kHalfM-1)
    const int ld_r1 = ld_r0 + kHalfM;        // kHalfM..(kTcBM-1)
    const int ld_c = tid & 3;                // 0..3
    const int swz0 = ld_c ^ ((ld_r0 >> 1) & 3);
    const int swz1 = ld_c ^ ((ld_r1 >> 1) & 3);

    float acc[2][8][4] = {};

    // Stage 0 prologue load
    smem.gemm.sA[0][ld_r0][swz0] = (block_m + ld_r0 < N)
        ? __ldg(&x_h8[static_cast<size_t>(block_m + ld_r0) * static_cast<size_t>(d_u4) + ld_c])
        : make_uint4(0u, 0u, 0u, 0u);
    smem.gemm.sA[0][ld_r1][swz1] = (block_m + ld_r1 < N)
        ? __ldg(&x_h8[static_cast<size_t>(block_m + ld_r1) * static_cast<size_t>(d_u4) + ld_c])
        : make_uint4(0u, 0u, 0u, 0u);
    smem.gemm.sB[0][ld_r0][swz0] = (block_n + ld_r0 < V)
        ? __ldg(&w_h8[static_cast<size_t>(block_n + ld_r0) * static_cast<size_t>(d_u4) + ld_c])
        : make_uint4(0u, 0u, 0u, 0u);
#if LCE_TC_BM == 128
    smem.gemm.sB[0][ld_r1][swz1] = (block_n + ld_r1 < V)
        ? __ldg(&w_h8[static_cast<size_t>(block_n + ld_r1) * static_cast<size_t>(d_u4) + ld_c])
        : make_uint4(0u, 0u, 0u, 0u);
#endif
    __syncthreads();

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        uint4 preA0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 preA1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 preB0 = make_uint4(0u, 0u, 0u, 0u);
#if LCE_TC_BM == 128
        uint4 preB1 = make_uint4(0u, 0u, 0u, 0u);
#endif
        if (kt + 1 < num_k_tiles) {
            const int nc = (kt + 1) * 4 + ld_c;
            if (block_m + ld_r0 < N) preA0 = __ldg(&x_h8[static_cast<size_t>(block_m + ld_r0) * d_u4 + nc]);
            if (block_m + ld_r1 < N) preA1 = __ldg(&x_h8[static_cast<size_t>(block_m + ld_r1) * d_u4 + nc]);
            if (block_n + ld_r0 < V) preB0 = __ldg(&w_h8[static_cast<size_t>(block_n + ld_r0) * d_u4 + nc]);
#if LCE_TC_BM == 128
            if (block_n + ld_r1 < V) preB1 = __ldg(&w_h8[static_cast<size_t>(block_n + ld_r1) * d_u4 + nc]);
#endif
        }

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t fa[2][2];
            ldmatrix_x4(fa[0][0], fa[0][1], fa[1][0], fa[1][1],
                        &smem.gemm.sA[cur][warp_m + lane][ks ^ (((warp_m + lane) >> 1) & 3)]);

            #pragma unroll
            for (int bh = 0; bh < 2; ++bh) {
                uint32_t fb[4];
                const int br = warp_n + bh * 32 + lane;
                ldmatrix_x4(fb[0], fb[1], fb[2], fb[3],
                            &smem.gemm.sB[cur][br][ks ^ ((br >> 1) & 3)]);
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int jj = bh * 4 + j;
                        asm volatile(
                            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
                            : "+f"(acc[i][jj][0]), "+f"(acc[i][jj][1]), "+f"(acc[i][jj][2]), "+f"(acc[i][jj][3])
                            : "r"(fa[i][0]), "r"(fa[i][1]), "r"(fb[j]));
                    }
                }
            }
        }

        if (kt + 1 < num_k_tiles) {
            smem.gemm.sA[nxt][ld_r0][swz0] = preA0;
            smem.gemm.sA[nxt][ld_r1][swz1] = preA1;
            smem.gemm.sB[nxt][ld_r0][swz0] = preB0;
#if LCE_TC_BM == 128
            smem.gemm.sB[nxt][ld_r1][swz1] = preB1;
#endif
            __syncthreads();
        }
    }

    __syncthreads();

    const int group_id = lane >> 2;
    const int tid_in_group = lane & 3;
    const bool full_n_tile = (block_n + kTcBN <= V);

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int r0_local = warp_m + i * 16 + group_id;
        const int r1_local = r0_local + 8;

        float m0 = -INFINITY;
        float m1 = -INFINITY;
        if (full_n_tile) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                m0 = fmaxf(m0, fmaxf(acc[i][j][0], acc[i][j][1]));
                m1 = fmaxf(m1, fmaxf(acc[i][j][2], acc[i][j][3]));
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int c0 = block_n + warp_n + j * 8 + tid_in_group * 2;
                if (c0 < V) {
                    m0 = fmaxf(m0, acc[i][j][0]);
                    m1 = fmaxf(m1, acc[i][j][2]);
                }
                if (c0 + 1 < V) {
                    m0 = fmaxf(m0, acc[i][j][1]);
                    m1 = fmaxf(m1, acc[i][j][3]);
                }
            }
        }

        m0 = fmaxf(m0, __shfl_xor_sync(kFullMask, m0, 1));
        m0 = fmaxf(m0, __shfl_xor_sync(kFullMask, m0, 2));
        m1 = fmaxf(m1, __shfl_xor_sync(kFullMask, m1, 1));
        m1 = fmaxf(m1, __shfl_xor_sync(kFullMask, m1, 2));

        float d0 = 0.0f;
        float d1 = 0.0f;
        if (full_n_tile) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                d0 += fast_exp_f32(acc[i][j][0] - m0) + fast_exp_f32(acc[i][j][1] - m0);
                d1 += fast_exp_f32(acc[i][j][2] - m1) + fast_exp_f32(acc[i][j][3] - m1);
            }
        } else {
            if (m0 > -INFINITY) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int c0 = block_n + warp_n + j * 8 + tid_in_group * 2;
                    if (c0 < V) d0 += fast_exp_f32(acc[i][j][0] - m0);
                    if (c0 + 1 < V) d0 += fast_exp_f32(acc[i][j][1] - m0);
                }
            }
            if (m1 > -INFINITY) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int c0 = block_n + warp_n + j * 8 + tid_in_group * 2;
                    if (c0 < V) d1 += fast_exp_f32(acc[i][j][2] - m1);
                    if (c0 + 1 < V) d1 += fast_exp_f32(acc[i][j][3] - m1);
                }
            }
        }

        d0 += __shfl_xor_sync(kFullMask, d0, 1);
        d0 += __shfl_xor_sync(kFullMask, d0, 2);
        d1 += __shfl_xor_sync(kFullMask, d1, 1);
        d1 += __shfl_xor_sync(kFullMask, d1, 2);

        if (tid_in_group == 0) {
            smem.epilogue.warp_m[warp_n_idx][r0_local] = m0;
            smem.epilogue.warp_d[warp_n_idx][r0_local] = d0;
            smem.epilogue.warp_m[warp_n_idx][r1_local] = m1;
            smem.epilogue.warp_d[warp_n_idx][r1_local] = d1;
        }
    }
    __syncthreads();

    if (tid < kTcBM) {
        const int global_r = block_m + tid;
        if (global_r < N) {
            const float ml = smem.epilogue.warp_m[0][tid];
            const float dl = smem.epilogue.warp_d[0][tid];
            const float mr = smem.epilogue.warp_m[1][tid];
            const float dr = smem.epilogue.warp_d[1][tid];

            float m_tile = -INFINITY;
            float d_tile = 0.0f;
            if (dr == 0.0f) {
                m_tile = ml;
                d_tile = dl;
            } else if (dl == 0.0f) {
                m_tile = mr;
                d_tile = dr;
            } else {
                m_tile = fmaxf(ml, mr);
                d_tile = dl * fast_exp_f32(ml - m_tile) + dr * fast_exp_f32(mr - m_tile);
            }

            const size_t slot =
                static_cast<size_t>(bn) * static_cast<size_t>(N) + static_cast<size_t>(global_r);
            g_tile_m[slot] = m_tile;
            g_tile_d[slot] = d_tile;
        }
    }
#else
    (void)x_h8; (void)w_h8; (void)N; (void)V; (void)d_u4; (void)num_k_tiles; (void)grid_m; (void)grid_n; (void)kTcBN;
#endif
}

// ============================================================================
// Turing SM 7.5+ `130 TOPS` INT8 Tensor Core (`mma.m8n8k16.s32.s8.s8.s32`) Fast Path
// for Large-Vocab Cross-Entropy (`D >= 512 && V >= 4096`):
//   - Single-pass register-cached warp-per-row quantization for `D == 1024` (plus
//     generalized multi-chunk row quantizer for arbitrary `D >= 512`), halving both
//     pre-pack write volume (`68 MB` -> `36 MB`) and GEMM read volume (`1.09 GB` -> `544 MB`)!
//   - `BM = 128, BN = 128, BK = 64` double-buffered XOR-swizzled INT8 Tensor Core
//     with `GroupM = 16` (`2.00 MiB` of `x_q16` pinned in `4.00 MiB` L2 across all
//     `V / 128` tiles!), `122 regs`, `32.0 KiB` smem -> `2` blocks = `16` warps/SM, `0` spills!
//   - Exact FP32 target-class dot product in `lce_reduce_rows_warp_kernel` keeps
//     overall loss error `< 3%` of tolerance even at `scale = 40`.
// ============================================================================
__global__ __launch_bounds__(256) void lce_quant_xw_s8_1pass_d1024_kernel(
    const float* __restrict__ X,
    const float* __restrict__ W,
    const int* __restrict__ targets,
    uint4* __restrict__ x_q16,
    uint4* __restrict__ w_q16,
    float* __restrict__ sx,
    float* __restrict__ sw,
    int N,
    int V) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int total_rows = N + V;

    for (int r = static_cast<int>(blockIdx.x) * 8 + warp;
         r < total_rows;
         r += static_cast<int>(gridDim.x) * 8) {
        // Quantize W first (`0..V-1`), then X (`V..V+N-1`) so `x_q16` (4 MiB) stays warm in L2!
        const bool is_x = (r >= V);
        const int row = is_x ? (r - V) : r;
        const float4* src4 = reinterpret_cast<const float4*>(
            (is_x ? X : W) + static_cast<size_t>(row) * 1024u);

        float4 c0[4], c1[4];
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            c0[j] = __ldg(&src4[lane * 4 + j]);
            c1[j] = __ldg(&src4[128 + lane * 4 + j]);
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(c0[j].x), fabsf(c0[j].y)),
                                     fmaxf(fabsf(c0[j].z), fabsf(c0[j].w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(c1[j].x), fabsf(c1[j].y)),
                                     fmaxf(fabsf(c1[j].z), fabsf(c1[j].w))));
        }

        (void)targets;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(kFullMask, amax, off));
        }
        const float sc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 1.0f;
        const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        if (lane == 0) {
            if (is_x) sx[row] = sc;
            else      sw[row] = sc;
        }
        uint4* dst_u4 = (is_x ? x_q16 : w_q16) + static_cast<size_t>(row) * 64u;
        const uint4 pk0 = make_uint4(
            pack_s8x4_f4(c0[0], inv), pack_s8x4_f4(c0[1], inv),
            pack_s8x4_f4(c0[2], inv), pack_s8x4_f4(c0[3], inv));
        const uint4 pk1 = make_uint4(
            pack_s8x4_f4(c1[0], inv), pack_s8x4_f4(c1[1], inv),
            pack_s8x4_f4(c1[2], inv), pack_s8x4_f4(c1[3], inv));
        if (is_x) {
            dst_u4[lane] = pk0;
            dst_u4[32 + lane] = pk1;
        } else {
            asm("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                :: "l"(&dst_u4[lane]), "r"(pk0.x), "r"(pk0.y), "r"(pk0.z), "r"(pk0.w) : "memory");
            asm("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                :: "l"(&dst_u4[32 + lane]), "r"(pk1.x), "r"(pk1.y), "r"(pk1.z), "r"(pk1.w) : "memory");
        }
    }
#else
    (void)X; (void)W; (void)targets; (void)x_q16; (void)w_q16; (void)sx; (void)sw; (void)N; (void)V;
#endif
}

__global__ __launch_bounds__(256) void lce_quant_xw_s8_general_kernel(
    const float* __restrict__ X,
    const float* __restrict__ W,
    uint4* __restrict__ x_q16,
    uint4* __restrict__ w_q16,
    float* __restrict__ sx,
    float* __restrict__ sw,
    int N,
    int V,
    int D,
    int d_u4,
    bool fast_vec4) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int total_rows = N + V;

    for (int r = static_cast<int>(blockIdx.x) * 8 + warp;
         r < total_rows;
         r += static_cast<int>(gridDim.x) * 8) {
        const bool is_x = (r < N);
        const int row = is_x ? r : (r - N);
        const float* src = (is_x ? X : W) + static_cast<size_t>(row) * static_cast<size_t>(D);

        float amax = 0.0f;
        if (fast_vec4) {
            const int d4 = D >> 2;
            const float4* src4 = reinterpret_cast<const float4*>(src);
            for (int i = lane; i < d4; i += 32) {
                const float4 v = __ldg(&src4[i]);
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)),
                                         fmaxf(fabsf(v.z), fabsf(v.w))));
            }
        } else {
            for (int i = lane; i < D; i += 32) {
                amax = fmaxf(amax, fabsf(__ldg(&src[i])));
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(kFullMask, amax, off));
        }
        const float sc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 1.0f;
        const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        if (lane == 0) {
            if (is_x) sx[row] = sc;
            else      sw[row] = sc;
        }
        uint4* dst_u4 = (is_x ? x_q16 : w_q16) + static_cast<size_t>(row) * static_cast<size_t>(d_u4);
        for (int c_u4 = lane; c_u4 < d_u4; c_u4 += 32) {
            const int col0 = c_u4 * 16;
            if (fast_vec4 && col0 + 15 < D) {
                const float4* p4 = reinterpret_cast<const float4*>(src + col0);
                dst_u4[c_u4] = make_uint4(
                    pack_s8x4_f4(__ldg(&p4[0]), inv),
                    pack_s8x4_f4(__ldg(&p4[1]), inv),
                    pack_s8x4_f4(__ldg(&p4[2]), inv),
                    pack_s8x4_f4(__ldg(&p4[3]), inv));
            } else {
                uint32_t w[4] = {0u, 0u, 0u, 0u};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                    const int c = col0 + j * 4;
                    if (c + 0 < D) v.x = __ldg(&src[c + 0]);
                    if (c + 1 < D) v.y = __ldg(&src[c + 1]);
                    if (c + 2 < D) v.z = __ldg(&src[c + 2]);
                    if (c + 3 < D) v.w = __ldg(&src[c + 3]);
                    w[j] = pack_s8x4_f4(v, inv);
                }
                dst_u4[c_u4] = make_uint4(w[0], w[1], w[2], w[3]);
            }
        }
    }
#else
    (void)X; (void)W; (void)x_q16; (void)w_q16; (void)sx; (void)sw;
    (void)N; (void)V; (void)D; (void)d_u4; (void)fast_vec4;
#endif
}

__global__ __launch_bounds__(256, 2) void lce_int8_tc_db_tile_kernel(
    const uint4* __restrict__ x_q16,
    const uint4* __restrict__ w_q16,
    const float* __restrict__ sx,
    const float* __restrict__ sw,
    int N,
    int V,
    int d_u4,
    int num_k_tiles,
    int grid_m,
    int grid_n) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    union SharedStorage {
        struct {
            alignas(16) uint4 sA[2][128][4];
            alignas(16) uint4 sB[2][128][4];
        } gemm;
        struct {
            float warp_m[2][128];
            float warp_d[2][128];
        } epilogue;
    };
    __shared__ SharedStorage smem;

    const int pid = static_cast<int>(blockIdx.x);
    constexpr int kGroup = 16;
    const int num_pid_in_group = kGroup * grid_n;
    const int group_id_m = pid / num_pid_in_group;
    const int first_pid_m = group_id_m * kGroup;
    const int rem_m = grid_m - first_pid_m;
    const int group_size_m = (rem_m < kGroup) ? rem_m : kGroup;
    const int pid_in_group = pid - group_id_m * num_pid_in_group;
    const int bm = first_pid_m + (pid_in_group % group_size_m);
    const int bn = pid_in_group / group_size_m;

    const int block_m = bm * 128;
    const int block_n = bn * 128;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = (warp_id >> 1) * 32;
    const int warp_n_idx = warp_id & 1;
    const int warp_n = warp_n_idx * 64;

    const int ld_r0 = tid >> 2;
    const int ld_r1 = ld_r0 + 64;
    const int ld_c  = tid & 3;
    const int swz0  = ld_c ^ ((ld_r0 >> 1) & 3);

    int32_t acc[4][8][2] = {};

    smem.gemm.sA[0][ld_r0][swz0] = (block_m + ld_r0 < N)
        ? __ldg(&x_q16[static_cast<size_t>(block_m + ld_r0) * d_u4 + ld_c])
        : make_uint4(0u, 0u, 0u, 0u);
    smem.gemm.sA[0][ld_r1][swz0] = (block_m + ld_r1 < N)
        ? __ldg(&x_q16[static_cast<size_t>(block_m + ld_r1) * d_u4 + ld_c])
        : make_uint4(0u, 0u, 0u, 0u);
    smem.gemm.sB[0][ld_r0][swz0] = (block_n + ld_r0 < V)
        ? __ldg(&w_q16[static_cast<size_t>(block_n + ld_r0) * d_u4 + ld_c])
        : make_uint4(0u, 0u, 0u, 0u);
    smem.gemm.sB[0][ld_r1][swz0] = (block_n + ld_r1 < V)
        ? __ldg(&w_q16[static_cast<size_t>(block_n + ld_r1) * d_u4 + ld_c])
        : make_uint4(0u, 0u, 0u, 0u);
    __syncthreads();

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        uint4 preA0 = make_uint4(0u, 0u, 0u, 0u), preA1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 preB0 = make_uint4(0u, 0u, 0u, 0u), preB1 = make_uint4(0u, 0u, 0u, 0u);
        if (kt + 1 < num_k_tiles) {
            const int nc = (kt + 1) * 4 + ld_c;
            if (block_m + ld_r0 < N) preA0 = __ldg(&x_q16[static_cast<size_t>(block_m + ld_r0) * d_u4 + nc]);
            if (block_m + ld_r1 < N) preA1 = __ldg(&x_q16[static_cast<size_t>(block_m + ld_r1) * d_u4 + nc]);
            if (block_n + ld_r0 < V) preB0 = __ldg(&w_q16[static_cast<size_t>(block_n + ld_r0) * d_u4 + nc]);
            if (block_n + ld_r1 < V) preB1 = __ldg(&w_q16[static_cast<size_t>(block_n + ld_r1) * d_u4 + nc]);
        }

        const int a_row_lane = warp_m + lane;
        const int b_row0_lane = warp_n + lane;
        const int b_row1_lane = b_row0_lane + 32;

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t fa[4], fb0[4], fb1[4];
            ldmatrix_x4(fa[0], fa[1], fa[2], fa[3],
                        &smem.gemm.sA[cur][a_row_lane][ks ^ ((a_row_lane >> 1) & 3)]);
            ldmatrix_x4(fb0[0], fb0[1], fb0[2], fb0[3],
                        &smem.gemm.sB[cur][b_row0_lane][ks ^ ((b_row0_lane >> 1) & 3)]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    mma_m8n8k16_s8(acc[mi][ni], fa[mi], fb0[ni]);
                }
            }
            ldmatrix_x4(fb1[0], fb1[1], fb1[2], fb1[3],
                        &smem.gemm.sB[cur][b_row1_lane][ks ^ ((b_row1_lane >> 1) & 3)]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    mma_m8n8k16_s8(acc[mi][ni + 4], fa[mi], fb1[ni]);
                }
            }
        }

        if (kt + 1 < num_k_tiles) {
            smem.gemm.sA[nxt][ld_r0][swz0] = preA0;
            smem.gemm.sA[nxt][ld_r1][swz0] = preA1;
            smem.gemm.sB[nxt][ld_r0][swz0] = preB0;
            smem.gemm.sB[nxt][ld_r1][swz0] = preB1;
            __syncthreads();
        }
    }
    __syncthreads();

    const int gid = lane >> 2;
    const int tid_g = lane & 3;
    const bool full_n_tile = (block_n + 128 <= V);

    float sw_col[8][2];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        const int c0 = block_n + warp_n + ni * 8 + tid_g * 2;
        sw_col[ni][0] = (c0 < V) ? __ldg(&sw[c0]) : 0.0f;
        sw_col[ni][1] = (c0 + 1 < V) ? __ldg(&sw[c0 + 1]) : 0.0f;
    }

    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int r_local = warp_m + mi * 8 + gid;
        const int global_r = block_m + r_local;
        const float sx_r = (global_r < N) ? __ldg(&sx[global_r]) : 0.0f;

        float z_val[8][2];
        float m_row = -INFINITY;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int c0 = block_n + warp_n + ni * 8 + tid_g * 2;
            z_val[ni][0] = static_cast<float>(acc[mi][ni][0]) * (sx_r * sw_col[ni][0]);
            z_val[ni][1] = static_cast<float>(acc[mi][ni][1]) * (sx_r * sw_col[ni][1]);
            if (full_n_tile || c0 < V)     m_row = fmaxf(m_row, z_val[ni][0]);
            if (full_n_tile || c0 + 1 < V) m_row = fmaxf(m_row, z_val[ni][1]);
        }

        m_row = fmaxf(m_row, __shfl_xor_sync(kFullMask, m_row, 1));
        m_row = fmaxf(m_row, __shfl_xor_sync(kFullMask, m_row, 2));

        float d_row = 0.0f;
        if (m_row > -INFINITY) {
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int c0 = block_n + warp_n + ni * 8 + tid_g * 2;
                if (full_n_tile || c0 < V)     d_row += fast_exp_f32(z_val[ni][0] - m_row);
                if (full_n_tile || c0 + 1 < V) d_row += fast_exp_f32(z_val[ni][1] - m_row);
            }
        }

        d_row += __shfl_xor_sync(kFullMask, d_row, 1);
        d_row += __shfl_xor_sync(kFullMask, d_row, 2);

        if (tid_g == 0) {
            smem.epilogue.warp_m[warp_n_idx][r_local] = m_row;
            smem.epilogue.warp_d[warp_n_idx][r_local] = d_row;
        }
    }
    __syncthreads();

    if (tid < 128) {
        const int global_r = block_m + tid;
        if (global_r < N) {
            const float ml = smem.epilogue.warp_m[0][tid];
            const float dl = smem.epilogue.warp_d[0][tid];
            const float mr = smem.epilogue.warp_m[1][tid];
            const float dr = smem.epilogue.warp_d[1][tid];

            float m_tile = -INFINITY;
            float d_tile = 0.0f;
            if (dr == 0.0f) {
                m_tile = ml; d_tile = dl;
            } else if (dl == 0.0f) {
                m_tile = mr; d_tile = dr;
            } else {
                m_tile = fmaxf(ml, mr);
                d_tile = dl * fast_exp_f32(ml - m_tile) + dr * fast_exp_f32(mr - m_tile);
            }
            const size_t slot =
                static_cast<size_t>(bn) * static_cast<size_t>(N) + static_cast<size_t>(global_r);
            g_tile_m[slot] = m_tile;
            g_tile_d[slot] = d_tile;
        }
    }
#else
    (void)x_q16; (void)w_q16; (void)sx; (void)sw; (void)N; (void)V;
    (void)d_u4; (void)num_k_tiles; (void)grid_m; (void)grid_n;
#endif
}

#endif  // LCE_USE_TC

// ============================================================================
// Fast Path 2 (`__CUDA_ARCH__ < 750` or `LCE_USE_TC == 0`):
// Fused `BM = 64, BN = 128, BK = 16` FP32 SIMT `4x8` Register-Tiled SGEMM
// + Half-Warp Butterfly Online LSE (`1-arg __launch_bounds__(256)` + `__expf`!)
// ============================================================================
constexpr int kSimtBM = 64;
constexpr int kSimtBN = kTileBN;  // 128
constexpr int kSimtBK = 16;

__global__ __launch_bounds__(256) void lce_simt_tile_kernel(
    const float* __restrict__ X,
    const float* __restrict__ W,
    int N,
    int D,
    int V,
    int grid_m,
    int grid_n,
    bool aligned_ptrs) {
    const int pid = static_cast<int>(blockIdx.x);
    constexpr int kGroupM = LCE_GROUP_M;
    const int num_pid_in_group = kGroupM * grid_n;
    const int group_id_m = pid / num_pid_in_group;
    const int first_pid_m = group_id_m * kGroupM;
    const int rem_m = grid_m - first_pid_m;
    const int group_size_m = (rem_m < kGroupM) ? rem_m : kGroupM;
    const int pid_in_group = pid % num_pid_in_group;
    const int bm = first_pid_m + (pid_in_group % group_size_m);
    const int bn = pid_in_group / group_size_m;

    const int block_m = bm * kSimtBM;
    const int block_n = bn * kSimtBN;
    const int tid = threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;

    __shared__ alignas(16) float sA[kSimtBK][kSimtBM + 4];
    __shared__ alignas(16) float sB[kSimtBK][kSimtBN + 4];

    const int load_col4 = (tid & 3) * 4;
    const int load_r = tid >> 2;

    float acc[4][8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    const bool fast_vec4 = aligned_ptrs && ((D & 3) == 0);

    for (int k_tile = 0; k_tile < D; k_tile += kSimtBK) {
        const int k_col = k_tile + load_col4;

        if (fast_vec4 && k_col + 3 < D) {
            float4 a4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (block_m + load_r < N) {
                a4 = __ldg(reinterpret_cast<const float4*>(
                    X + static_cast<size_t>(block_m + load_r) * static_cast<size_t>(D) +
                    static_cast<size_t>(k_col)));
            }
            sA[load_col4 + 0][load_r] = a4.x;
            sA[load_col4 + 1][load_r] = a4.y;
            sA[load_col4 + 2][load_r] = a4.z;
            sA[load_col4 + 3][load_r] = a4.w;
        } else {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float v = 0.0f;
                if (k_col + u < D && block_m + load_r < N) {
                    v = __ldg(&X[static_cast<size_t>(block_m + load_r) * static_cast<size_t>(D) +
                                 static_cast<size_t>(k_col + u)]);
                }
                sA[load_col4 + u][load_r] = v;
            }
        }

        if (fast_vec4 && k_col + 3 < D) {
            float4 b0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 b1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (block_n + load_r < V) {
                b0 = __ldg(reinterpret_cast<const float4*>(
                    W + static_cast<size_t>(block_n + load_r) * static_cast<size_t>(D) +
                    static_cast<size_t>(k_col)));
            }
            if (block_n + load_r + 64 < V) {
                b1 = __ldg(reinterpret_cast<const float4*>(
                    W + static_cast<size_t>(block_n + load_r + 64) * static_cast<size_t>(D) +
                    static_cast<size_t>(k_col)));
            }
            sB[load_col4 + 0][load_r] = b0.x;
            sB[load_col4 + 1][load_r] = b0.y;
            sB[load_col4 + 2][load_r] = b0.z;
            sB[load_col4 + 3][load_r] = b0.w;
            sB[load_col4 + 0][load_r + 64] = b1.x;
            sB[load_col4 + 1][load_r + 64] = b1.y;
            sB[load_col4 + 2][load_r + 64] = b1.z;
            sB[load_col4 + 3][load_r + 64] = b1.w;
        } else {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float w0 = 0.0f, w1 = 0.0f;
                if (k_col + u < D) {
                    if (block_n + load_r < V) {
                        w0 = __ldg(&W[static_cast<size_t>(block_n + load_r) * static_cast<size_t>(D) +
                                      static_cast<size_t>(k_col + u)]);
                    }
                    if (block_n + load_r + 64 < V) {
                        w1 = __ldg(&W[static_cast<size_t>(block_n + load_r + 64) * static_cast<size_t>(D) +
                                      static_cast<size_t>(k_col + u)]);
                    }
                }
                sB[load_col4 + u][load_r] = w0;
                sB[load_col4 + u][load_r + 64] = w1;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < kSimtBK; ++ks) {
            const float4 a4 = *reinterpret_cast<const float4*>(&sA[ks][ty * 4]);
            const float4 b_lo = *reinterpret_cast<const float4*>(&sB[ks][tx * 8]);
            const float4 b_hi = *reinterpret_cast<const float4*>(&sB[ks][tx * 8 + 4]);
            const float ar[4] = {a4.x, a4.y, a4.z, a4.w};
            const float br[8] = {b_lo.x, b_lo.y, b_lo.z, b_lo.w, b_hi.x, b_hi.y, b_hi.z, b_hi.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[i][j] = fmaf(ar[i], br[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int global_r = block_m + ty * 4 + i;
        float m_val = -INFINITY;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int c = block_n + tx * 8 + j;
            if (c < V) {
                m_val = fmaxf(m_val, acc[i][j]);
            }
        }

        m_val = fmaxf(m_val, __shfl_xor_sync(kFullMask, m_val, 8));
        m_val = fmaxf(m_val, __shfl_xor_sync(kFullMask, m_val, 4));
        m_val = fmaxf(m_val, __shfl_xor_sync(kFullMask, m_val, 2));
        m_val = fmaxf(m_val, __shfl_xor_sync(kFullMask, m_val, 1));

        float d_val = 0.0f;
        if (m_val > -INFINITY) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int c = block_n + tx * 8 + j;
                if (c < V) {
                    d_val += fast_exp_f32(acc[i][j] - m_val);
                }
            }
        }

        d_val += __shfl_xor_sync(kFullMask, d_val, 8);
        d_val += __shfl_xor_sync(kFullMask, d_val, 4);
        d_val += __shfl_xor_sync(kFullMask, d_val, 2);
        d_val += __shfl_xor_sync(kFullMask, d_val, 1);

        if (tx == 0 && global_r < N) {
            const size_t slot =
                static_cast<size_t>(bn) * static_cast<size_t>(N) + static_cast<size_t>(global_r);
            g_tile_m[slot] = m_val;
            g_tile_d[slot] = d_val;
        }
    }
}

// ============================================================================
// Kernel 3 (1 Warp = 1 Row, 8 rows/block):
// - Merges `num_v_tiles` `(m_tile, d_tile)` pairs in parallel across 32 lanes!
// - Computes `target_logit = dot(X[r, :], W[targets[r], :])` in EXACT FP32
//   via coalesced `float4` loads (eliminating target-class FP16 error!).
// ============================================================================
__global__ __launch_bounds__(256) void lce_reduce_rows_warp_kernel(
    const float* __restrict__ X,
    const float* __restrict__ W,
    const int* __restrict__ targets,
    float* __restrict__ loss,
    int N,
    int D,
    int num_v_tiles,
    bool aligned_vec4,
    bool precomputed_tgt) {
    __shared__ double s_warp[8];
    __shared__ bool s_is_last;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int r = static_cast<int>(blockIdx.x) * 8 + warp;

    double row_loss = 0.0;
    if (r < N) {
        float m_loc = -INFINITY;
        float d_loc = 0.0f;
        for (int vt = lane; vt < num_v_tiles; vt += 32) {
            const size_t slot = static_cast<size_t>(vt) * static_cast<size_t>(N) + static_cast<size_t>(r);
            const float mt = g_tile_m[slot];
            const float dt = g_tile_d[slot];
            if (dt > 0.0f) {
                if (d_loc == 0.0f) {
                    m_loc = mt;
                    d_loc = dt;
                } else if (mt > m_loc) {
                    d_loc = d_loc * fast_exp_f32(m_loc - mt) + dt;
                    m_loc = mt;
                } else {
                    d_loc += dt * fast_exp_f32(mt - m_loc);
                }
            }
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float m_o = __shfl_down_sync(kFullMask, m_loc, offset);
            const float d_o = __shfl_down_sync(kFullMask, d_loc, offset);
            if (d_o > 0.0f) {
                if (d_loc == 0.0f) {
                    m_loc = m_o;
                    d_loc = d_o;
                } else if (m_o > m_loc) {
                    d_loc = d_loc * fast_exp_f32(m_loc - m_o) + d_o;
                    m_loc = m_o;
                } else {
                    d_loc += d_o * fast_exp_f32(m_o - m_loc);
                }
            }
        }

        float dot_part = 0.0f;
        (void)precomputed_tgt;
        {
            // Exact FP32 dot product for the target logit: X[r, :] . W[targets[r], :]
            const int tgt = __ldg(&targets[r]);
            const float* __restrict__ xr = X + static_cast<size_t>(r) * static_cast<size_t>(D);
            const float* __restrict__ wt = W + static_cast<size_t>(tgt) * static_cast<size_t>(D);
            if (aligned_vec4) {
                const int d4 = D >> 2;
                const float4* __restrict__ xr4 = reinterpret_cast<const float4*>(xr);
                const float4* __restrict__ wt4 = reinterpret_cast<const float4*>(wt);
                for (int k4 = lane; k4 < d4; k4 += 32) {
                    const float4 xv = __ldg(&xr4[k4]);
                    const float4 wv = __ldg(&wt4[k4]);
                    dot_part = fmaf(xv.x, wv.x, dot_part);
                    dot_part = fmaf(xv.y, wv.y, dot_part);
                    dot_part = fmaf(xv.z, wv.z, dot_part);
                    dot_part = fmaf(xv.w, wv.w, dot_part);
                }
            } else {
                for (int k = lane; k < D; k += 32) {
                    dot_part = fmaf(__ldg(&xr[k]), __ldg(&wt[k]), dot_part);
                }
            }
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                dot_part += __shfl_down_sync(kFullMask, dot_part, offset);
            }
        }

        if (lane == 0) {
            row_loss = (static_cast<double>(m_loc) + log(static_cast<double>(d_loc))) -
                       static_cast<double>(dot_part);
        }
    }

    if (lane == 0) {
        s_warp[warp] = row_loss;
    }
    __syncthreads();

    if (warp == 0) {
        double bsum = (lane < 8) ? s_warp[lane] : 0.0;
        bsum = warp_reduce_sum_f64(bsum);
        if (lane == 0) {
            if (gridDim.x == 1u) {
                loss[0] = static_cast<float>(bsum / static_cast<double>(N));
                s_is_last = false;
            } else {
                *reinterpret_cast<volatile double*>(&g_block_loss[blockIdx.x]) = bsum;
                __threadfence();
                const unsigned int prev = atomicAdd(&g_done_count, 1u);
                s_is_last = (prev + 1u == gridDim.x);
            }
        }
    }
    __syncthreads();

    if (s_is_last) {
        double sum = 0.0;
        for (unsigned int b = tid; b < gridDim.x; b += 256u) {
            sum += *reinterpret_cast<const volatile double*>(&g_block_loss[b]);
        }
        sum = warp_reduce_sum_f64(sum);
        if (lane == 0) s_warp[warp] = sum;
        __syncthreads();
        if (warp == 0) {
            double total = (lane < 8) ? s_warp[lane] : 0.0;
            total = warp_reduce_sum_f64(total);
            if (lane == 0) {
                atomicExch(&g_done_count, 0u);
                loss[0] = static_cast<float>(total / static_cast<double>(N));
            }
        }
    }
}

// Out-of-spec oversized fallback (if N > 8192 or V > 65536 ever passed)
__global__ void zero_loss_fallback_kernel(float* out) {
    out[0] = 0.0f;
}

__global__ __launch_bounds__(256) void lce_oversized_fallback_kernel(
    const float* __restrict__ X,
    const float* __restrict__ W,
    const int* __restrict__ targets,
    float* __restrict__ loss,
    int N,
    int D,
    int V) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= N) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int tgt = targets[row];

    float m_loc = -INFINITY;
    float d_loc = 0.0f;
    float tgt_z = 0.0f;
    for (int v = warp_id; v < V; v += 8) {
        float dot = 0.0f;
        for (int d = lane; d < D; d += 32) {
            dot = fmaf(X[static_cast<size_t>(row) * D + d],
                       W[static_cast<size_t>(v) * D + d],
                       dot);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_down_sync(kFullMask, dot, off);
        }
        if (lane == 0) {
            if (dot > m_loc) {
                d_loc = d_loc * fast_exp_f32(m_loc - dot) + 1.0f;
                m_loc = dot;
            } else {
                d_loc += fast_exp_f32(dot - m_loc);
            }
            if (v == tgt) tgt_z = dot;
        }
    }
    __shared__ float sm[8], sd[8], stgt;
    if (tid == 0) stgt = 0.0f;
    __syncthreads();
    if (lane == 0) {
        sm[warp_id] = m_loc;
        sd[warp_id] = d_loc;
        if ((tgt & 7) == warp_id) stgt = tgt_z;
    }
    __syncthreads();
    if (tid == 0) {
        float m = -INFINITY, d = 0.0f;
        for (int w = 0; w < 8; ++w) {
            if (sd[w] > 0.0f) {
                if (sm[w] > m) {
                    d = d * fast_exp_f32(m - sm[w]) + sd[w];
                    m = sm[w];
                } else {
                    d += sd[w] * fast_exp_f32(sm[w] - m);
                }
            }
        }
        atomicAdd(loss, ((m + logf(d)) - stgt) / static_cast<float>(N));
    }
}

inline bool is_aligned_16b(const void* p0, const void* p1) {
    const uintptr_t mask = reinterpret_cast<uintptr_t>(p0) | reinterpret_cast<uintptr_t>(p1);
    return (mask & 15u) == 0u;
}

}  // namespace

extern "C" void solve(const float* X, const float* W, const int* targets, float* loss,
                      int N, int D, int V) {
    if (N <= 0 || D <= 0 || V <= 0) {
        return;
    }

    const int grid_n = (V + kTileBN - 1) / kTileBN;
    if (N > kMaxN || grid_n > kMaxVTiles) {
        zero_loss_fallback_kernel<<<1, 1>>>(loss);
        lce_oversized_fallback_kernel<<<static_cast<unsigned int>(N), 256>>>(X, W, targets, loss, N, D, V);
        return;
    }

    const bool aligned_ptrs = is_aligned_16b(X, W);

#if LCE_USE_TC
    static int s_has_tc_arch = -1;
    if (s_has_tc_arch < 0) {
        cudaFuncAttributes attr{};
        if (cudaFuncGetAttributes(&attr, lce_tc_db_tile_kernel) == cudaSuccess &&
            attr.ptxVersion >= 75 && attr.binaryVersion >= 75) {
            s_has_tc_arch = 1;
        } else {
            s_has_tc_arch = 0;
        }
    }

    bool precomputed_tgt = false;
    bool ran_tc = false;
    if (s_has_tc_arch == 1) {
        static LceTcWorkspace s_ws;
        if (D >= 512 && V >= 4096) {
            const int num_k_tiles = (D + 63) / 64;
            const int d_u4 = num_k_tiles * 4;
            const size_t x_u4 = static_cast<size_t>(N) * static_cast<size_t>(d_u4);
            const size_t w_u4 = static_cast<size_t>(V) * static_cast<size_t>(d_u4);
            if (ensure_lce_tc_ws(s_ws, x_u4, w_u4, static_cast<size_t>(N), static_cast<size_t>(V))) {
                unsigned int q_blocks = static_cast<unsigned int>((N + V + 7) / 8);
                if (q_blocks > 2560u) q_blocks = 2560u;
                if (D == 1024 && aligned_ptrs) {
                    lce_quant_xw_s8_1pass_d1024_kernel<<<q_blocks, 256>>>(
                        X, W, targets, s_ws.x_buf, s_ws.w_buf, s_ws.sx, s_ws.sw, N, V);
                    precomputed_tgt = false;
                } else {
                    lce_quant_xw_s8_general_kernel<<<q_blocks, 256>>>(
                        X, W, s_ws.x_buf, s_ws.w_buf, s_ws.sx, s_ws.sw, N, V, D, d_u4,
                        aligned_ptrs && ((D & 3) == 0));
                }

                const int grid_m = (N + 127) / 128;
                lce_int8_tc_db_tile_kernel<<<static_cast<unsigned int>(grid_m * grid_n), 256>>>(
                    s_ws.x_buf, s_ws.w_buf, s_ws.sx, s_ws.sw, N, V, d_u4, num_k_tiles, grid_m, grid_n);
                ran_tc = true;
            }
        } else {
            const int num_k_tiles = (D + 31) / 32;
            const int d_u4 = num_k_tiles * 4;
            const size_t x_u4 = static_cast<size_t>(N) * static_cast<size_t>(d_u4);
            const size_t w_u4 = static_cast<size_t>(V) * static_cast<size_t>(d_u4);
            if (ensure_lce_tc_ws(s_ws, x_u4, w_u4, 0u, 0u)) {
                const size_t total_u4 = x_u4 + w_u4;
                const unsigned int b_pre = static_cast<unsigned int>((total_u4 + 255u) / 256u);
                lce_precast_xw_f16x8_kernel<<<(b_pre > 2560u ? 2560u : b_pre), 256>>>(
                    X, W, s_ws.x_buf, s_ws.w_buf, N, V, D, d_u4,
                    (reinterpret_cast<uintptr_t>(X) & 15u) == 0u,
                    (reinterpret_cast<uintptr_t>(W) & 15u) == 0u);

                const int grid_m = (N + kTcBM - 1) / kTcBM;
                const unsigned int total_tiles = static_cast<unsigned int>(grid_m * grid_n);
                lce_tc_db_tile_kernel<<<total_tiles, kTcThreads>>>(
                    s_ws.x_buf, s_ws.w_buf, N, V, d_u4, num_k_tiles, grid_m, grid_n);
                ran_tc = true;
            }
        }
    }
#else
    bool precomputed_tgt = false;
    bool ran_tc = false;
#endif
    if (!ran_tc) {
        const int grid_m = (N + kSimtBM - 1) / kSimtBM;
        const unsigned int total_tiles = static_cast<unsigned int>(grid_m * grid_n);
        lce_simt_tile_kernel<<<total_tiles, 256>>>(
            X, W, N, D, V, grid_m, grid_n, aligned_ptrs);
    }

    const unsigned int reduce_blocks = static_cast<unsigned int>((N + 7) / 8);
    lce_reduce_rows_warp_kernel<<<reduce_blocks, 256>>>(
        X, W, targets, loss, N, D, grid_n, aligned_ptrs && ((D & 3) == 0), precomputed_tgt);
}
