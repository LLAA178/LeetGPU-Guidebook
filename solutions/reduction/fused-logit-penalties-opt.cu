#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace {

// Copy-mode selector for Tier-2 bulk copy (0 = __ldg + st.cs, 1 = ld.cs + st.cs [default], 2 = cudaMemcpyAsync D2D)
#ifndef LP_COPY_MODE
#define LP_COPY_MODE 1
#endif

constexpr int kThreads = 256;
#if LP_COPY_MODE != 2
constexpr int kCopyVecPerThread = 4;
constexpr int kCopyTileVec4 = kThreads * kCopyVecPerThread;  // 1,024 float4s = 16 KiB / block
#endif
constexpr int kDenseMaxV = 4096;
constexpr int kHashSlots = 4096;
constexpr unsigned int kHashMask = static_cast<unsigned int>(kHashSlots - 1);
constexpr int kKeyBits = 19;
constexpr unsigned int kKeyMask = (1u << kKeyBits) - 1u;     // 0x7ffffu (0 = empty, 1..524287 = tok + 1)
constexpr unsigned int kCntUnit = (1u << kKeyBits);          // bit 19..31 = g_cnt (up to 8,191)
constexpr int kMaxPackedV = static_cast<int>(kKeyMask) - 1;  // 524,286 (covers V <= 131,072)
constexpr int kSparseMaxHistory = 2048;                      // covers P <= 1,024, G <= 512 (P+G <= 1,536)

#if LP_COPY_MODE != 2
__device__ __forceinline__ float4 load_copy_v4(const float4* ptr) {
#if (LP_COPY_MODE == 1) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr));
    return v;
#else
    return __ldg(ptr);
#endif
}
#endif

__device__ __forceinline__ void store_cs_v4(float4* ptr, float4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
#else
    *ptr = v;
#endif
}

__device__ __forceinline__ void store_cs_f32(float* ptr, float v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.global.cs.f32 [%0], %1;" : : "l"(ptr), "f"(v) : "memory");
#else
    *ptr = v;
#endif
}

__device__ __forceinline__ float apply_penalties_val(
    float val,
    unsigned int packed_cnt,
    float pres,
    float freq,
    float rep) {
    if (packed_cnt != 0u) {
        val = (val > 0.0f) ? (val / rep) : (val * rep);
        const unsigned int g_cnt = packed_cnt >> 1;
        if (g_cnt > 0u) {
            val = val - freq * static_cast<float>(g_cnt) - pres;
        }
    }
    return val;
}

__device__ __forceinline__ float apply_sparse_entry(
    float val,
    unsigned int g_cnt,
    float pres,
    float freq,
    float rep) {
    val = (val > 0.0f) ? (val / rep) : (val * rep);
    if (g_cnt > 0u) {
        val = val - freq * static_cast<float>(g_cnt) - pres;
    }
    return val;
}

__device__ __forceinline__ unsigned int hash_token(int tok) {
    unsigned int x = static_cast<unsigned int>(tok);
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x & kHashMask;
}

// ============================================================================
// Tier 1 (V <= 4,096): Single-Kernel Dense Shared-Memory Count
// Packs (g_cnt << 1) | p_seen in uint32_t s_counts[4096] (16 KiB shared memory).
// ============================================================================
__global__ __launch_bounds__(kThreads) void logit_penalties_dense_smem_kernel(
    const float* __restrict__ logits,
    const int* __restrict__ prompt_tokens,
    const int* __restrict__ output_tokens,
    const float* __restrict__ presence_penalty,
    const float* __restrict__ frequency_penalty,
    const float* __restrict__ repetition_penalty,
    float* __restrict__ output,
    int V,
    int P,
    int G) {
    __shared__ unsigned int s_counts[kDenseMaxV];

    const int b = blockIdx.x;
    const int tid = threadIdx.x;

    for (int v = tid; v < V; v += kThreads) {
        s_counts[v] = 0u;
    }
    __syncthreads();

    if (P > 0) {
        const int* __restrict__ p_row = prompt_tokens + static_cast<size_t>(b) * static_cast<size_t>(P);
        for (int i = tid; i < P; i += kThreads) {
            const int tok = __ldg(&p_row[i]);
            if (tok >= 0 && tok < V) {
                atomicOr(&s_counts[tok], 1u);
            }
        }
    }

    if (G > 0) {
        const int* __restrict__ g_row = output_tokens + static_cast<size_t>(b) * static_cast<size_t>(G);
        for (int i = tid; i < G; i += kThreads) {
            const int tok = __ldg(&g_row[i]);
            if (tok >= 0 && tok < V) {
                atomicAdd(&s_counts[tok], 2u);
            }
        }
    }
    __syncthreads();

    const float pres = __ldg(&presence_penalty[b]);
    const float freq = __ldg(&frequency_penalty[b]);
    const float rep = __ldg(&repetition_penalty[b]);

    const size_t row_base = static_cast<size_t>(b) * static_cast<size_t>(V);
    const float* __restrict__ in_row = logits + row_base;
    float* __restrict__ out_row = output + row_base;

    const bool row_aligned = ((V & 3) == 0) &&
                             ((reinterpret_cast<uintptr_t>(in_row) & 15u) == 0u) &&
                             ((reinterpret_cast<uintptr_t>(out_row) & 15u) == 0u);
    if (row_aligned) {
        const int V4 = V >> 2;
        const float4* __restrict__ in4 = reinterpret_cast<const float4*>(in_row);
        float4* __restrict__ out4 = reinterpret_cast<float4*>(out_row);
        for (int v4 = tid; v4 < V4; v4 += kThreads) {
            const float4 z = __ldg(&in4[v4]);
            const int v0 = v4 << 2;
            float4 res;
            res.x = apply_penalties_val(z.x, s_counts[v0 + 0], pres, freq, rep);
            res.y = apply_penalties_val(z.y, s_counts[v0 + 1], pres, freq, rep);
            res.z = apply_penalties_val(z.z, s_counts[v0 + 2], pres, freq, rep);
            res.w = apply_penalties_val(z.w, s_counts[v0 + 3], pres, freq, rep);
            store_cs_v4(&out4[v4], res);
        }
    } else {
        for (int v = tid; v < V; v += kThreads) {
            store_cs_f32(&out_row[v], apply_penalties_val(__ldg(&in_row[v]), s_counts[v], pres, freq, rep));
        }
    }
}

// ============================================================================
// Tier 2 (V > 4,096 && V <= 524,286 && P + G <= 2,048):
//   Phase 1: Direct warp-contiguous 1,024-float4/block copy with st.global.cs.v4.f32
//            (avoids write-allocate L1/L2 cache pollution across 131.33 MB output!)
//   Phase 2: 20 KiB packed single-word hash table + compact unique-slot list
//            (3 blocks/SM = 120 blocks/wave on T4, 4x-unrolled dense MLP patch!)
// ============================================================================
#if LP_COPY_MODE != 2
__global__ __launch_bounds__(kThreads) void flat_copy_vec4_direct_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    size_t head_elems,
    const float4* __restrict__ src4,
    float4* __restrict__ dst4,
    size_t n_vec4,
    size_t tail_start,
    size_t total_elems) {
    const size_t tid = static_cast<size_t>(threadIdx.x);
    const size_t grid_tile_stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(kCopyTileVec4);

    for (size_t base4 = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(kCopyTileVec4);
         base4 < n_vec4;
         base4 += grid_tile_stride) {
        if (base4 + static_cast<size_t>(kCopyTileVec4) <= n_vec4) {
            const float4 v0 = load_copy_v4(&src4[base4 + tid + 0 * kThreads]);
            const float4 v1 = load_copy_v4(&src4[base4 + tid + 1 * kThreads]);
            const float4 v2 = load_copy_v4(&src4[base4 + tid + 2 * kThreads]);
            const float4 v3 = load_copy_v4(&src4[base4 + tid + 3 * kThreads]);
            store_cs_v4(&dst4[base4 + tid + 0 * kThreads], v0);
            store_cs_v4(&dst4[base4 + tid + 1 * kThreads], v1);
            store_cs_v4(&dst4[base4 + tid + 2 * kThreads], v2);
            store_cs_v4(&dst4[base4 + tid + 3 * kThreads], v3);
        } else {
            #pragma unroll
            for (int u = 0; u < kCopyVecPerThread; ++u) {
                const size_t idx4 = base4 + tid + static_cast<size_t>(u * kThreads);
                if (idx4 < n_vec4) {
                    store_cs_v4(&dst4[idx4], load_copy_v4(&src4[idx4]));
                }
            }
        }
    }

    if (blockIdx.x == 0) {
        if (tid < head_elems) {
            store_cs_f32(&dst[tid], __ldg(&src[tid]));
        }
        const size_t t = tail_start + tid;
        if (t < total_elems) {
            store_cs_f32(&dst[t], __ldg(&src[t]));
        }
    }
}

__global__ __launch_bounds__(kThreads) void flat_copy_scalar_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    size_t total_elems) {
    const size_t tid = static_cast<size_t>(threadIdx.x);
    const size_t tile = static_cast<size_t>(kThreads * 4);
    const size_t grid_stride = static_cast<size_t>(gridDim.x) * tile;

    for (size_t base = static_cast<size_t>(blockIdx.x) * tile; base < total_elems; base += grid_stride) {
        if (base + tile <= total_elems) {
            const float v0 = __ldg(&src[base + tid + 0 * kThreads]);
            const float v1 = __ldg(&src[base + tid + 1 * kThreads]);
            const float v2 = __ldg(&src[base + tid + 2 * kThreads]);
            const float v3 = __ldg(&src[base + tid + 3 * kThreads]);
            store_cs_f32(&dst[base + tid + 0 * kThreads], v0);
            store_cs_f32(&dst[base + tid + 1 * kThreads], v1);
            store_cs_f32(&dst[base + tid + 2 * kThreads], v2);
            store_cs_f32(&dst[base + tid + 3 * kThreads], v3);
        } else {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const size_t idx = base + tid + static_cast<size_t>(u * kThreads);
                if (idx < total_elems) {
                    store_cs_f32(&dst[idx], __ldg(&src[idx]));
                }
            }
        }
    }
}
#endif

__global__ __launch_bounds__(kThreads) void sparse_hash_patch_kernel(
    const float* __restrict__ logits,
    const int* __restrict__ prompt_tokens,
    const int* __restrict__ output_tokens,
    const float* __restrict__ presence_penalty,
    const float* __restrict__ frequency_penalty,
    const float* __restrict__ repetition_penalty,
    float* __restrict__ output,
    int V,
    int P,
    int G) {
    // 16 KiB packed hash table + 4 KiB compact unique-slot index = 20.0 KiB shared memory
    // -> 3 concurrent blocks/SM (768 threads/SM, 120 blocks/wave on Tesla T4)!
    __shared__ uint4 s_table4[kHashSlots >> 2];
    unsigned int* const s_table = reinterpret_cast<unsigned int*>(s_table4);
    __shared__ uint16_t s_unique_slots[kSparseMaxHistory];
    __shared__ int s_num_unique;

    const int b = blockIdx.x;
    const int tid = threadIdx.x;

    #pragma unroll
    for (int i = tid; i < (kHashSlots >> 2); i += kThreads) {
        s_table4[i] = make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid == 0) {
        s_num_unique = 0;
    }
    __syncthreads();

    // Process output_tokens first so tokens appearing in both output and prompt
    // are already present in s_table when prompt_tokens probes (0 atomics on hit!).
    if (G > 0) {
        const int* __restrict__ g_row = output_tokens + static_cast<size_t>(b) * static_cast<size_t>(G);
        for (int i = tid; i < G; i += kThreads) {
            const int tok = __ldg(&g_row[i]);
            if (tok >= 0 && tok < V) {
                const unsigned int key_p1 = static_cast<unsigned int>(tok + 1);
                unsigned int slot = hash_token(tok);
                while (true) {
                    const unsigned int cur = s_table[slot];
                    if ((cur & kKeyMask) == key_p1) {
                        atomicAdd(&s_table[slot], kCntUnit);
                        break;
                    }
                    if (cur == 0u) {
                        const unsigned int prev = atomicCAS(&s_table[slot], 0u, key_p1 | kCntUnit);
                        if (prev == 0u) {
                            const int u_pos = atomicAdd(&s_num_unique, 1);
                            s_unique_slots[u_pos] = static_cast<uint16_t>(slot);
                            break;
                        }
                        if ((prev & kKeyMask) == key_p1) {
                            atomicAdd(&s_table[slot], kCntUnit);
                            break;
                        }
                    }
                    slot = (slot + 1u) & kHashMask;
                }
            }
        }
    }

    if (P > 0) {
        const int* __restrict__ p_row = prompt_tokens + static_cast<size_t>(b) * static_cast<size_t>(P);
        for (int i = tid; i < P; i += kThreads) {
            const int tok = __ldg(&p_row[i]);
            if (tok >= 0 && tok < V) {
                const unsigned int key_p1 = static_cast<unsigned int>(tok + 1);
                unsigned int slot = hash_token(tok);
                while (true) {
                    const unsigned int cur = s_table[slot];
                    if ((cur & kKeyMask) == key_p1) {
                        break;
                    }
                    if (cur == 0u) {
                        const unsigned int prev = atomicCAS(&s_table[slot], 0u, key_p1);
                        if (prev == 0u) {
                            const int u_pos = atomicAdd(&s_num_unique, 1);
                            s_unique_slots[u_pos] = static_cast<uint16_t>(slot);
                            break;
                        }
                        if ((prev & kKeyMask) == key_p1) {
                            break;
                        }
                    }
                    slot = (slot + 1u) & kHashMask;
                }
            }
        }
    }
    __syncthreads();

    const int n_uniq = s_num_unique;
    if (n_uniq == 0) {
        return;
    }

    const float pres = __ldg(&presence_penalty[b]);
    const float freq = __ldg(&frequency_penalty[b]);
    const float rep = __ldg(&repetition_penalty[b]);

    const size_t row_base = static_cast<size_t>(b) * static_cast<size_t>(V);
    const float* __restrict__ in_row = logits + row_base;
    float* __restrict__ out_row = output + row_base;

    // Dense divergence-free iteration over ONLY the unique seen tokens,
    // unrolled to prefetch multiple independent scattered LDGs per thread!
    int i = tid;
    for (; i + 3 * kThreads < n_uniq; i += 4 * kThreads) {
        const unsigned int e0 = s_table[s_unique_slots[i + 0 * kThreads]];
        const unsigned int e1 = s_table[s_unique_slots[i + 1 * kThreads]];
        const unsigned int e2 = s_table[s_unique_slots[i + 2 * kThreads]];
        const unsigned int e3 = s_table[s_unique_slots[i + 3 * kThreads]];
        const int t0 = static_cast<int>(e0 & kKeyMask) - 1;
        const int t1 = static_cast<int>(e1 & kKeyMask) - 1;
        const int t2 = static_cast<int>(e2 & kKeyMask) - 1;
        const int t3 = static_cast<int>(e3 & kKeyMask) - 1;
        const float v0 = __ldg(&in_row[t0]);
        const float v1 = __ldg(&in_row[t1]);
        const float v2 = __ldg(&in_row[t2]);
        const float v3 = __ldg(&in_row[t3]);
        out_row[t0] = apply_sparse_entry(v0, e0 >> kKeyBits, pres, freq, rep);
        out_row[t1] = apply_sparse_entry(v1, e1 >> kKeyBits, pres, freq, rep);
        out_row[t2] = apply_sparse_entry(v2, e2 >> kKeyBits, pres, freq, rep);
        out_row[t3] = apply_sparse_entry(v3, e3 >> kKeyBits, pres, freq, rep);
    }
    for (; i + kThreads < n_uniq; i += 2 * kThreads) {
        const unsigned int e0 = s_table[s_unique_slots[i]];
        const unsigned int e1 = s_table[s_unique_slots[i + kThreads]];
        const int t0 = static_cast<int>(e0 & kKeyMask) - 1;
        const int t1 = static_cast<int>(e1 & kKeyMask) - 1;
        const float v0 = __ldg(&in_row[t0]);
        const float v1 = __ldg(&in_row[t1]);
        out_row[t0] = apply_sparse_entry(v0, e0 >> kKeyBits, pres, freq, rep);
        out_row[t1] = apply_sparse_entry(v1, e1 >> kKeyBits, pres, freq, rep);
    }
    for (; i < n_uniq; i += kThreads) {
        const unsigned int e = s_table[s_unique_slots[i]];
        const int tok = static_cast<int>(e & kKeyMask) - 1;
        out_row[tok] = apply_sparse_entry(__ldg(&in_row[tok]), e >> kKeyBits, pres, freq, rep);
    }
}

// ============================================================================
// Tier 3 (V > 524,286 || P + G > 2,048):
//   Zero-workspace tiled-V dense shared-memory fallback (4,096 vocab cols/tile).
// ============================================================================
__global__ __launch_bounds__(kThreads) void logit_penalties_tiled_v_kernel(
    const float* __restrict__ logits,
    const int* __restrict__ prompt_tokens,
    const int* __restrict__ output_tokens,
    const float* __restrict__ presence_penalty,
    const float* __restrict__ frequency_penalty,
    const float* __restrict__ repetition_penalty,
    float* __restrict__ output,
    int V,
    int P,
    int G) {
    __shared__ unsigned int s_counts[kDenseMaxV];

    const int tile_start = blockIdx.x * kDenseMaxV;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    int tile_len = V - tile_start;
    if (tile_len > kDenseMaxV) tile_len = kDenseMaxV;

    for (int i = tid; i < tile_len; i += kThreads) {
        s_counts[i] = 0u;
    }
    __syncthreads();

    if (P > 0) {
        const int* __restrict__ p_row = prompt_tokens + static_cast<size_t>(b) * static_cast<size_t>(P);
        for (int i = tid; i < P; i += kThreads) {
            const int sub = __ldg(&p_row[i]) - tile_start;
            if (sub >= 0 && sub < tile_len) {
                atomicOr(&s_counts[sub], 1u);
            }
        }
    }

    if (G > 0) {
        const int* __restrict__ g_row = output_tokens + static_cast<size_t>(b) * static_cast<size_t>(G);
        for (int i = tid; i < G; i += kThreads) {
            const int sub = __ldg(&g_row[i]) - tile_start;
            if (sub >= 0 && sub < tile_len) {
                atomicAdd(&s_counts[sub], 2u);
            }
        }
    }
    __syncthreads();

    const float pres = __ldg(&presence_penalty[b]);
    const float freq = __ldg(&frequency_penalty[b]);
    const float rep = __ldg(&repetition_penalty[b]);

    const size_t base = static_cast<size_t>(b) * static_cast<size_t>(V) + static_cast<size_t>(tile_start);
    for (int i = tid; i < tile_len; i += kThreads) {
        store_cs_f32(&output[base + i], apply_penalties_val(__ldg(&logits[base + i]), s_counts[i], pres, freq, rep));
    }
}

}  // namespace

// logits, prompt_tokens, output_tokens, presence_penalty, frequency_penalty, repetition_penalty,
// output are device pointers
extern "C" void solve(const float* logits, const int* prompt_tokens, const int* output_tokens,
                      const float* presence_penalty, const float* frequency_penalty,
                      const float* repetition_penalty, float* output, int B, int V, int P, int G) {
    if (B <= 0 || V <= 0) {
        return;
    }

    const int safe_p = (P > 0) ? P : 0;
    const int safe_g = (G > 0) ? G : 0;

    // Tier 1: Small/medium vocab fits directly in 16 KiB dense shared memory per sequence
    if (V <= kDenseMaxV) {
        logit_penalties_dense_smem_kernel<<<B, kThreads>>>(
            logits, prompt_tokens, output_tokens, presence_penalty, frequency_penalty,
            repetition_penalty, output, V, safe_p, safe_g);
        return;
    }

    // Tier 2: Large vocab + sparse token history (covers official B = 256, V = 128,256, P = 1,024, G = 512)
    if (V <= kMaxPackedV && safe_p + safe_g <= kSparseMaxHistory) {
        if (logits != output) {
            const size_t total = static_cast<size_t>(B) * static_cast<size_t>(V);
#if LP_COPY_MODE == 2
            cudaMemcpyAsync(output, logits, total * sizeof(float), cudaMemcpyDeviceToDevice, 0);
#else
            const uintptr_t addr_in = reinterpret_cast<uintptr_t>(logits);
            const uintptr_t addr_out = reinterpret_cast<uintptr_t>(output);
            const bool word_aligned = ((addr_in & 3u) == 0u) && ((addr_out & 3u) == 0u);
            const bool co_aligned_16 = word_aligned && ((addr_in & 15u) == (addr_out & 15u));

            if (co_aligned_16 && total >= 4u) {
                const size_t misalign_bytes = static_cast<size_t>(addr_in & 15u);
                const size_t head = (misalign_bytes == 0u) ? 0u : ((16u - misalign_bytes) >> 2);
                const size_t rem_after_head = total - head;
                const size_t n_vec4 = rem_after_head >> 2;
                const size_t tail_start = head + (n_vec4 << 2);
                size_t blocks_sz = (n_vec4 + static_cast<size_t>(kCopyTileVec4) - 1u) /
                                   static_cast<size_t>(kCopyTileVec4);
                if (blocks_sz < 1u) blocks_sz = 1u;
                if (blocks_sz > 65535u) blocks_sz = 65535u;
                flat_copy_vec4_direct_kernel<<<static_cast<unsigned int>(blocks_sz), kThreads>>>(
                    logits,
                    output,
                    head,
                    reinterpret_cast<const float4*>(logits + head),
                    reinterpret_cast<float4*>(output + head),
                    n_vec4,
                    tail_start,
                    total);
            } else {
                size_t blocks_sz = (total + static_cast<size_t>(kThreads * 4) - 1u) /
                                   static_cast<size_t>(kThreads * 4);
                if (blocks_sz < 1u) blocks_sz = 1u;
                if (blocks_sz > 65535u) blocks_sz = 65535u;
                flat_copy_scalar_kernel<<<static_cast<unsigned int>(blocks_sz), kThreads>>>(
                    logits, output, total);
            }
#endif
        }

        if (safe_p + safe_g > 0) {
            sparse_hash_patch_kernel<<<B, kThreads>>>(
                logits, prompt_tokens, output_tokens, presence_penalty, frequency_penalty,
                repetition_penalty, output, V, safe_p, safe_g);
        }
        return;
    }

    // Tier 3: Very large vocab or long history (> 2,048 tokens/row)
    const dim3 grid_tiled(static_cast<unsigned>((V + kDenseMaxV - 1) / kDenseMaxV),
                          static_cast<unsigned>(B));
    logit_penalties_tiled_v_kernel<<<grid_tiled, kThreads>>>(
        logits, prompt_tokens, output_tokens, presence_penalty, frequency_penalty,
        repetition_penalty, output, V, safe_p, safe_g);
}
