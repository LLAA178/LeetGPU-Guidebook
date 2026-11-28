#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr float kLog2E = 1.4426950408889634074f;
constexpr int kMaxSplits = 32;

struct Workspace {
    float* data = nullptr;
    size_t capacity = 0;

    float* ensure(size_t floats_needed) {
        if (floats_needed > capacity) {
            if (data != nullptr) {
                cudaFree(data);
            }
            cudaMalloc(&data, floats_needed * sizeof(float));
            capacity = floats_needed;
        }
        return data;
    }
};

static Workspace g_workspace;

__device__ __forceinline__ float dot_q16_i8x16(const float q[16], int4 pack) {
    const char4 c0 = *reinterpret_cast<const char4*>(&pack.x);
    const char4 c1 = *reinterpret_cast<const char4*>(&pack.y);
    const char4 c2 = *reinterpret_cast<const char4*>(&pack.z);
    const char4 c3 = *reinterpret_cast<const char4*>(&pack.w);

    float s0 = q[0] * static_cast<float>(c0.x);
    float s1 = q[1] * static_cast<float>(c0.y);
    float s2 = q[2] * static_cast<float>(c0.z);
    float s3 = q[3] * static_cast<float>(c0.w);

    s0 = fmaf(q[4],  static_cast<float>(c1.x), s0);
    s1 = fmaf(q[5],  static_cast<float>(c1.y), s1);
    s2 = fmaf(q[6],  static_cast<float>(c1.z), s2);
    s3 = fmaf(q[7],  static_cast<float>(c1.w), s3);

    s0 = fmaf(q[8],  static_cast<float>(c2.x), s0);
    s1 = fmaf(q[9],  static_cast<float>(c2.y), s1);
    s2 = fmaf(q[10], static_cast<float>(c2.z), s2);
    s3 = fmaf(q[11], static_cast<float>(c2.w), s3);

    s0 = fmaf(q[12], static_cast<float>(c3.x), s0);
    s1 = fmaf(q[13], static_cast<float>(c3.y), s1);
    s2 = fmaf(q[14], static_cast<float>(c3.z), s2);
    s3 = fmaf(q[15], static_cast<float>(c3.w), s3);

    return (s0 + s1) + (s2 + s3);
}

__device__ __forceinline__ void acc_o16_i8x16(float o[16], float alpha, float pv, int4 pack) {
    const char4 c0 = *reinterpret_cast<const char4*>(&pack.x);
    const char4 c1 = *reinterpret_cast<const char4*>(&pack.y);
    const char4 c2 = *reinterpret_cast<const char4*>(&pack.z);
    const char4 c3 = *reinterpret_cast<const char4*>(&pack.w);

    o[0]  = fmaf(pv, static_cast<float>(c0.x), o[0]  * alpha);
    o[1]  = fmaf(pv, static_cast<float>(c0.y), o[1]  * alpha);
    o[2]  = fmaf(pv, static_cast<float>(c0.z), o[2]  * alpha);
    o[3]  = fmaf(pv, static_cast<float>(c0.w), o[3]  * alpha);
    o[4]  = fmaf(pv, static_cast<float>(c1.x), o[4]  * alpha);
    o[5]  = fmaf(pv, static_cast<float>(c1.y), o[5]  * alpha);
    o[6]  = fmaf(pv, static_cast<float>(c1.z), o[6]  * alpha);
    o[7]  = fmaf(pv, static_cast<float>(c1.w), o[7]  * alpha);
    o[8]  = fmaf(pv, static_cast<float>(c2.x), o[8]  * alpha);
    o[9]  = fmaf(pv, static_cast<float>(c2.y), o[9]  * alpha);
    o[10] = fmaf(pv, static_cast<float>(c2.z), o[10] * alpha);
    o[11] = fmaf(pv, static_cast<float>(c2.w), o[11] * alpha);
    o[12] = fmaf(pv, static_cast<float>(c3.x), o[12] * alpha);
    o[13] = fmaf(pv, static_cast<float>(c3.y), o[13] * alpha);
    o[14] = fmaf(pv, static_cast<float>(c3.z), o[14] * alpha);
    o[15] = fmaf(pv, static_cast<float>(c3.w), o[15] * alpha);
}

template <int HEAD_DIM, int BLOCK_THREADS>
__global__ void int8_kv_split_fast_kernel(
    const float* __restrict__ Q,
    const int8_t* __restrict__ K_int8,
    const int8_t* __restrict__ V_int8,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_o,
    float* __restrict__ output,
    int seq_len,
    int num_splits,
    float q_scale) {
    static_assert(HEAD_DIM % 16 == 0, "HEAD_DIM must be a multiple of 16");
    constexpr int GROUP_SIZE = HEAD_DIM / 16;
    constexpr int NUM_GROUPS = BLOCK_THREADS / GROUP_SIZE;

    const int h = blockIdx.x;
    const int split_id = blockIdx.y;
    const int tid = threadIdx.x;
    const int group_id = tid / GROUP_SIZE;
    const int sub_lane = tid % GROUP_SIZE;
    const int lane = tid & 31;
    const unsigned group_mask = ((1u << GROUP_SIZE) - 1u) << (lane & ~(GROUP_SIZE - 1));

    const int chunk = (seq_len + num_splits - 1) / num_splits;
    const int s_start = split_id * chunk;
    const int s_end = min(s_start + chunk, seq_len);

    // Preload and pre-scale Q (16 floats per thread via 4 x float4)
    const float* q_ptr = Q + static_cast<size_t>(h) * HEAD_DIM + sub_lane * 16;
    float q_reg[16];
    float o_reg[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 qv = __ldg(reinterpret_cast<const float4*>(q_ptr + i * 4));
        q_reg[i * 4 + 0] = qv.x * q_scale;
        q_reg[i * 4 + 1] = qv.y * q_scale;
        q_reg[i * 4 + 2] = qv.z * q_scale;
        q_reg[i * 4 + 3] = qv.w * q_scale;
        o_reg[i * 4 + 0] = 0.0f;
        o_reg[i * 4 + 1] = 0.0f;
        o_reg[i * 4 + 2] = 0.0f;
        o_reg[i * 4 + 3] = 0.0f;
    }

    const size_t kv_head_offset = static_cast<size_t>(h) * seq_len * HEAD_DIM;
    const size_t scale_head_offset = static_cast<size_t>(h) * seq_len;

    float m_val = -INFINITY;
    float l_val = 0.0f;

    for (int s = s_start + group_id; s < s_end; s += NUM_GROUPS) {
        const size_t row_off = kv_head_offset + static_cast<size_t>(s) * HEAD_DIM + sub_lane * 16;
        const int4 k_pack = __ldg(reinterpret_cast<const int4*>(K_int8 + row_off));
        const int4 v_pack = __ldg(reinterpret_cast<const int4*>(V_int8 + row_off));
        const float ks = __ldg(k_scale + scale_head_offset + s);
        const float vs = __ldg(v_scale + scale_head_offset + s);

        float dot = dot_q16_i8x16(q_reg, k_pack);
        #pragma unroll
        for (int offset = GROUP_SIZE / 2; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(group_mask, dot, offset);
        }

        const float score = dot * ks;
        const float m_new = fmaxf(m_val, score);
        const float alpha = exp2f(m_val - m_new);
        const float p = exp2f(score - m_new);
        l_val = l_val * alpha + p;
        m_val = m_new;

        acc_o16_i8x16(o_reg, alpha, p * vs, v_pack);
    }

    __shared__ float smem_m[NUM_GROUPS];
    __shared__ float smem_l[NUM_GROUPS];
    __shared__ float smem_o[NUM_GROUPS][HEAD_DIM];

    if (sub_lane == 0) {
        smem_m[group_id] = m_val;
        smem_l[group_id] = l_val;
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        smem_o[group_id][sub_lane * 16 + i] = o_reg[i];
    }
    __syncthreads();

    // Reduce across NUM_GROUPS in shared memory
    float m_block = -INFINITY;
    #pragma unroll
    for (int g = 0; g < NUM_GROUPS; ++g) {
        m_block = fmaxf(m_block, smem_m[g]);
    }

    float l_block = 0.0f;
    float w_group[NUM_GROUPS];
    #pragma unroll
    for (int g = 0; g < NUM_GROUPS; ++g) {
        const float lg = smem_l[g];
        const float wg = (lg > 0.0f) ? exp2f(smem_m[g] - m_block) : 0.0f;
        w_group[g] = wg;
        l_block += lg * wg;
    }

    const int slot = h * num_splits + split_id;
    if (num_splits == 1) {
        const float inv_l = (l_block > 0.0f) ? (1.0f / l_block) : 0.0f;
        float* out_ptr = output + static_cast<size_t>(h) * HEAD_DIM;
        for (int d = tid; d < HEAD_DIM; d += BLOCK_THREADS) {
            float acc = 0.0f;
            #pragma unroll
            for (int g = 0; g < NUM_GROUPS; ++g) {
                acc = fmaf(smem_o[g][d], w_group[g], acc);
            }
            out_ptr[d] = acc * inv_l;
        }
    } else {
        if (tid == 0) {
            partial_m[slot] = m_block;
            partial_l[slot] = l_block;
        }
        float* po_ptr = partial_o + static_cast<size_t>(slot) * HEAD_DIM;
        for (int d = tid; d < HEAD_DIM; d += BLOCK_THREADS) {
            float acc = 0.0f;
            #pragma unroll
            for (int g = 0; g < NUM_GROUPS; ++g) {
                acc = fmaf(smem_o[g][d], w_group[g], acc);
            }
            po_ptr[d] = acc;
        }
    }
}

__global__ void int8_kv_split_generic_kernel(
    const float* __restrict__ Q,
    const int8_t* __restrict__ K_int8,
    const int8_t* __restrict__ V_int8,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_o,
    float* __restrict__ output,
    int seq_len,
    int head_dim,
    int num_splits,
    float q_scale) {
    constexpr int kWarpSize = 32;
    constexpr int kNumWarps = 4;
    constexpr int kMaxElems = 8;  // supports head_dim <= 256

    const int h = blockIdx.x;
    const int split_id = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid / kWarpSize;
    const int lane = tid % kWarpSize;

    const int chunk = (seq_len + num_splits - 1) / num_splits;
    const int s_start = split_id * chunk;
    const int s_end = min(s_start + chunk, seq_len);

    const float* q_ptr = Q + static_cast<size_t>(h) * head_dim;
    float q_reg[kMaxElems];
    float o_reg[kMaxElems];
    #pragma unroll
    for (int i = 0; i < kMaxElems; ++i) {
        const int d = lane + i * kWarpSize;
        q_reg[i] = (d < head_dim) ? (__ldg(q_ptr + d) * q_scale) : 0.0f;
        o_reg[i] = 0.0f;
    }

    const size_t kv_head_offset = static_cast<size_t>(h) * seq_len * head_dim;
    const size_t scale_head_offset = static_cast<size_t>(h) * seq_len;

    float m_val = -INFINITY;
    float l_val = 0.0f;

    for (int s = s_start + warp_id; s < s_end; s += kNumWarps) {
        const int8_t* k_row = K_int8 + kv_head_offset + static_cast<size_t>(s) * head_dim;
        const int8_t* v_row = V_int8 + kv_head_offset + static_cast<size_t>(s) * head_dim;
        const float ks = __ldg(k_scale + scale_head_offset + s);
        const float vs = __ldg(v_scale + scale_head_offset + s);

        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < kMaxElems; ++i) {
            const int d = lane + i * kWarpSize;
            if (d < head_dim) {
                dot = fmaf(q_reg[i], static_cast<float>(__ldg(k_row + d)), dot);
            }
        }
        #pragma unroll
        for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, offset);
        }

        const float score = dot * ks;
        const float m_new = fmaxf(m_val, score);
        const float alpha = exp2f(m_val - m_new);
        const float p = exp2f(score - m_new);
        l_val = l_val * alpha + p;
        m_val = m_new;

        const float pv = p * vs;
        #pragma unroll
        for (int i = 0; i < kMaxElems; ++i) {
            const int d = lane + i * kWarpSize;
            if (d < head_dim) {
                o_reg[i] = fmaf(pv, static_cast<float>(__ldg(v_row + d)), o_reg[i] * alpha);
            }
        }
    }

    __shared__ float smem_m[kNumWarps];
    __shared__ float smem_l[kNumWarps];
    __shared__ float smem_o[kNumWarps][256];

    if (lane == 0) {
        smem_m[warp_id] = m_val;
        smem_l[warp_id] = l_val;
    }
    #pragma unroll
    for (int i = 0; i < kMaxElems; ++i) {
        const int d = lane + i * kWarpSize;
        if (d < head_dim) {
            smem_o[warp_id][d] = o_reg[i];
        }
    }
    __syncthreads();

    float m_block = -INFINITY;
    #pragma unroll
    for (int w = 0; w < kNumWarps; ++w) {
        m_block = fmaxf(m_block, smem_m[w]);
    }
    float l_block = 0.0f;
    float w_warp[kNumWarps];
    #pragma unroll
    for (int w = 0; w < kNumWarps; ++w) {
        const float lw = smem_l[w];
        const float ww = (lw > 0.0f) ? exp2f(smem_m[w] - m_block) : 0.0f;
        w_warp[w] = ww;
        l_block += lw * ww;
    }

    const int slot = h * num_splits + split_id;
    if (num_splits == 1) {
        const float inv_l = (l_block > 0.0f) ? (1.0f / l_block) : 0.0f;
        float* out_ptr = output + static_cast<size_t>(h) * head_dim;
        for (int d = tid; d < head_dim; d += kNumWarps * kWarpSize) {
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < kNumWarps; ++w) {
                acc = fmaf(smem_o[w][d], w_warp[w], acc);
            }
            out_ptr[d] = acc * inv_l;
        }
    } else {
        if (tid == 0) {
            partial_m[slot] = m_block;
            partial_l[slot] = l_block;
        }
        float* po_ptr = partial_o + static_cast<size_t>(slot) * head_dim;
        for (int d = tid; d < head_dim; d += kNumWarps * kWarpSize) {
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < kNumWarps; ++w) {
                acc = fmaf(smem_o[w][d], w_warp[w], acc);
            }
            po_ptr[d] = acc;
        }
    }
}

__global__ void int8_kv_combine_kernel(
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float* __restrict__ partial_o,
    float* __restrict__ output,
    int head_dim,
    int num_splits) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int base = h * num_splits;

    __shared__ float smem_w[kMaxSplits];
    __shared__ float smem_inv_l;

    if (tid == 0) {
        float m_global = -INFINITY;
        for (int s = 0; s < num_splits; ++s) {
            m_global = fmaxf(m_global, partial_m[base + s]);
        }
        float l_global = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            const float ls = partial_l[base + s];
            const float ws = (ls > 0.0f) ? exp2f(partial_m[base + s] - m_global) : 0.0f;
            smem_w[s] = ws;
            l_global += ls * ws;
        }
        smem_inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    }
    __syncthreads();

    const float inv_l = smem_inv_l;
    float* out_ptr = output + static_cast<size_t>(h) * head_dim;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            const float ws = smem_w[s];
            if (ws > 0.0f) {
                acc = fmaf(partial_o[static_cast<size_t>(base + s) * head_dim + d], ws, acc);
            }
        }
        out_ptr[d] = acc * inv_l;
    }
}

int choose_num_splits(int num_heads, int seq_len) {
    if (seq_len <= 256) {
        return 1;
    }
    int target_blocks = 256;
    int splits = (target_blocks + num_heads - 1) / num_heads;
    int max_by_seq = seq_len / 256;
    if (max_by_seq < 1) {
        max_by_seq = 1;
    }
    if (splits > max_by_seq) {
        splits = max_by_seq;
    }
    if (splits > kMaxSplits) {
        splits = kMaxSplits;
    }
    if (splits < 1) {
        splits = 1;
    }
    return splits;
}

}  // namespace

extern "C" void solve(const float* Q, const int8_t* K_int8, const int8_t* V_int8,
                      const float* k_scale, const float* v_scale, float* output, int num_heads,
                      int seq_len, int head_dim) {
    if (num_heads <= 0 || seq_len <= 0 || head_dim <= 0) {
        return;
    }

    const int num_splits = choose_num_splits(num_heads, seq_len);
    const float q_scale = rsqrtf(static_cast<float>(head_dim)) * kLog2E;

    float* partial_m = nullptr;
    float* partial_l = nullptr;
    float* partial_o = nullptr;
    if (num_splits > 1) {
        const size_t total_slots = static_cast<size_t>(num_heads) * num_splits;
        const size_t total_floats = total_slots * (2 + static_cast<size_t>(head_dim));
        float* buf = g_workspace.ensure(total_floats);
        partial_m = buf;
        partial_l = partial_m + total_slots;
        partial_o = partial_l + total_slots;
    }

    const dim3 grid(num_heads, num_splits);
    constexpr int kBlockThreads = 128;

    if (head_dim == 128) {
        int8_kv_split_fast_kernel<128, kBlockThreads><<<grid, kBlockThreads>>>(
            Q, K_int8, V_int8, k_scale, v_scale, partial_m, partial_l, partial_o, output,
            seq_len, num_splits, q_scale);
    } else if (head_dim == 64) {
        int8_kv_split_fast_kernel<64, kBlockThreads><<<grid, kBlockThreads>>>(
            Q, K_int8, V_int8, k_scale, v_scale, partial_m, partial_l, partial_o, output,
            seq_len, num_splits, q_scale);
    } else if (head_dim == 256) {
        int8_kv_split_fast_kernel<256, kBlockThreads><<<grid, kBlockThreads>>>(
            Q, K_int8, V_int8, k_scale, v_scale, partial_m, partial_l, partial_o, output,
            seq_len, num_splits, q_scale);
    } else {
        int8_kv_split_generic_kernel<<<grid, kBlockThreads>>>(
            Q, K_int8, V_int8, k_scale, v_scale, partial_m, partial_l, partial_o, output,
            seq_len, head_dim, num_splits, q_scale);
    }

    if (num_splits > 1) {
        const int combine_threads = (head_dim <= 128) ? 128 : 256;
        int8_kv_combine_kernel<<<num_heads, combine_threads>>>(
            partial_m, partial_l, partial_o, output, head_dim, num_splits);
    }
}
