#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>

namespace {

constexpr int kD = 512;
constexpr int kNumQHeads = 8;
constexpr int kNumKVHeads = 2;
constexpr int kHeadDim = 64;
constexpr int kQDim = kNumQHeads * kHeadDim;    // 512
constexpr int kKVDim = kNumKVHeads * kHeadDim;  // 128
constexpr int kGqaGroups = kNumQHeads / kNumKVHeads;  // 4
constexpr int kFfnHidden = 1408;
constexpr float kRmsEps = 1e-5f;

// Weight buffer offsets
constexpr size_t kORms1W = 0;
constexpr size_t kOWq = kORms1W + kD;
constexpr size_t kOWk = kOWq + static_cast<size_t>(kQDim) * kD;
constexpr size_t kOWv = kOWk + static_cast<size_t>(kKVDim) * kD;
constexpr size_t kOWo = kOWv + static_cast<size_t>(kKVDim) * kD;
constexpr size_t kORms2W = kOWo + static_cast<size_t>(kD) * kD;
constexpr size_t kOWGate = kORms2W + kD;
constexpr size_t kOWUp = kOWGate + static_cast<size_t>(kFfnHidden) * kD;
constexpr size_t kOWDown = kOWUp + static_cast<size_t>(kFfnHidden) * kD;

float* g_base_ws = nullptr;
size_t g_base_cap = 0;

float* ensure_base_ws(size_t floats_needed) {
    if (floats_needed > g_base_cap) {
        if (g_base_ws != nullptr) {
            cudaFree(g_base_ws);
            g_base_ws = nullptr;
        }
        cudaMalloc(&g_base_ws, floats_needed * sizeof(float));
        g_base_cap = floats_needed;
    }
    return g_base_ws;
}

__global__ __launch_bounds__(256) void rmsnorm_baseline_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int seq_len) {
    __shared__ float s_sum[256];
    const int row = static_cast<int>(blockIdx.x);
    if (row >= seq_len) return;
    const int tid = static_cast<int>(threadIdx.x);
    const float* x_row = x + static_cast<size_t>(row) * kD;
    float* out_row = out + static_cast<size_t>(row) * kD;

    float sq = 0.0f;
    for (int d = tid; d < kD; d += 256) {
        const float v = x_row[d];
        sq += v * v;
    }
    s_sum[tid] = sq;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) s_sum[tid] += s_sum[tid + off];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(s_sum[0] / static_cast<float>(kD) + kRmsEps);
    for (int d = tid; d < kD; d += 256) {
        out_row[d] = x_row[d] * inv_rms * w[d];
    }
}

// C[M, N] = A[M, K] @ B[N, K]^T
__global__ __launch_bounds__(256) void linear_nt_baseline_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M,
    int N,
    int K) {
    __shared__ float sA[16][16];
    __shared__ float sB[16][16];
    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int row = static_cast<int>(blockIdx.y) * 16 + ty;
    const int col = static_cast<int>(blockIdx.x) * 16 + tx;

    float sum = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 16) {
        sA[ty][tx] = (row < M && k0 + tx < K) ? A[static_cast<size_t>(row) * K + k0 + tx] : 0.0f;
        sB[ty][tx] = (col < N && k0 + ty < K) ? B[static_cast<size_t>(col) * K + k0 + ty] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            sum = fmaf(sA[ty][k], sB[k][tx], sum);
        }
        __syncthreads();
    }
    if (row < M && col < N) {
        C[static_cast<size_t>(row) * N + col] = sum;
    }
}

__global__ __launch_bounds__(256) void rope_inplace_baseline_kernel(
    float* __restrict__ qk,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    int seq_len,
    int num_heads) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int half_d = kHeadDim / 2;  // 32
    const int total = seq_len * num_heads * half_d;
    if (idx >= total) return;

    const int d = idx % half_d;
    const int sh = idx / half_d;
    const int h = sh % num_heads;
    const int s = sh / num_heads;

    float* vec = qk + (static_cast<size_t>(s) * num_heads + h) * kHeadDim;
    const float q1 = vec[d];
    const float q2 = vec[d + half_d];
    const float c = cos_tab[static_cast<size_t>(s) * half_d + d];
    const float sn = sin_tab[static_cast<size_t>(s) * half_d + d];
    vec[d] = q1 * c - q2 * sn;
    vec[d + half_d] = q1 * sn + q2 * c;
}

__global__ __launch_bounds__(64) void causal_gqa_naive_baseline_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ attn_out,
    int seq_len) {
    // 1 block of 64 threads per (s, qh)
    const int qh = static_cast<int>(blockIdx.y);
    const int s = static_cast<int>(blockIdx.x);
    if (s >= seq_len || qh >= kNumQHeads) return;

    const int kvh = qh / kGqaGroups;
    const int d = static_cast<int>(threadIdx.x);  // 0..63
    const float scale = 0.125f;

    __shared__ float s_q[kHeadDim];
    __shared__ float s_red[kHeadDim];

    s_q[d] = q[(static_cast<size_t>(s) * kNumQHeads + qh) * kHeadDim + d];
    __syncthreads();

    float max_sc = -1e30f;
    for (int j = 0; j <= s; ++j) {
        s_red[d] = s_q[d] * k[(static_cast<size_t>(j) * kNumKVHeads + kvh) * kHeadDim + d];
        __syncthreads();
        for (int off = 32; off > 0; off >>= 1) {
            if (d < off) s_red[d] += s_red[d + off];
            __syncthreads();
        }
        const float sc = s_red[0] * scale;
        if (sc > max_sc) max_sc = sc;
        __syncthreads();
    }

    float sum_exp = 0.0f;
    float acc_v = 0.0f;
    for (int j = 0; j <= s; ++j) {
        s_red[d] = s_q[d] * k[(static_cast<size_t>(j) * kNumKVHeads + kvh) * kHeadDim + d];
        __syncthreads();
        for (int off = 32; off > 0; off >>= 1) {
            if (d < off) s_red[d] += s_red[d + off];
            __syncthreads();
        }
        const float p = expf(s_red[0] * scale - max_sc);
        sum_exp += p;
        acc_v += p * v[(static_cast<size_t>(j) * kNumKVHeads + kvh) * kHeadDim + d];
        __syncthreads();
    }

    attn_out[(static_cast<size_t>(s) * kNumQHeads + qh) * kHeadDim + d] = acc_v / sum_exp;
}

__global__ __launch_bounds__(256) void add_residual_baseline_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

__global__ __launch_bounds__(256) void swiglu_baseline_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

}  // namespace

extern "C" void solve(
    const float* x,
    float* output,
    const float* weights,
    const float* cos,
    const float* sin,
    int seq_len) {
    if (seq_len <= 0) return;

    const size_t S = static_cast<size_t>(seq_len);
    const size_t ws_floats = S * kD + S * kQDim + S * kKVDim * 2 + S * kD * 3 + S * kFfnHidden * 3;
    float* p = ensure_base_ws(ws_floats);

    float* d_xnorm = p; p += S * kD;
    float* d_q = p;     p += S * kQDim;
    float* d_k = p;     p += S * kKVDim;
    float* d_v = p;     p += S * kKVDim;
    float* d_aout = p;  p += S * kD;
    float* d_aproj = p; p += S * kD;
    float* d_hid = p;   p += S * kD;
    float* d_gate = p;  p += S * kFfnHidden;
    float* d_up = p;    p += S * kFfnHidden;
    float* d_fhid = p;  p += S * kFfnHidden;

    const dim3 blk16(16, 16);
    rmsnorm_baseline_kernel<<<seq_len, 256>>>(x, weights + kORms1W, d_xnorm, seq_len);

    linear_nt_baseline_kernel<<<dim3((kQDim + 15) / 16, (seq_len + 15) / 16), blk16>>>(
        d_xnorm, weights + kOWq, d_q, seq_len, kQDim, kD);
    linear_nt_baseline_kernel<<<dim3((kKVDim + 15) / 16, (seq_len + 15) / 16), blk16>>>(
        d_xnorm, weights + kOWk, d_k, seq_len, kKVDim, kD);
    linear_nt_baseline_kernel<<<dim3((kKVDim + 15) / 16, (seq_len + 15) / 16), blk16>>>(
        d_xnorm, weights + kOWv, d_v, seq_len, kKVDim, kD);

    rope_inplace_baseline_kernel<<<(seq_len * kNumQHeads * 32 + 255) / 256, 256>>>(
        d_q, cos, sin, seq_len, kNumQHeads);
    rope_inplace_baseline_kernel<<<(seq_len * kNumKVHeads * 32 + 255) / 256, 256>>>(
        d_k, cos, sin, seq_len, kNumKVHeads);

    causal_gqa_naive_baseline_kernel<<<dim3(seq_len, kNumQHeads), 64>>>(
        d_q, d_k, d_v, d_aout, seq_len);

    linear_nt_baseline_kernel<<<dim3((kD + 15) / 16, (seq_len + 15) / 16), blk16>>>(
        d_aout, weights + kOWo, d_aproj, seq_len, kD, kD);
    add_residual_baseline_kernel<<<static_cast<unsigned>((S * kD + 255) / 256), 256>>>(
        x, d_aproj, d_hid, S * kD);

    rmsnorm_baseline_kernel<<<seq_len, 256>>>(d_hid, weights + kORms2W, d_xnorm, seq_len);

    linear_nt_baseline_kernel<<<dim3((kFfnHidden + 15) / 16, (seq_len + 15) / 16), blk16>>>(
        d_xnorm, weights + kOWGate, d_gate, seq_len, kFfnHidden, kD);
    linear_nt_baseline_kernel<<<dim3((kFfnHidden + 15) / 16, (seq_len + 15) / 16), blk16>>>(
        d_xnorm, weights + kOWUp, d_up, seq_len, kFfnHidden, kD);
    swiglu_baseline_kernel<<<static_cast<unsigned>((S * kFfnHidden + 255) / 256), 256>>>(
        d_gate, d_up, d_fhid, S * kFfnHidden);

    linear_nt_baseline_kernel<<<dim3((kD + 15) / 16, (seq_len + 15) / 16), blk16>>>(
        d_fhid, weights + kOWDown, d_aproj, seq_len, kD, kFfnHidden);
    add_residual_baseline_kernel<<<static_cast<unsigned>((S * kD + 255) / 256), 256>>>(
        d_hid, d_aproj, output, S * kD);
}
