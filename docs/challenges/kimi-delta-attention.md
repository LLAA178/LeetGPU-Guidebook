### [kimi-delta-attention](https://leetgpu.com/challenges/kimi-delta-attention)

**官方 T4 实测**（2026-11-30）：优化版通过全部测试，耗时 **12.27 ms**，提交时位于第 **75.0** 百分位。
*环境: CUDA*

一句话：按时间步维护一个逐通道衰减的关联记忆矩阵 $S_t \in \mathbb{R}^{d \times d}$，每一步先按 $\alpha_t$ 逐行衰减旧状态，再用 delta rule（增量更新规则）按 $k_t$ 擦除旧值并写入新值 $v_t$，最后用 $q_t$ 读出输出 $o_t = S_t^\top q_t$。

用一个 $d=2$ 的小例子看清每一步：初始 $S_0 = 0$。第 1 步 $k_1=(1,0), v_1=(1,2), \alpha_1=(1,1), \beta_1=1$，衰减后仍为 $0$，更新得到 $S_1 = k_1 v_1^\top = \begin{bmatrix}1 & 2 \\ 0 & 0\end{bmatrix}$，用 $q_1=(1,0)$ 读出 $o_1=(1,2)$。第 2 步 $\alpha_2=(0.5, 0.5)$ 先把 $S_1$ 衰减成 $\begin{bmatrix}0.5 & 1 \\ 0 & 0\end{bmatrix}$，再按 $k_2=(0,1), v_2=(2,0), \beta_2=0.5$ 把第 2 行更新为 $(1,0)$，得到 $S_2 = \begin{bmatrix}0.5 & 1 \\ 1 & 0\end{bmatrix}$，用 $q_2=(1,1)$ 读出 $o_2=(1.5, 1)$。

观察递推公式可以发现一个关键结构：**状态矩阵 $S$ 的每一列 $S[:, j]$ 彼此完全独立**。每一步中，第 $j$ 列的衰减、点积 $k_t^\top S[:, j]$、增量更新和输出 $q_t^\top S[:, j]$ 都只依赖该列自身。

> baseline

每个 thread block（线程块）负责一个 `(batch, col j)`，块内 128 个线程各持有一个状态元素 `s = S[tid, j]` 放在寄存器里，每一步用 shared memory（片上共享内存）做两次块内规约分别算出 $k_t^\top S[:, j]$ 和 $q_t^\top S[:, j]$。

```CUDA
__global__ void kimi_delta_attention_baseline_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    float* __restrict__ output,
    int seq_len,
    int d) {
  const int b = blockIdx.y;
  const int j = blockIdx.x;
  const int tid = threadIdx.x;
  if (j >= d) return;

  __shared__ float smem[128];
  float s = 0.0f;
  const int batch_seq_base = b * seq_len;

  for (int t = 0; t < seq_len; ++t) {
    const int row_offset = (batch_seq_base + t) * d;
    const float a_val = (tid < d) ? alpha[row_offset + tid] : 0.0f;
    const float k_val = (tid < d) ? K[row_offset + tid] : 0.0f;
    const float q_val = (tid < d) ? Q[row_offset + tid] : 0.0f;

    s *= a_val;
    smem[tid] = k_val * s;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
      if (tid < stride) smem[tid] += smem[tid + stride];
      __syncthreads();
    }
    const float kS = smem[0];
    __syncthreads();

    const float delta = beta[batch_seq_base + t] * (V[row_offset + j] - kS);
    if (tid < d) s += k_val * delta;

    smem[tid] = q_val * s;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
      if (tid < stride) smem[tid] += smem[tid + stride];
      __syncthreads();
    }
    if (tid == 0) output[row_offset + j] = smem[0];
    __syncthreads();
  }
}
```

> 优化点

- **多列复用输入，大幅减少全局访存**：baseline 中每一列独立起一个 block，导致 $Q, K, \alpha$ 被重复从显存读 $d$ 遍。优化版让一个 block 同时负责 16 列，一次性用 `float4` 向量化加载连续 `kTileT = 16` 个时间步的 $Q, K, \alpha$ 到 shared memory，所有列共享这份片上数据。
- **子 warp 洗牌规约替代块内同步**：对 $d=128$ 的主流路径，用 8 个线程（quarter-warp，四分之一线程束）负责一列，每个线程在 4 个 `float4` 寄存器中常驻 16 个状态元素。点积规约只需 3 次 `__shfl_xor_sync`（寄存器间洗牌指令），彻底去掉时间步循环内部的 `__syncthreads()` 同步屏障。
- **合并读写 $V$ 与 `output`**：同一 block 负责连续的 16 列，每个时间步块的 $V$ 读取和 `output` 写回都按连续地址合并访存，同时保持 0 字节寄存器溢出（register spill）。

> optimized

针对 `d == 128` 走 8 线程/列、`kTileT = 16` 的 `float4` 向量化快速路径，其余任意 $1 \le d \le 128$ 走 1 warp（32 线程）/列的通用路径：

```CUDA
__device__ __forceinline__ float quarter_warp_sum(float val) {
  val += __shfl_xor_sync(0xffffffffu, val, 4, 8);
  val += __shfl_xor_sync(0xffffffffu, val, 2, 8);
  val += __shfl_xor_sync(0xffffffffu, val, 1, 8);
  return val;
}

// d == 128 快速路径核心循环：每 16 个时间步同步一次，状态常驻 4 个 float4 寄存器
for (int dt = 0; dt < steps; ++dt) {
  const float4 a0 = A_smem[dt][lane],      a1 = A_smem[dt][lane + 8];
  const float4 a2 = A_smem[dt][lane + 16], a3 = A_smem[dt][lane + 24];
  const float4 k0 = K_smem[dt][lane],      k1 = K_smem[dt][lane + 8];
  const float4 k2 = K_smem[dt][lane + 16], k3 = K_smem[dt][lane + 24];
  const float4 q0 = Q_smem[dt][lane],      q1 = Q_smem[dt][lane + 8];
  const float4 q2 = Q_smem[dt][lane + 16], q3 = Q_smem[dt][lane + 24];

  s0.x *= a0.x; s0.y *= a0.y; s0.z *= a0.z; s0.w *= a0.w;
  s1.x *= a1.x; s1.y *= a1.y; s1.z *= a1.z; s1.w *= a1.w;
  s2.x *= a2.x; s2.y *= a2.y; s2.z *= a2.z; s2.w *= a2.w;
  s3.x *= a3.x; s3.y *= a3.y; s3.z *= a3.z; s3.w *= a3.w;

  float kS = quarter_warp_sum(
      k0.x * s0.x + k0.y * s0.y + k0.z * s0.z + k0.w * s0.w +
      k1.x * s1.x + k1.y * s1.y + k1.z * s1.z + k1.w * s1.w +
      k2.x * s2.x + k2.y * s2.y + k2.z * s2.z + k2.w * s2.w +
      k3.x * s3.x + k3.y * s3.y + k3.z * s3.z + k3.w * s3.w);

  const float delta = B_smem[dt] * (V_smem[dt][g] - kS);
  s0.x = fmaf(k0.x, delta, s0.x); /* 其余 15 个分量同式 */

  float o = quarter_warp_sum(
      q0.x * s0.x + q0.y * s0.y + q0.z * s0.z + q0.w * s0.w +
      q1.x * s1.x + q1.y * s1.y + q1.z * s1.z + q1.w * s1.w +
      q2.x * s2.x + q2.y * s2.y + q2.z * s2.z + q2.w * s2.w +
      q3.x * s3.x + q3.y * s3.y + q3.z * s3.z + q3.w * s3.w);

  if (lane == 0) O_smem[dt][g] = o;
}
```

完整代码：
- [baseline 实现](../../solutions/transformer/kimi_delta_attention_baseline.cu)
- [optimized 实现](../../solutions/transformer/kimi_delta_attention_opt.cu)
