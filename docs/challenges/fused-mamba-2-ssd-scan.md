### [fused-mamba-2-ssd-scan](https://leetgpu.com/challenges/fused-mamba-2-ssd-scan)

**官方 T4 实测**（2026-11-30）：优化版通过全部测试，耗时 **5.64 ms**，提交时位于第 **85.7** 百分位。
*环境: CUDA*

融合计算 Mamba-2 选择性状态空间对偶（SSD）层：对每个批次 `b` 与注意力头 `h`（对应分组 `g = h / (num_heads / num_groups)`），从零初值开始维护形状为 `[head_dim, state_dim]` 的二维状态矩阵 `S`，沿时间步 `t = 0 .. seq_len - 1` 依次执行步长 `softplus` 离散化、标量指数衰减与秩 1 状态更新、`C` 向量内积读出、`D` 跳跃连接叠加以及 `silu(z)` 门控输出，将结果写入 `y`。

以官方示例（`batch = 1, seq_len = 3, num_heads = 1, head_dim = 2, num_groups = 1, state_dim = 2`）为例，给定 `dt = 0, dt_bias = [0], A = [-1], D = [0.5]` 且 `z` 全为 `1`，则每步离散步长恒为 `Δ = ln(1 + e^0) = ln 2 ≈ 0.6931`，单步状态衰减系数为 `e^(-ln 2) = 0.5`，门控系数为 `silu(1) = 1 / (1 + e^-1) ≈ 0.7311`：
1. **`t = 0`（初始注入）**：输入 `x_0 = [1, 2], B_0 = [1, 0], C_0 = [1, 0]`。旧状态为 `0`，注入外积 `Δ · x_0 B_0^T` 后得到 `S_0 = ln 2 · [[1, 0], [2, 0]]`；右乘 `C_0` 得到 `[ln 2, 2 ln 2]`，加上 `0.5 · x_0 = [0.5, 1.0]` 再乘 `silu(1)`，写出 `y_0 ≈ [0.8723, 1.7445]`。
2. **`t = 1`（先衰减再叠加）**：输入 `x_1 = [0, -1], B_1 = [0, 1], C_1 = [1, 1]`。`S_0` 先乘 `0.5` 再加上 `Δ · x_1 B_1^T`，更新为 `S_1 = ln 2 · [[0.5, 0], [1, -1]]`；右乘 `C_1` 并叠加 `0.5 · x_1` 得到 `[0.5 ln 2, -0.5]`，乘上 `silu(1)` 后写出 `y_1 ≈ [0.2534, -0.3655]`。

> baseline：单线程单通道串行扫描

基线版按 `(b, h, p)` 将每行状态拆给一个独立线程，在局部数组 `state[128]` 中沿时间维串行推进：

```cuda
const float delta = softplus_f32(dt[bth] + bias_h);
const float decay = expf(delta * a_h);
const float x_val = x[x_idx];
const float xd = delta * x_val;

float ssm = 0.0f;
for (int n = 0; n < state_dim; ++n) {
    const float st = fmaf(decay, state[n], xd * B[bc_base + n]);
    state[n] = st;
    ssm = fmaf(st, C[bc_base + n], ssm);
}
y[x_idx] = fmaf(d_h, x_val, ssm) * silu_f32(z[x_idx]);
```

在性能评测规模 `batch = 2, seq_len = 4096, num_heads = 32, head_dim = 64, num_groups = 4, state_dim = 128` 下，单个线程独自持有 128 个状态浮点数会超出寄存器预算并溢出到本地显存；同时同一分组内 `512` 条 `(h, p)` 通道每个时间步都会重复从全局显存读取同一份 `B`、`C` 与 `dt`。

> optimized：16 线程半束四通道寄存器复用 + 5 步蝶形洗牌归约 + 双缓冲软件流水

观察状态更新公式可以发现：若用 4 线程子束仅维护单条通道，每个时间步都需从片上共享内存（shared memory）发射 16 条 `LDS.128` 读取 `B` 与 `C`，使核函数受限于共享内存带宽与块内多重同步屏障。优化版通过重组半线程束分工与双缓冲流水彻底打通片上吞吐：

- **16 线程半束并持 4 条通道将共享内存读取砍至四分之一**：让每个 16 线程半束（`hlane = tid & 15`）同时协作持有连续 4 条通道 `p0..p3`，单线程在同为 32 个状态浮点数（4 通道 × 2 个 `float4`）的寄存器预算下，每步仅需无冲突多播读取 2 个 `B` 向量与 2 个 `C` 向量（共 4 条 `LDS.128`）即可在寄存器内复用于全部 4 条通道的乘加更新。
- **零 `x`/`y` 共享内存直通 + 5 次异或洗牌蝶形归约**：将时间窗内各步 × 4 条通道的 `x` 与 `z` 直接按 `hlane = 4 * sl + c` 驻留在 16 条线程寄存器中（与同一线程束的另一半恰好拼成满利用率的 32 字节显存扇区读写），通过子束洗牌广播 `x0..x3`；每步 4 条通道的 16 路部分内积通过两轮奇偶交错合并与三轮异或归约，仅需 5 条 `__shfl_xor_sync` 指令即把各步对应的通道内积精准投递到目标写出线程寄存器，彻底省去 `s_x`、`s_ssm` 共享内存及额外的读写同步屏障。
- **双缓冲软件流水与硬件特殊函数门控**：开辟双份 `s_B4[2]`/`s_C4[2]` 缓冲区，在计算当前时间窗的乘加前先行把下一时间窗的全局 `__ldg` 加载发射到预取寄存器中以掩盖显存延迟，每时间窗仅保留唯一一次 `__syncthreads()`；同时对 `softplus`、指数衰减与 `silu(z)` 采用硬件特殊函数 `__expf`、`__logf` 与 `__fdividef` 加速。

```cuda
// 16 线程半束仅发射 4 条 LDS.128 读取 B/C 并复用于 4 条通道，再用 5 次蝶形洗牌归约全部内积
const float4 bv0 = s_B4[cur][s][hlane], bv1 = s_B4[cur][s][hlane + 16];
const float4 cv0 = s_C4[cur][s][hlane], cv1 = s_C4[cur][s][hlane + 16];
update_chan_state(st0[0], st1[0], decay, delta * x0, bv0, bv1);
update_chan_state(st0[1], st1[1], decay, delta * x1, bv0, bv1);
update_chan_state(st0[2], st1[2], decay, delta * x2, bv0, bv1);
update_chan_state(st0[3], st1[3], decay, delta * x3, bv0, bv1);
const float v = butterfly_reduce4_halfwarp(
    dot8_f32(st0[0], cv0, st1[0], cv1), dot8_f32(st0[1], cv0, st1[1], cv1),
    dot8_f32(st0[2], cv0, st1[2], cv1), dot8_f32(st0[3], cv0, st1[3], cv1), hlane);
```

在官方评测规模 `batch = 2, seq_len = 4096, num_heads = 32, head_dim = 64, num_groups = 4, state_dim = 128` 下，本地 Tesla T4 刷空二级缓存实测中位耗时从基线 `55.32 ms` 降至 **`4.13 ms`**（最佳 `3.29 ms`，提速 **`13.4x`**）。

完整代码：[`fused-mamba2-ssd-scan-baseline.cu`](../../solutions/reduction/fused-mamba2-ssd-scan-baseline.cu) · [`fused-mamba2-ssd-scan-opt.cu`](../../solutions/reduction/fused-mamba2-ssd-scan-opt.cu)
