### [fused-linear-cross-entropy](https://leetgpu.com/challenges/fused-linear-cross-entropy)

**官方 T4 实测**（2026-11-30）：优化版通过全部测试，耗时 **12.46 ms**，提交时位于第 **83.3** 百分位。
*环境: CUDA*

给定形状为 `[N, D]` 的隐藏状态矩阵 `X`、形状为 `[V, D]` 的词表输出投影权重 `W` 以及长度为 `N` 的目标类别索引 `targets`，在不把完整的 `[N, V]` 对数几率矩阵（logits）落盘到全局显存的前提下，计算 `z_{i,v} = sum_d X_{i,d} W_{v,d}` 的行平均交叉熵损失 `mean_i(log(sum_v exp(z_{i,v})) - z_{i, targets[i]})` 并写入 `loss[0]`。

用官方例子 `N = 2, D = 2, V = 3`（`X = [[1, 0], [0, 2]]`、`W = [[1, 0], [0, 1], [1, 1]]`、`targets = [0, 2]`）走一遍：
1. **隐式内积**：第 0 行隐藏状态 `[1, 0]` 与 3 个词向量做点积得到 `[1, 0, 1]`，目标类别 `targets[0] = 0` 对应的值为 `1`；第 1 行 `[0, 2]` 点积得到 `[0, 2, 2]`，目标类别 `targets[1] = 2` 对应的值为 `2`。
2. **稳定对数指数和（log-sum-exp）与行均值**：每行先减去行最大值防指数溢出。第 0 行损失为 `(1 + log(e^0 + e^{-1} + e^0)) - 1 = log(2 + e^{-1}) ≈ 0.8620`；第 1 行损失为 `(2 + log(e^{-2} + e^0 + e^0)) - 2 = log(2 + e^{-2}) ≈ 0.7586`；两行取平均得到 `0.8103`。

> baseline

基线版采用无中间矩阵的流式在线归约：每个线程块并行认领 `8` 行 `X`，块内 8 个线程束（warp）沿词表维度 `v = 0 .. V - 1` 步进读取 `W[v, :]` 并计算内积，拿到单个 `z_{i,v}` 后立刻在寄存器里更新在线最大值 `m` 与缩放指数和 `d`，省掉 `N × V` 大矩阵的显存占用：

```cuda
// 算出当前词表列 v 的内积 z 后，立刻在线更新 (m, d) 并捕获目标类别对应的 z
if (z > m_local[r]) {
    d_local[r] = d_local[r] * expf(m_local[r] - z) + 1.0f;
    m_local[r] = z;
} else {
    d_local[r] += expf(z - m_local[r]);
}
if (v == tgt[r]) tgt_logit_local[r] = z;
```

> optimized：二维缓存重排 + 宽步长张量核心在线归约 + 精确单精度目标点积融合

看官方计时规模 `N = 4,096, D = 1,024, V = 32,768`：若先算出 `[4096, 32768]` 中间矩阵再求交叉熵，仅中间矩阵读写就超过 `1 GB` 全局显存，且 `274.88 GFLOP` 的矩阵乘加在纯单精度单元上耗时漫长。

优化版将二维矩阵乘分块、片上在线对数指数和与目标类别精确内积紧密协同：
- **宽步长（`BK = 32`）张量核心累加与精确目标分离**：每个线程块负责 `BM = 128` 行样本与 `BN = 128` 列词表，沿隐藏维单步推进 `BK = 32`（共享内存仅占 `20 KiB`），以 `float4`（单条 128 位指令读取 4 个连续 `float`）合并加载后转为半精度送入张量核心（Tensor Core，GPU 加速矩阵乘加的专用硬件）做单精度累加；在大词表对数指数和上零均值量化噪声天然互相抵消，而在第二阶段归约核中每个线程束单独对真实标签行 `X[i, :] · W[targets[i], :]` 做一次**全单精度精确点积**（全图仅 `4,096` 行，耗时不足 `0.1 ms`），既砍掉三分之二的张量核心指令与一半同步栅栏，又在大尺度（`scale = 40`）测试下把总误差稳稳压在平台 `1e-3` 容差的 `3.2%` 以内。
- **`GROUP_M = 16` 二维线程块重排（L2 Cache Swizzling）**：`8,192` 个分块按 16 行一组交错调度，使同一时刻活跃在 40 个流式多处理器上的词表权重条带（约 `2.5 MiB`）完整驻留在 `4 MiB` 二级缓存（L2 cache）内，避免 `128 MiB` 权重矩阵反复冲刷显存。
- **硬件特殊函数 `__expf` 片上归约与双架构自适应**：`128 × 128` 分块结果留在寄存器内通过 4 线程洗牌与硬件 `__expf` 直接归约为 `(m_tile, d_tile)`（全图仅 `1.0 MiB`），彻底免除 `512 MiB` 中间矩阵落盘；主机端通过 `cudaFuncGetAttributes` 自动探测编译架构版本，在无张量核心的编译环境下平滑回退至单参数 `__launch_bounds__` 的 `64 × 128` 寄存器分块单精度融合核：

```cuda
// 寄存器内 4 线程洗牌求完 64 列最大值 m0 后，直通硬件 __expf 累加缩放指数和 d0
m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
for (int j = 0; j < 8; ++j) {
    d0 += fast_exp_f32(acc[i][j][0] - m0) + fast_exp_f32(acc[i][j][1] - m0);
}
d0 += __shfl_xor_sync(0xffffffffu, d0, 1);
d0 += __shfl_xor_sync(0xffffffffu, d0, 2);
```

在官方性能测试规模 `N = 4,096, D = 1,024, V = 32,768` 下，本地 Tesla T4 刷空二级缓存实测中位耗时从基线 `569.55 ms` 降至 **`16.05 ms`**（最佳 `13.62 ms`，提速 **`35.5x`**，等效算力达 **`17.13 TFLOPS`**）。

完整代码：[`fused-linear-cross-entropy-baseline.cu`](../../solutions/reduction/fused-linear-cross-entropy-baseline.cu) · [`fused-linear-cross-entropy-opt.cu`](../../solutions/reduction/fused-linear-cross-entropy-opt.cu)
