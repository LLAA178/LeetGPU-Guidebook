### [Fused Residual Add and LayerNorm with Saved Statistics](https://leetgpu.com/challenges/fused-residual-add-and-layernorm-with-saved-statistics)

**官方 T4 实测**（2026-12-01）：通过全部测试，耗时 **4.69 ms**（较上一版 `4.72 ms` 进一步提速），提交时位于第 **95.2** 百分位。
*环境: CUDA*

将子层输出 `x`（形状 `[N, C]`）与残差流 `residual`（形状 `[N, C]`）逐元素相加得到更新后的残差流 `residual_out = h = x + residual`，在同一遍扫描内计算每行的总体均值 `mean`（形状 `[N]`）与标准差倒数 `rstd = 1 / sqrt(var(h) + eps)`（形状 `[N]`），并乘上可学习缩放 `gamma`（形状 `[C]`）加偏置 `beta`（形状 `[C]`）输出层归一化结果 `y = (h - mean) * rstd * gamma + beta`。

用官方样例（`N = 2, C = 4, eps = 1e-5`，`gamma = [1, 2, 1, 0.5]`，`beta = [0, 0, 1, 0]`）走一遍：
1. **残差相加**：第 0 行 `h[0] = [1, 2, 3, 4] + [1, 0, -1, 0] = [2, 2, 2, 4]`；第 1 行 `h[1] = [0, 0, 2, 2] + [1, 1, -1, -1] = [1, 1, 1, 1]`，原样写入 `residual_out`。
2. **统计量与仿射归一化**：第 0 行均值 `mean[0] = 2.5`，中心化平方均值 `var = ((3 × 0.25) + 2.25) / 4 = 0.75`，`rstd[0] = 1 / sqrt(0.75001) ≈ 1.1547`，代入 `gamma`、`beta` 得 `y[0] ≈ [-0.5773, -1.1547, 0.4227, 0.8660]`；第 1 行元素全相等，`mean[1] = 1.0`、方差为 `0`、`rstd[1] = 1 / sqrt(1e-5) ≈ 316.2278`，中心化差全零故 `y[1] = beta = [0, 0, 1, 0]`。

> baseline

基础版每行分配一个 `256` 线程块，分三趟扫描全局内存完成计算：第一趟写回 `residual_out = x + residual` 并规约行均值 `mu`；第二趟从 `residual_out` 读回元素规约中心化方差 `(h - mu)^2`；第三趟再次读回 `residual_out` 完成仿射变换写入 `y`：

```cuda
// 三趟扫描：写出 residual_out 求均值 -> 读回求中心化方差 -> 再读回写归一化输出 y
for (int j = tid; j < C; j += 256) { float h = row_x[j] + row_res[j]; row_res_out[j] = h; sum += h; }
const float mu = block_allreduce_sum<256>(sum) * inv_c;
for (int j = tid; j < C; j += 256) { float d = row_res_out[j] - mu; var_sum = fmaf(d, d, var_sum); }
const float r = rsqrtf(block_allreduce_sum<256>(var_sum) * inv_c + eps);
for (int j = tid; j < C; j += 256) row_y[j] = fmaf((row_res_out[j] - mu) * r, gamma[j], beta[j]);
```

> optimized：`512` 线程满占用率寄存器驻留 + 行首锚点平移单次双标量归约 + 二级缓存前段驻留

在官方性能规模 `N = 16,384, C = 4,096`（两读两写共 `4 × 268.44 MB = 1.074 GB` 有效载荷）下，多趟重读显存会直接损失带宽；即便将整行留在寄存器中，若用 `256` 线程分两次全块归约求均值和方差，每行仍需经历 4 次全块同步，而直接计算 `E[h^2] - E[h]^2` 又会在大直流偏移（如 `mean = 500`）下发生单精度相消：
- **`512` 线程低寄存器满占用率驻留**：对 `C = 4,096`（并扩展寄存器直驻路径至 `C <= 8,192`），改用每块 `512` 线程、每线程仅持有 `2` 个 `float4`（`8` 个单精度浮点数），将每线程寄存器占用压至 `38` 个，单流式多处理器同时驻留 `2` 块共 `1,024` 线程达到 **`100%` 线程束占用率**，且全程零双精度指令、零局部溢出。
- **行首锚点平移单次双标量归约**：以行首和 `anchor = x[row, 0] + residual[row, 0]` 为平移基准，对每个元素同步累加差值 `d = h - anchor` 与平方 `d^2`，仅通过**一次双标量洗牌归约（全块栅栏从 4 道减半至 2 道）**同时求得 `mu = anchor + E[d]` 与无相消方差 `E[d^2] - E[d]^2`，在 `+500` / `-300` 大均值偏移下依然保持 `1e-5` 级高精度。
- **二级缓存前段驻留与后段流式读写分层**：前 `96` 行（恰好约 `3.0 MiB` 输入）使用只读缓存 `__ldg` 驻留二级缓存以加速连续调用复用，其余行与全部两路输出均使用 `ld.global.cs.v4.f32` / `st.global.cs.v4.f32` 流式指令避免冲刷热缓存行。

```cuda
// 以行首元素和 anchor 平移，仅经 1 次双标量归约（2 道同步）同时算出高精度均值与方差
const float anchor = __ldg(reinterpret_cast<const float*>(&x4[row_base])) +
                     __ldg(reinterpret_cast<const float*>(&res4[row_base]));
// ... 累加 sum_d = sum(h - anchor) 与 sum_d2 = sum((h - anchor)^2) ...
block_allreduce_shifted_stats<512>(
    sum_d, sum_d2, anchor, kInv4096, eps, s_warp, &s_bcast, &mean[row], &rstd[row], &mu, &r);
```

在官方性能规模 `N = 16,384, C = 4,096` 下，Tesla T4 配对实测中位耗时（全路径零寄存器溢出）：基础版耗时 `4.16 ms`（`258.4 GB/s`），上一版 `256` 线程两轮归约版为 `3.89 ms`（官方实测 `4.72 ms` / 第 `75.0` 百分位），本版 `512` 线程单次平移归约版在刷空二级缓存下进一步降至 **`3.79 ms`**、热二级缓存连续调用下降至 **`3.78 ms`**（实测有效带宽 **`284.2 GB/s`**，评测集最大绝对误差 `2.24e-5`）；提交 LeetGPU 官方 Tesla T4 实测耗时降至 **`4.69 ms`**，跃升至 **第 95.2 百分位**。

完整代码：[三趟扫描基线实现](../../solutions/normalization/fused-residual-layernorm-baseline.cu) · [满占用率单次平移归约优化实现](../../solutions/normalization/fused-residual-layernorm-opt.cu)
