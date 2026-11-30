### [Fused Residual Add and LayerNorm with Saved Statistics](https://leetgpu.com/challenges/fused-residual-add-and-layernorm-with-saved-statistics)

**官方 T4 实测**（2026-11-30）：优化版通过全部测试，耗时 **4.72 ms**，提交时位于第 **75.0** 百分位。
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

> optimized：寄存器全驻留单遍中心化规约 + 流式 `float4` 访存

在官方性能规模 `N = 16,384, C = 4,096`（两读两写共 `4 × 268.44 MB = 1.074 GB` 有效载荷）下，把 `residual_out` 反复写回再读回会额外增加两倍全局读取开销，而直接用单遍 `E[h^2] - E[h]^2` 又会在大均值偏移（如 `mean = 500`）时触发单精度灾难性相消：
- **整行驻留寄存器的单遍中心化方差**：当 `C <= 4,096` 且地址 16 字节对齐时，`256` 个线程每线程仅用 4 个 `float4`（16 个单精度寄存器）即可把整行 `4,096` 个 `h = x + residual` 全部留在寄存器中。核函数在首次流式读取 `x`、`residual` 后立即用 `st.global.cs.v4.f32` 流式写出 `residual_out`，随后完全在寄存器内完成均值规约、原地减去 `mu` 求中心化方差 `(h_i - mu)^2`（在大偏移测试下依然保持 `1e-5` 级高精度），最后结合二级缓存常驻的 `gamma`、`beta` 流式写出 `y`。
- **全尺度自适应无溢出分派**：针对 `4,096 < C <= 12,000` 切至单遍动态共享内存缓存核函数，超宽行（`C > 12,000`）切至双精度统计量两遍核函数，全部使用单参数 `__launch_bounds__` 实现零寄存器溢出，并用单步牛顿迭代 `rsqrt.approx.ftz.f32` 消除默认编译架构下的软件平方根开销。

```cuda
// 256 线程 x 4 个 float4 将整行 4096 维 h 留在寄存器：流式写出 residual_out，原地中心化求方差再流式写 y
float4 h0 = make_float4(x0.x + r0.x, x0.y + r0.y, x0.z + r0.z, x0.w + r0.w);
store_cs_v4(&res_out4[row_base + tid], h0);
// ... 线程块树形规约得到均值 mu 后原地减去 mu 计算中心化平方和，兼顾单遍带宽与高数值稳定性
h0.x -= mu; h0.y -= mu; h0.z -= mu; h0.w -= mu;
```

本地 Tesla T4 每次计时前刷空 `16 MiB` 二级缓存，在官方性能规模 `N = 16,384, C = 4,096` 下取 15 轮中位数：基础版耗时 `4.16 ms`（`258.4 GB/s`），优化版在默认编译架构与原生 `sm_75` 下均稳定在 **`3.83 ms`**（实测有效带宽达 **`280.2 GB/s`**，逼近硬件峰值，评测集最大误差 `9.54e-7`）。

完整代码：[三趟扫描基线实现](../../solutions/normalization/fused-residual-layernorm-baseline.cu) · [寄存器驻留流式单遍优化实现](../../solutions/normalization/fused-residual-layernorm-opt.cu)
