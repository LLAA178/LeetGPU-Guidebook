### [group-normalization](https://leetgpu.com/challenges/group-normalization)
*环境: CUDA*

给定形状为 `(N, C, H, W)` 的四维激活张量 `X`，将 `C` 个通道等分为 `G` 个连续通道组（每组含 `C / G` 个通道，共 `(C / G) × H × W` 个元素）。对每个 `(n, g)` 样本通道组独立求均值 `mean` 与方差 `var`，归一化后再按逐通道参数 `gamma[c]` 与 `beta[c]` 做仿射缩放平移写入 `Y`。

用官方示例 1 走一遍计算过程：`N = 1, C = 4, H = 2, W = 2, G = 2, eps = 1e-5`，`gamma = [1, 1, 1, 1]`，`beta = [0, 0, 0, 0]`：
- 第 `0` 组包含通道 `{0, 1}` 共 8 个元素（4 个 `1.0` 和 4 个 `3.0`），均值 `mean = 2.0`，方差 `var = 1.0`，归一化后通道 `0` 全为 `-1.0`、通道 `1` 全为 `1.0`；
- 第 `1` 组包含通道 `{2, 3}` 共 8 个元素（4 个 `2.0` 和 4 个 `6.0`），均值 `mean = 4.0`，方差 `var = 4.0`（标准差 `2.0`），归一化后同样分别输出 `-1.0` 和 `1.0`。

> baseline

基线版利用 `NCHW` 下每个 `(n, g)` 组连续排布的性质，按每组 1 个线程块扫描三遍全局显存（第一遍求 `mean`，第二遍求 `var`，第三遍归一化并乘加 `gamma, beta`）：

```cuda
__global__ void group_norm_baseline_kernel(
    const float* __restrict__ X,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ Y,
    int C_per_group, int HW, int G, float eps) {
    // 第一遍归约求 mean，第二遍归约求 var 与 rstd，第三遍逐元素写回 Y
    for (int idx = threadIdx.x; idx < C_per_group * HW; idx += blockDim.x) {
        const int c = (blockIdx.x % G) * C_per_group + (idx / HW);
        y_grp[idx] = ((x_grp[idx] - mean) * rstd) * gamma[c] + beta[c];
    }
}
```

> optimized：单核“寄存器 + 共享内存 + LIFO 二级缓存”三级驻留单遍归一化 + 融合仿射流式写回

在官方性能评测规模 `N = 8, C = 512, H = 64, W = 64, G = 32` 下，输入 `X` 与输出 `Y` 各含 `16,777,216` 个浮点数（单张 `64 MiB`，即 `67.11 MB`），共划分为 `N × G = 256` 个通道组，每组占 `256 KiB`（`65,536` 个浮点数）。若拆成两个核函数做全图两遍扫描，第一遍扫过 `64 MiB` 会彻底冲刷掉 Tesla T4 的 `4 MiB` 二级缓存（L2 cache），迫使第二遍再从显存重读一遍 `64 MiB`（合计 `201.3 MB` 显存流量）；同时在内层循环逐元素做双精度转换和 `(x - mean) * scale + bias` 双指令运算也会拖慢吞吐。

优化版将全流程收敛为单次核函数启动的 **`1` 读 `1` 写（`134.22 MB` 显存流量）** 架构：
- **寄存器（`128.0 KiB`）+ 共享内存（`32.0 KiB`）+ 二级缓存（`96.0 KiB`）三级片上协同驻留**：每个 `(n, g)` 组由 1 个 `512` 线程块处理（静态共享内存约 `40.25 KiB`）。前 `8,192` 个 `float4`（`128.0 KiB`）暂存在每线程 `16` 个 `float4` 寄存器中，中间 `2,048` 个 `float4`（`32.0 KiB`）存入片上共享内存 `s_x4`，末尾 `6,144` 个 `float4`（每组 `96.0 KiB`）留在片外；归约前最后读取这 `96.0 KiB` 尾部，归约后第一时间按后进先出（LIFO）顺序优先从二级缓存重读消费它，显著压低全局显存重复读取流量。
- **内层零双精度四路平移不变累加**：整组以首元素 `ref` 为统一平移基准，每个线程用 4 组独立单精度累加器统计偏移和与偏移平方和，循环结束后每线程仅做 **1 次** 双精度归约，利用方差平移不变性 `Var(X) = Var(X - ref)` 避开低吞吐的双精度流水线阻塞与大直流偏置下的有效数字抵消。
- **逐通道线性系数合并与缓存流式提示写回**：预先在双精度下将通道仿射参数合成为斜率 `a_c = gamma[c] * rstd` 与截距 `b_c = beta[c] - mean * a_c`，并把 `HW / 4 = 1,024` 的通道整除化简为右移 `i >> 10`；写回阶段当偏移安全时每个浮点数仅执行 **1 条单精度融合乘加 `fmaf(v, a_c, b_c)`**，并通过带缓存流式提示（cache-streaming hint）的 16 字节向量存储 `st.global.cs.v4.f32` 写出 `Y`，减少 `Y` 写出流量对二级缓存中待复用输入尾部的挤占：

```cuda
// 预合并截距 b_c = beta[c] - mean * a_c 后，每个元素仅需 1 条 fmaf 配合流式宽存储写出
const int c_sub = kPow2HW4 ? (i >> hw4_shift) : (i / HW4);
const float sc = s_scale[c_sub];
const float bi = s_bias[c_sub];
store_cs_v4(&Y4[base_vec + i],
            make_float4(fmaf(v.x, sc, bi), fmaf(v.y, sc, bi),
                        fmaf(v.z, sc, bi), fmaf(v.w, sc, bi)));
```

- **全尺寸分级覆盖**：小组（`<= 4,096` 元素）走纯共享内存单遍快径；超少组数或超大单组（如 `G = 1` 类层归一化）自动切入波次均衡的多块切分向量化路径，非对齐或奇数空间尺寸则由通用标量核函数兜底。

在官方性能评测规模 `N = 8, C = 512, H = 64, W = 64, G = 32` 下（每次计时前刷空 L2 缓存，取 15 轮中位数）：三遍标量基线耗时 `1.0118 ms`，上一版双核切分耗时 `0.7023 ms`，三级片上协同驻留单核优化版降至 **`0.5552 ms`**（较双核版提速 **`1.26x`**，较基线提速 **`1.82x`**，按一读一写计等效带宽 **`241.7 GB/s`**）；提交 LeetGPU 官方 Tesla T4 实测耗时 **`0.71 ms`**，位列 **第 97.5 百分位**。

完整代码：[单组三遍标量基线](../../solutions/normalization/group-normalization-baseline.cu) · [三级片上驻留单遍向量化优化](../../solutions/normalization/group-normalization-opt.cu)
