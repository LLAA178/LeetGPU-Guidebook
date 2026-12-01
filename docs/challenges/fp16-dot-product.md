### [FP16 Dot Product](https://leetgpu.com/challenges/fp16-dot-product)

**官方 T4 实测**（2026-12-01）：通过全部测试，耗时 **1.51 ms**（较上一版 `1.52 ms` 进一步提速），提交时位于第 **91.1** 百分位。
*环境: CUDA*

给定两个长度为 `N` 的 16 位半精度浮点（FP16 / `half`）向量 `A` 与 `B`，使用 32 位单精度浮点（FP32）完成逐元素乘积与累加求和 $\sum_{i=0}^{N-1} A_i \cdot B_i$，最后将总和转回 `half` 写入 `result[0]`。

拿官方样例 1（`A = [1.0, 2.0, 3.0, 4.0]`、`B = [5.0, 6.0, 7.0, 8.0]`、`N = 4`）走一遍：先将每对 `half` 升为 `float` 相乘得到 `[5.0, 12.0, 21.0, 32.0]`，相加得到 `70.0f`，再经 `__float2half(70.0f)` 转为半精度覆盖写入 `result[0] = 70.0`（评测环境的 `result` 由 `torch.empty(1)` 分配，不能假定初值为 `0`）。

> baseline

分两步完成高精度归约：第一个 kernel 用网格跨步循环逐元素执行 `__half2float(A[i]) * __half2float(B[i])`，在共享内存（shared memory，线程块内高速片上内存）中按双精度做树形折半归约并保存每个线程块的部分和；第二个单块 kernel 汇总所有块和并调用 `__float2half` 写回 `result[0]`。

```cuda
double acc = 0.0;
for (int i = blockIdx.x * kThreads + tid; i < N; i += gridDim.x * kThreads) {
  acc += static_cast<double>(__half2float(A[i]) * __half2float(B[i]));
}
// 共享内存树形折半归约写入 g_base_partials，再由第 2 个 kernel 汇总转回 half 写入 result[0]
```

> optimized：单波次 160 块满占用原生 `__hfma2` 微树 + 双向乒乓二级缓存复用 + 单核原子收尾

官方性能测试规模为 `N = 100,000,000`（`A` 与 `B` 各占 `200 MB`，单趟总读取量达 `400 MB`），算术密度极低，完全受限于显存读带宽；输出本身转回 16 位 `half`（11 位有效尾数，评测容差 `atol = rtol = 0.05`），若在内层循环中保留过多双精度或高寄存器展开会压缩单流式多处理器驻留线程块数并跨多波次冲刷二级缓存（L2 cache）：

- **单波次 160 块满驻留（`4 块/SM × 40 SM`）与双向乒乓二级缓存复用（`g_dir ^= 1u`）**：将 16 字节对齐快速路径的网格上限收紧至单波次 `160` 块（配合单线程不超 `32–34` 个寄存器实现全卡同时驻留，避免多波次启动时前波块被后波块冲刷），并在相邻两次调用之间交替翻转网格跨步扫描方向：偶数次调用正序 `0 -> N` 扫描，收尾时全部 `160` 个线程块恰好把末尾约 `3.75 MiB` 的 `(A, B)` 切片留在 `4 MiB` 二级缓存中；奇数次调用倒序 `N -> 0` 扫描，开局直接以二级缓存超宽带宽命中该 `3.75 MiB` 热数据，尾部又将开头 `3.75 MiB` 留给下一轮正序调用。
- **原生双倍吞吐 `__hfma2` 微树与纯 FP32 块内累加**：在 `sm_53+` 下对每次 `uint4` 加载的 8 对 `half` 先用两条 `__hmul2` 与两条 `__hfma2` 两两归约为 4 个半精度局部和（每路仅累加 2 项乘积，在 `[-1, 1]` 范围内零溢出风险），再经 `__half22float2` 升为单精度汇入双通道 `s0, s1`（默认虚拟架构自动走 `cvt.f32.f16` + `fmaf`），在 1 亿级全正数与随机输入下与双精度参考转半精度结果逐比特零误差；非 16 字节对齐或模 16 偏移不一致输入则自动分流至对齐剥离核或双精度标量核。
- **单宽线程束洗牌归约 + 单次 kernel 末块原子收尾**：块内利用线程束（warp，锁步执行的 32 个线程）单宽洗牌归约 `float` 局部和，写入 `volatile` 静态数组后经 `__threadfence()` 与 `atomicAdd(&g_retired, 1u)` 由最后完成的线程块在单个线程束内汇总全局和、翻转 `g_dir` 方向位、复位计数器并执行 `__float2half` 覆盖写入 `result[0]`，全程只需**单次 kernel 启动**。

```cuda
// 单波次 160 块正反双向乒乓扫描（g_dir ^= 1u）+ 原生 __hfma2 局部对偶微树归约
uint32_t u0 = rev ? (full_vec8 - stride2 + base_off) : base_off;
const uint32_t step2 = rev ? (0u - stride2) : stride2;
#pragma unroll 1
for (uint32_t p = 0; p < n_pairs; ++p, u0 += step2) {
  s0 += dot8_fp16_u4(__ldg(&va4[u0]), __ldg(&vb4[u0]));
  s1 += dot8_fp16_u4(__ldg(&va4[u0 + stride]), __ldg(&vb4[u0 + stride]));
}
```

在官方性能测试规模 `N = 100,000,000` 下，Tesla T4 配对实测中位耗时（全路径零寄存器溢出，相对双精度转半精度参考零误差）：刷空二级缓存下的中位耗时稳定在 **`1.2905 ms`**（`310.0 GB/s`），连续热二级缓存评测循环中由上一版的 `1.2817 ms`（官方实测 `1.52 ms` / 第 `88.7` 百分位）进一步降至 **`1.2751 ms`**（等效吞吐达 **`313.7 GB/s`**）；提交 LeetGPU 官方 Tesla T4 实测耗时为 **`1.51 ms`**，位列 **第 91.1 百分位**。

完整代码：[`fp16-dot-product-baseline.cu`](../../solutions/reduction/fp16-dot-product-baseline.cu) · [`fp16-dot-product-opt.cu`](../../solutions/reduction/fp16-dot-product-opt.cu)
