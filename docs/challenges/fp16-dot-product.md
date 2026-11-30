### [fp16-dot-product](https://leetgpu.com/challenges/fp16-dot-product)

**官方 T4 实测**（2026-11-30）：优化版通过全部测试，耗时 **1.52 ms**，提交时位于第 **88.7** 百分位。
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

> optimized：整波次 480 块 `uint4` 双通道纯 FP32 树形乘加 + 硬件半精度解包 + 单核原子收尾

官方性能测试规模为 `N = 100,000,000`（`A` 与 `B` 各占 `200 MB`，单趟总读取量达 `400 MB`），算术密度极低，完全受限于显存读带宽；输出本身转回 16 位 `half`（11 位有效尾数，评测容差 `atol = rtol = 0.05`），若在内层循环与块间归约中引入 64 位 `double` 会把寄存器推高至 56 个并拖累驻留并发度：

- **运行时 16 字节对齐剥离 + 整波次 480 块 `uint4` 双路加载**：当 `A` 与 `B` 的模 16 字节偏移相同时，先根据实时地址剥离开头 `0..7` 个元素和末尾余数，使主体指针严格满足硬件 16 字节对齐；网格上限设为整波次 `480` 块（`3 × 160` / `4 × 120` 整波驻留），主循环每步用 `uint4` 发起 2 对 128 位 `__ldg` 只读加载（单步吞吐 16 对 `half`、64 字节），将单核寄存器占用从 56 个压降至 32/41 个；若两路基地址偏移不一致则自动回退到 8 路展开标量核保证访存安全。
- **硬件半精度解包 `fmaf` + 24.5 万独立单精度通道归约**：在 `sm_53+` 下调用原生 `__half22float2`（默认架构下使用硬件 `cvt.f32.f16` 指令）直接将 32 位打包半字解包为单精度数并执行融合乘加 `fmaf`；全网格 `480 × 256 × 2 = 245,760` 条独立单精度累加通道在 `N = 100,000,000` 下每通道仅累加约 `51` 组 `uint4`（约 `408` 对乘积），转回 `half` 时与双精度参考值逐比特零误差，同时彻底消除全部双精度运算。
- **单宽线程束洗牌归约 + 单次 kernel 末块原子收尾**：块内利用线程束（warp，锁步执行的 32 个线程）单宽洗牌归约 `float` 局部和，写入 `volatile` 静态数组后经 `__threadfence()` 与 `atomicAdd(&g_retired, 1u)` 由最后完成的线程块汇总全局和、复位计数器并执行 `__float2half` 覆盖写入 `result[0]`（单块输入直接写回），全程只需**单次 kernel 启动**。

```cuda
// 整波次 480 块双路 uint4 128 位只读加载 + 纯 FP32 双通道平衡树乘加（零 double 开销）
for (; idx + stride < num_vec8; idx += stride2) {
  const uint4 a0 = __ldg(&va4[idx]);          const uint4 b0 = __ldg(&vb4[idx]);
  const uint4 a1 = __ldg(&va4[idx + stride]); const uint4 b1 = __ldg(&vb4[idx + stride]);
  s0 += dot8_fp16_u4(a0, b0);
  s1 += dot8_fp16_u4(a1, b1);
}
```

以 128 位 `uint4` 网格跨步加载拉满全卡显存分区并发、去掉双精度寄存器与洗牌负担并省掉二次启动开销后，`400 MB` 半精度向量的点积直接贴合硬件物理读带宽上限。在官方性能测试规模 `N = 100,000,000` 下（每次计时前刷空 16 MiB L2 缓存，取 25 轮中位数），实测中位耗时从基线的 `1.95 ms`（上一版混合精度核 `1.2923 ms`）进一步降至 **`1.2907 ms`**（有效显存读带宽达 **`309.9 GB/s`**，相对双精度转半精度参考零误差）。

完整代码：[`fp16-dot-product-baseline.cu`](../../solutions/reduction/fp16-dot-product-baseline.cu) · [`fp16-dot-product-opt.cu`](../../solutions/reduction/fp16-dot-product-opt.cu)
