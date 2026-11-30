### [matrix-addition](https://leetgpu.com/challenges/matrix-addition)

**官方 T4 实测**（2026-11-30）：优化版通过全部测试，耗时 **0.85 ms**，提交时位于第 **38.4** 百分位。
*环境: CUDA*

给定两个行主序连续存储的 `N × N` 单精度浮点方阵 `A` 与 `B`，逐元素相加生成同维度的结果方阵 `C`，满足任意行列位置 `C[i][j] = A[i][j] + B[i][j]`。

用官方示例 1 走一遍逐位置求和过程：`N = 2`，输入方阵 `A = [[1.0, 2.0], [3.0, 4.0]]` 与 `B = [[5.0, 6.0], [7.0, 8.0]]`，四个位置分别计算 `1.0 + 5.0 = 6.0`、`2.0 + 6.0 = 8.0`、`3.0 + 7.0 = 10.0`、`4.0 + 8.0 = 12.0`，最终输出 `C = [[6.0, 8.0], [10.0, 12.0]]`。

> baseline

基线版将 `N × N` 方阵展平为长度为 `total = N * N` 的一维数组，每个线程按一维线性下标读取 `A[idx]` 与 `B[idx]` 相加写回 `C[idx]`：

```cuda
__global__ __launch_bounds__(256) void matrix_add_baseline_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    size_t total) {
    const size_t idx =
        static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
    if (idx < total) {
        C[idx] = A[idx] + B[idx];
    }
}
```

> optimized：一维展平 32 位下标 `float4` 四路预取 + 全架构 `st.global.cs.v4.f32` 流式宽存储

在官方性能评测规模 `N = 4,096` 下，单张矩阵包含 `16,777,216` 个浮点数（`64.00 MiB`，约 `67.11 MB`），两读一写共产生 `192.00 MiB`（约 `201.33 MB`）全局显存流量。由于两个输入方阵与输出方阵在显存中均为无行距空洞的行主序连续排布，二维坐标除法与取模只会徒增整数算术指令，而逐元素 4 字节标量读写也因指令密度偏高难以触及显存带宽上限。

优化版在一维展平空间上打通零冗余的 128 位全宽向量化通道：
- **32 位精简下标快路径与 `size_t` 奇阶无损兼容**：主机端先以 64 位无符号整数算出 `total = static_cast<size_t>(N) * N` 与 `n4 = total >> 2`；当矩阵元素总数模 4 为 0 且 `n4 <= INT_MAX`（覆盖 `4096 × 4096` 官方规模）时，直接调度 32 位 `int` 下标的 4 参数精简核函数，省去 64 位地址乘法寄存器对与块内余数分支；遇到 `N = 3`、`N = 7` 等奇数阶方阵或超大规模输入时，则平滑落入 `size_t` 带尾元素收口核函数。
- **四路只读宽加载预取与全架构流式写出**：每个 `256` 线程块直接负责 `1,024` 个 `float4`（`4,096` 个浮点数），线程束沿连续地址先把 8 条 `__ldg`（`float4`）宽读取指令全部推入在途访存队列以隐藏显存往返延迟，随后执行寄存器加法并在 `#ifdef __CUDA_ARCH__` 下统一通过 `st.global.cs.v4.f32` 写回 `C`，确保默认 `compute_52` PTX 与 `sm_75` 同步启用流式缓存提示：

```cuda
// 32 位精简下标快路径连发 8 条 __ldg 宽加载，并在全架构下经 st.global.cs.v4.f32 流式写回
#pragma unroll
for (int u = 0; u < 4; ++u) {
    const int idx = base + u * 256;
    a[u] = __ldg(A4 + idx);
    b[u] = __ldg(B4 + idx);
}
#pragma unroll
for (int u = 0; u < 4; ++u) {
    const int idx = base + u * 256;
    store_cs_v4(C4 + idx, make_float4(a[u].x + b[u].x, a[u].y + b[u].y,
                                      a[u].z + b[u].z, a[u].w + b[u].w));
}
```

- **共对齐头部剥离与任意偏移兜底**：针对带有相同 4/8/12 字节偏移的指针提供单核头部剥离向量化路径，针对互异偏移指针提供四路展开流式标量兜底，确保所有边界尺寸与对齐情形均单次核函数完成。

在官方性能评测规模 `N = 4,096`（`201.33 MB` 总显存流量）下（每次计时前刷空 `16 MiB` L2 缓存，取 30 轮正反交替配对中位数）：标量基线耗时 `0.6900 ms`，展平 `float4` 流式向量化优化版降至 **`0.6864 ms`**（默认 `compute_52` PTX 下 `0.6918 ms`，等效读写带宽达 **`293.32 GB/s`**）。

完整代码：[展平标量基线](../../solutions/elementwise/matrix-addition-baseline.cu) · [展平 `float4` 流式向量化优化](../../solutions/elementwise/matrix-addition-opt.cu)
