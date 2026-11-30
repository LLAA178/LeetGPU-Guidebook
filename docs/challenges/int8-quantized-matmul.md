# [INT8 Quantized Matmul](https://leetgpu.com/challenges/int8-quantized-matmul)

这题最顺的想法不是先看 `A / B`，而是先看输出 `C`。

先把 `C` 切成 `16 x 16` 的小块。一个 block 负责一个 `C tile`，一个线程负责一个输出 `C[row, col]`。这样再反推输入，就会发现这个 block 需要的只是：

- `A` 的一段 `16 x K`
- `B` 的一段 `K x 16`

从 `C` 往回看，访存图案就是一个十字架。这个视角定下来以后，分块、边界、量化收尾都会清楚很多。

真正的技术难点不在 GEMM 主体，而在这三个地方：

- `zero point` 什么时候减，放在内层还是外层
- 量化收尾的舍入方式，是否和判题一致
- 想加速时，怎样保留 `int32` 累加结果再统一量化

> 公共前置

先记住这两个式子，后面三版都围着它们转：

```cuda
int corrected = raw - zp_b * row_sum_a - zp_a * col_sum_b + K * zp_a * zp_b;
int q = nearbyintf(raw_or_corrected * scale_a * scale_b / scale_c) + zp_c;
```

第一版可以直接在内层减 `zero point`。后两版更适合先算 `raw int32 GEMM`，最后一次性修正并量化。

> scalar

`scalar` 的核心不是“朴素三重循环”，而是先把 `C` 定成线程映射。

- 一个 block 对应一个 `16 x 16` 输出块
- 一个线程只管一个输出元素
- 每个线程沿着 `K` 方向扫一遍
- 从 `C[row, col]` 反推，只需要读 `A[row, :]` 和 `B[:, col]`

```cuda
constexpr int kTile = 16;

__device__ __forceinline__ int8_t clamp_to_int8(int x) {
  return static_cast<int8_t>(max(-128, min(127, x)));
}

__global__ void scalar_kernel(const int8_t* A,
                              const int8_t* B,
                              int8_t* C,
                              int M,
                              int N,
                              int K,
                              float scale_A,
                              float scale_B,
                              float scale_C,
                              int zp_A,
                              int zp_B,
                              int zp_C) {
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= M || col >= N) return;

  int acc = 0;
  for (int k = 0; k < K; ++k) {
    int a = static_cast<int>(A[row * K + k]) - zp_A;
    int b = static_cast<int>(B[k * N + col]) - zp_B;
    acc += a * b;
  }

  float x = static_cast<float>(acc) * scale_A * scale_B / scale_C;
  C[row * N + col] = clamp_to_int8(static_cast<int>(nearbyintf(x)) + zp_C);
}

extern "C" void solve(...) {
  dim3 threads(kTile, kTile);
  dim3 blocks((N + kTile - 1) / kTile, (M + kTile - 1) / kTile);
  scalar_kernel<<<blocks, threads>>>(...);
}
```
49.04 ms 4.5th (A100)

这一版里，共享内存不是必须的。先把输出映射和量化细节做对，比先上 shared memory 更重要。

> tensor core

到 A100 就可以考虑 `wmma` 的 `int8` 路线了。

- 一个 warp 负责一个 `16 x 16` 输出块
- 沿 `K` 方向按 `16` 递进
- 先得到 `int32 accumulator`
- 再把块内结果量化写回

```cuda
#include <mma.h>
using namespace nvcuda;

__global__ void wmma_int8_kernel(const int8_t* A,
                                 const int8_t* B,
                                 int8_t* C,
                                 int M,
                                 int N,
                                 int K,
                                 float scale_A,
                                 float scale_B,
                                 float scale_C,
                                 int zp_C) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 720
  constexpr int WM = 16, WN = 16, WK = 16;
  int warp_id = threadIdx.x / 32;
  int row = blockIdx.y * 64 + (warp_id / 2) * WM;
  int col = blockIdx.x * 32 + (warp_id % 2) * WN;

  wmma::fragment<wmma::accumulator, WM, WN, WK, int> acc;
  wmma::fill_fragment(acc, 0);

  for (int kk = 0; kk < K; kk += WK) {
    wmma::fragment<wmma::matrix_a, WM, WN, WK, signed char, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, WM, WN, WK, signed char, wmma::row_major> b;
    wmma::load_matrix_sync(a, reinterpret_cast<const signed char*>(A + row * K + kk), K);
    wmma::load_matrix_sync(b, reinterpret_cast<const signed char*>(B + kk * N + col), N);
    wmma::mma_sync(acc, a, b, acc);
  }

  // store acc -> int32 tile, then quantize to int8
#endif
}
```
5.48 ms 95.5th (A100)

如果 `zero_point_A == 0 && zero_point_B == 0`，这条路径最直接。  
如果 `zero point` 非零，思路还是一样：

- 先用 tensor core 算 `raw_C`
- 再用公共公式做修正和量化

完整代码：[`solutions/quantization/int8-quantized-matmul.cu`](../../solutions/quantization/int8-quantized-matmul.cu)

## 优化版

*环境: CUDA*

给定有符号 8 位整数矩阵 `A`（形状 `[M, K]`）与 `B`（形状 `[K, N]`），结合输入缩放系数 `scale_A`、`scale_B`、输出缩放系数 `scale_C` 以及零点偏移 `zero_point_A`、`zero_point_B`、`zero_point_C`，先按 32 位有符号整数精确累加去零点内积 `sum_k (A[i, k] - zp_A) * (B[k, j] - zp_B)`，再按单精度缩放做四舍六入五成双（round-half-to-even）加 `zero_point_C` 并截断至 `[-128, 127]` 写入 `int8` 输出矩阵 `C`（形状 `[M, N]`）。

用官方样例走一遍：
1. **样例 1（零点全 `0`）**：`A = [[1, 2], [3, 4]]`，`B = [[5, 6], [7, 8]]`，整数内积为 `[[19, 22], [43, 50]]`；乘 `0.1 × 0.2 / 0.05 = 0.4` 得 `[[7.6, 8.8], [17.2, 20.0]]`，就近取整输出 `[[8, 9], [17, 20]]`。
2. **样例 2（非零零点）**：`A = [[1, 2]]`（`zp_A = 1`）、`B = [[3], [4]]`（`zp_B = 3`），去零点后 `(1 - 1)×(3 - 3) + (2 - 1)×(4 - 3) = 1`，乘尺度 `1.0` 加 `zp_C = 5` 输出 `[[6]]`。

> baseline

基础版按 `(N, M)` 启动 `16 × 16` 共享内存（shared memory，线程块内高速片上内存）分块核函数：加载阶段将 `int8` 元素升为 `int32` 并减去各自零点，分块累加完整条 `K` 维后按参考算式顺序做单精度乘除与 `__float2int_rn` 偶数舍入写回 `C`：

```cuda
// 加载阶段升为 int32 减去零点，累加完后按 IEEE 就近取偶重量化截断至 [-128, 127]
sA[ty][tx] = (row < M && ak < K) ? (int32_t(A[row * K + ak]) - zero_point_A) : 0;
sB[ty][tx] = (bk < K && col < N) ? (int32_t(B[bk * N + col]) - zero_point_B) : 0;
// ... 分块内积累加得到 acc ...
int q = __float2int_rn((float(acc) * scale_A * scale_B) / scale_C) + zero_point_C;
```

> optimized：零点代数拆解 + 束内 `4 × 4` 字节重排转置 + `mma.m8n8k16.s8` 张量核心

直接减去非零零点会把原本处于 `[-128, 127]` 的输入扩宽至 `[-255, 255]`，无法直接喂入硬件原生 `int8` 张量核心，而行主序的 `B[K, N]` 直接按列读取又会破坏全局合并访存与共享内存片段布局：
- **零点项代数拆解保住纯 `int8` 主矩阵乘**：将 `(A - zp_A)(B - zp_B)` 展开为 `A·B - zp_B·row_sum(A) - zp_A·col_sum(B) + K·zp_A·zp_B`。当 `zp_A`、`zp_B` 全为 `0`（如性能评测规模）时零额外开销；含非零零点时仅用轻量级一维规约预算出 `M` 个行和与 `N` 个列和，在写回尾声修正，使主循环始终直接运行原生 `int8` 乘累加。
- **束内蝴蝶洗牌 `4 × 4` 寄存器转置与双缓冲张量核心**：针对 `B[K, N]`，每个线程束合并读取 `4 × 128` 字节块后，利用两条 `__shfl_xor_sync` 配合 `__byte_perm` 直接在寄存器内完成 `4 × 4` 字节转置，写入 `32 KiB` 异或交错双缓冲共享内存 `sB[N][K]`；计算阶段由无银行冲突的 `ldmatrix.x4` 满速驱动 `mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32` 张量核心，尾声以精确 IEEE 舍入指令 `__fmul_rn` / `__fdiv_rn` / `__float2int_rn` 保证半整数边界与参考实现逐比特一致（未开启张量核心编译时自动切至零溢出的 `128 × 128 × 16` 双缓冲纯整数寄存器分块核函数）。

```cuda
// 束内两条蝴蝶洗牌配合 __byte_perm 原地完成 4x4 字节转置，使 ldmatrix.x4 无冲突喂入 INT8 Tensor Core
const uint32_t partner1 = __shfl_xor_sync(0xffffffffu, my_row, 8);
const uint32_t pair01 = (lane_kr & 1) ? __byte_perm(partner1, my_row, 0x7362u)
                                      : __byte_perm(my_row, partner1, 0x5140u);
const uint32_t partner2 = __shfl_xor_sync(0xffffffffu, pair01, 16);
const uint32_t col_k4 = (lane_kr & 2) ? __byte_perm(partner2, pair01, 0x7632u)
                                      : __byte_perm(pair01, partner2, 0x5410u);
```

在 Tesla T4 上每次计时前刷空 `16 MiB` 二级缓存，对官方性能规模 `M = 8,192, N = 4,096, K = 2,048`（共 `137.44 G` 次整数乘加）取 15 轮中位数：基础版耗时 `149.12 ms`（`0.92 TOPS`），双缓冲整数寄存器分块回退路径降至 `23.63 ms`（`5.82 TOPS`），原生 `sm_75` INT8 Tensor Core 优化版进一步降至 **`3.07 ms`**（最快单轮 **`2.94 ms`**，吞吐达 **`44.72 TOPS` / 最快 `46.71 TOPS`**，相比基础版提速 **`48.52x`**，全部评测用例含精确 `.5` 边界均实现零误差逐比特吻合）；提交 LeetGPU 官方 Tesla T4 实测耗时 **`5.78 ms`**，位列 **第 99.0 百分位**。

完整代码：[分块基线实现](../../solutions/quantization/int8-quantized-matmul-baseline.cu) · [零点拆解与束内转置 INT8 Tensor Core 优化实现](../../solutions/quantization/int8-quantized-matmul-opt.cu)
