#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace {

__host__ __device__ __forceinline__ bool is_aligned_16b(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

__device__ __forceinline__ float4 load_cs_v4(const float* ptr) {
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ void store_cs_v4(float* ptr, const float4& v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};\n"
                 :
                 : "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
}

// Tile-aligned 2D float4 streaming kernel for TILE_SIZE in {16, 32, 64, 128} and N % 4 == 0:
// - 8 rows x (TILE_SIZE / 4) vec4 cols per block (up to 32 x 8 = 256 threads for TILE_SIZE = 128).
// - Zero integer division/modulo in the inner path, 100% coalesced 128B global float4 loads,
//   128B streaming (`st.global.cs.v4.f32`) writes (eliminating write-allocate traffic),
//   and L1/constant-broadcast `__ldg` scale read!
template <int kTileShift, int kThreadsX>
__global__ __launch_bounds__(kThreadsX * 8) void weight_dequant_tile2d_vec4_kernel(
    const float* __restrict__ X,
    const float* __restrict__ S,
    float* __restrict__ Y,
    int M,
    int N,
    int scale_cols) {
    const int tile_col = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y) * 8 + static_cast<int>(threadIdx.y);
    const int col = (tile_col << kTileShift) + (static_cast<int>(threadIdx.x) << 2);
    if (row >= M || col >= N) {
        return;
    }

    const float scale = __ldg(&S[(row >> kTileShift) * scale_cols + tile_col]);
    const size_t base = static_cast<size_t>(row) * static_cast<size_t>(N) + static_cast<size_t>(col);
    const float4 xv = load_cs_v4(X + base);
    store_cs_v4(Y + base, make_float4(xv.x * scale, xv.y * scale, xv.z * scale, xv.w * scale));
}

// General float4 streaming kernel when N % 4 == 0, TILE_SIZE % 4 == 0, and X/Y are 16B-aligned.
__global__ __launch_bounds__(256) void weight_dequant_vec4_general_kernel(
    const float* __restrict__ X,
    const float* __restrict__ S,
    float* __restrict__ Y,
    int M,
    int vec_cols,
    int tile_size,
    int scale_cols) {
    const int vcol = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    if (row >= M || vcol >= vec_cols) {
        return;
    }

    const int col = vcol << 2;
    const float scale = __ldg(&S[(row / tile_size) * scale_cols + (col / tile_size)]);
    const size_t base =
        (static_cast<size_t>(row) * static_cast<size_t>(vec_cols) + static_cast<size_t>(vcol)) << 2;
    const float4 xv = load_cs_v4(X + base);
    store_cs_v4(Y + base, make_float4(xv.x * scale, xv.y * scale, xv.z * scale, xv.w * scale));
}

// Universal boundary-safe scalar fallback for arbitrary M, N, TILE_SIZE or unaligned pointers.
__global__ __launch_bounds__(256) void weight_dequant_scalar_kernel(
    const float* __restrict__ X,
    const float* __restrict__ S,
    float* __restrict__ Y,
    int M,
    int N,
    int tile_size,
    int scale_cols) {
    const int col = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    if (row >= M || col >= N) {
        return;
    }

    const size_t idx = static_cast<size_t>(row) * static_cast<size_t>(N) + static_cast<size_t>(col);
    const float scale = __ldg(&S[(row / tile_size) * scale_cols + (col / tile_size)]);
    Y[idx] = __ldg(&X[idx]) * scale;
}

}  // namespace

// X, S, Y are device pointers
extern "C" void solve(const float* X, const float* S, float* Y, int M, int N, int TILE_SIZE) {
    if (M <= 0 || N <= 0 || TILE_SIZE <= 0) {
        return;
    }

    const int scale_cols = (N + TILE_SIZE - 1) / TILE_SIZE;
    const bool aligned = is_aligned_16b(X) && is_aligned_16b(Y);

    if (aligned && (N & 3) == 0) {
        const unsigned int grid_y = static_cast<unsigned int>((M + 7) / 8);
        const unsigned int grid_x = static_cast<unsigned int>(scale_cols);
        if (TILE_SIZE == 128) {
            weight_dequant_tile2d_vec4_kernel<7, 32><<<dim3(grid_x, grid_y), dim3(32, 8)>>>(
                X, S, Y, M, N, scale_cols);
            return;
        }
        if (TILE_SIZE == 64) {
            weight_dequant_tile2d_vec4_kernel<6, 16><<<dim3(grid_x, grid_y), dim3(16, 8)>>>(
                X, S, Y, M, N, scale_cols);
            return;
        }
        if (TILE_SIZE == 32) {
            weight_dequant_tile2d_vec4_kernel<5, 8><<<dim3(grid_x, grid_y), dim3(8, 8)>>>(
                X, S, Y, M, N, scale_cols);
            return;
        }
        if (TILE_SIZE == 16) {
            weight_dequant_tile2d_vec4_kernel<4, 4><<<dim3(grid_x, grid_y), dim3(4, 8)>>>(
                X, S, Y, M, N, scale_cols);
            return;
        }
        if ((TILE_SIZE & 3) == 0) {
            const int vec_cols = N >> 2;
            const dim3 grid(static_cast<unsigned int>((vec_cols + 255) / 256),
                            static_cast<unsigned int>(M));
            weight_dequant_vec4_general_kernel<<<grid, 256>>>(
                X, S, Y, M, vec_cols, TILE_SIZE, scale_cols);
            return;
        }
    }

    const dim3 grid(static_cast<unsigned int>((N + 255) / 256), static_cast<unsigned int>(M));
    weight_dequant_scalar_kernel<<<grid, 256>>>(X, S, Y, M, N, TILE_SIZE, scale_cols);
}
