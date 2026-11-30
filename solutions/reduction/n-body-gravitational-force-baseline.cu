#include <cuda_runtime.h>
#include <cmath>

namespace {

constexpr int kThreads = 256;
constexpr float kEpsSq = 1.0e-6f;  // _EPS = 1e-3

__global__ void nbody_baseline_kernel(const float* __restrict__ positions,
                                      const float* __restrict__ masses,
                                      float* __restrict__ forces,
                                      int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) {
        return;
    }

    const float xi = positions[3 * i + 0];
    const float yi = positions[3 * i + 1];
    const float zi = positions[3 * i + 2];

    float fx = 0.0f;
    float fy = 0.0f;
    float fz = 0.0f;

    for (int j = 0; j < N; ++j) {
        const float rx = positions[3 * j + 0] - xi;
        const float ry = positions[3 * j + 1] - yi;
        const float rz = positions[3 * j + 2] - zi;
        const float dist_sq = rx * rx + ry * ry + rz * rz + kEpsSq;
        const float denom = sqrtf(dist_sq) * dist_sq;
        const float scale = masses[j] / denom;
        fx += scale * rx;
        fy += scale * ry;
        fz += scale * rz;
    }

    forces[3 * i + 0] = fx;
    forces[3 * i + 1] = fy;
    forces[3 * i + 2] = fz;
}

}  // namespace

// positions, masses, forces are device pointers
extern "C" void solve(const float* positions, const float* masses, float* forces, int N) {
    if (N <= 0) {
        return;
    }
    const int blocks = (N + kThreads - 1) / kThreads;
    nbody_baseline_kernel<<<blocks, kThreads>>>(positions, masses, forces, N);
}
