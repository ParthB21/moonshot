// RMSNorm for one token: out = x / sqrt(mean(x^2) + eps) * weight. Same math as components/rmsnorm.py.
// Launch with ONE block of up to 256 threads (a power of 2): rmsnorm<<<1, 256>>>(...)
#pragma once

#include <cuda_bf16.h>

__global__ void rmsnorm(const float* x, const __nv_bfloat16* weight, float* out, int n, float eps) {
    __shared__ float sums[256];
    int t = threadIdx.x;
    int threads = blockDim.x;

    // 1. each thread adds up the squares of its own share of x
    float sum = 0;
    for (int i = t; i < n; i += threads) sum += x[i] * x[i];
    sums[t] = sum;
    __syncthreads();

    // 2. combine in pairs (256 sums -> 128 -> 64 ... -> 1), waiting for everyone after each round
    for (int half = threads / 2; half > 0; half /= 2) {
        if (t < half) sums[t] += sums[t + half];
        __syncthreads();
    }

    // 3. every thread reads the total and rescales its own share
    float scale = 1.0f / sqrtf(sums[0] / n + eps);
    for (int i = t; i < n; i += threads) out[i] = x[i] * scale * __bfloat162float(weight[i]);
}
