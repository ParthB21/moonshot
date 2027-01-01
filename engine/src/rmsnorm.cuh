// rmsnorm on the gpu, for one token
// run it with 1 block of 256 threads

#pragma once

#include <cuda_bf16.h>


__global__ void rmsnorm(
    const float* x,
    const __nv_bfloat16* weight,
    float* out,
    int n,
    float eps
) {
    // everyone in the block can see this list
    __shared__ float sums[256];

    int t = threadIdx.x;         // which thread am i
    int threads = blockDim.x;    // how many of us are there


    // deal out the numbers like cards, and square and add up your own
    float sum = 0;

    for (int i = t; i < n; i += threads) {
        sum += x[i] * x[i];
    }

    sums[t] = sum;

    // wait for everyone, or the total comes out too small
    __syncthreads();


    // now add up everyone's sums, two at a time, until there's only one left
    for (int half = threads / 2; half > 0; half /= 2) {

        if (t < half) {
            sums[t] += sums[t + half];
        }

        __syncthreads();
    }


    // sums[0] is the full total now, so everyone uses it to resize their own numbers
    float scale = 1.0f / sqrtf(sums[0] / n + eps);

    for (int i = t; i < n; i += threads) {
        out[i] = x[i] * scale * __bfloat162float(weight[i]);
    }
}
