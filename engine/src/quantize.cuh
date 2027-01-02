// activation quantizer on the gpu, for one token: x (floats) -> x_q (int8) and x_scale
// run it with 1 block of 256 threads

#pragma once

#include <cstdint>


__global__ void quantize(
    const float* x,
    int8_t* x_q,
    float* x_scale,
    int n
) {
    __shared__ float maxes[256];

    int t = threadIdx.x;
    int threads = blockDim.x;


    // each thread finds the biggest |x| in its share
    float m = 0;

    for (int i = t; i < n; i += threads) {
        m = fmaxf(m, fabsf(x[i]));
    }

    maxes[t] = m;
    __syncthreads();


    // then combine them two at a time, same as the sum in rmsnorm
    for (int half = threads / 2; half > 0; half /= 2) {

        if (t < half) {
            maxes[t] = fmaxf(maxes[t], maxes[t + half]);
        }

        __syncthreads();
    }


    // the biggest number becomes 127
    float scale = 127.0f / fmaxf(maxes[0], 1e-5f);

    for (int i = t; i < n; i += threads) {
        // rintf rounds halves to even, like np.round. plain roundf would round 2.5 to 3, not 2
        float v = rintf(x[i] * scale);
        x_q[i] = (int8_t)fminf(fmaxf(v, -128.0f), 127.0f);
    }

    if (t == 0) {
        *x_scale = scale;
    }
}
