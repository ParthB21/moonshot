// ternary matvec on the gpu, straight from the 2-bit packed weights
//
// packed is (out/4, in). byte [r, c] holds 4 weights from the same column c, for rows
// r, r + P, r + 2P and r + 3P (P = out/4), 2 bits each, stored as weight + 1.
// so one warp takes one packed row and works out 4 outputs at once: every byte it reads is used 4 times

#pragma once

#include <cstdint>
#include <cuda_bf16.h>
#include "gpu_weights.cuh"
#include "quantize.cuh"


// 32 threads (one warp) per packed row. `in` must be a multiple of 4
__global__ void ternary_matvec(
    const uint8_t* packed,
    const int8_t* x_q,
    const float* x_scale,
    const __nv_bfloat16* weight_scale,
    float* y,
    int in,
    int P
) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;   // which packed row is mine
    int lane = threadIdx.x % 32;                               // which thread in the warp am i

    if (row >= P) {
        return;
    }

    // read 4 bytes at a time: 4 columns of weights, and the 4 matching x_q values
    const uint32_t* w = (const uint32_t*)(packed + (size_t)row * in);
    const uint32_t* x = (const uint32_t*)x_q;

    int acc[4] = {0, 0, 0, 0};

    for (int c = lane; c < in / 4; c += 32) {
        uint32_t w4 = w[c];
        uint32_t x4 = x[c];

        for (int j = 0; j < 4; j++) {
            int xj = (int8_t)(x4 >> (8 * j));     // the cast keeps the sign
            uint32_t byte = (w4 >> (8 * j)) & 0xFF;

            for (int i = 0; i < 4; i++) {
                int wi = (int)((byte >> (2 * i)) & 3) - 1;   // -1, 0 or 1
                acc[i] += wi * xj;
            }
        }
    }


    // add up the 32 threads' totals: each step halves how many are left
    for (int i = 0; i < 4; i++) {
        for (int offset = 16; offset > 0; offset /= 2) {
            acc[i] += __shfl_down_sync(0xffffffff, acc[i], offset);
        }
    }


    // same order and precision as numpy: y * weight_scale / x_scale, in doubles (only 4 per warp)
    if (lane == 0) {
        double ws = __bfloat162float(*weight_scale);
        double xs = *x_scale;

        for (int i = 0; i < 4; i++) {
            y[i * P + row] = (float)(acc[i] * ws / xs);
        }
    }
}


// quantize x, then multiply by the weights named `name` (e.g. "model.layers.0.self_attn.q_proj")
// x_q and x_scale are scratch space on the gpu
inline void bitlinear(
    const GpuWeights& w,
    const std::string& name,
    const float* x,
    int8_t* x_q,
    float* x_scale,
    float* y
) {
    const GpuTensor& packed = w.get(name + ".weight");
    const GpuTensor& scale = w.get(name + ".weight_scale");

    int P = (int)packed.shape[0];
    int in = (int)packed.shape[1];

    quantize<<<1, 256>>>(x, x_q, x_scale, in);

    int threads = 256;                            // 8 warps, so 8 packed rows per block
    int blocks = (P * 32 + threads - 1) / threads;

    ternary_matvec<<<blocks, threads>>>(
        (const uint8_t*)packed.ptr, x_q, x_scale,
        (const __nv_bfloat16*)scale.ptr, y, in, P
    );
}
