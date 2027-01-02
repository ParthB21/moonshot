// the middle of the ffn, for one token: negative gates turn off, the rest get squared, then times up
// one thread per number, so you need at least n threads in total

#pragma once


__global__ void relu2_gate(
    const float* gate,
    const float* up,
    float* out,
    int n
) {
    // which thread am i, counting across all the blocks
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // more threads than numbers? the extra ones go home
    if (i >= n) {
        return;
    }


    // below zero means off
    float g = fmaxf(gate[i], 0.0f);

    out[i] = g * g * up[i];
}
