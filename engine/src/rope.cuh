// RoPE for one token's q (20 heads) or k (5 heads). Same math as components/rope.py.
#pragma once

#include <cmath>

const int HEAD_DIM = 128;
const int PAIRS = HEAD_DIM / 2;

// Turning speed of each pair, in radians per position. Worked out once on the CPU, then copied to the GPU.
inline void rope_freqs(float* freqs, double theta = 500000.0) {
    for (int i = 0; i < PAIRS; i++) freqs[i] = (float)pow(theta, -2.0 * i / HEAD_DIM);
}

// One thread turns one pair, so launch at least heads * PAIRS threads in total. x and out may be the same array.
__global__ void rope(const float* x, float* out, const float* freqs, int heads, int pos) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= heads * PAIRS) return;

    int pair = id % PAIRS;
    int a = (id / PAIRS) * HEAD_DIM + pair;   // the pair is (a, a + 64), not neighbours
    int b = a + PAIRS;

    float s, c;
    sincosf(pos * freqs[pair], &s, &c);

    float xa = x[a], xb = x[b];
    out[a] = xa * c - xb * s;
    out[b] = xb * c + xa * s;
}
