// rope on the gpu, for one token
// works for q (20 heads) and k (5 heads)

#pragma once

#include <cmath>


const int HEAD_DIM = 128;
const int PAIRS = HEAD_DIM / 2;


// how fast each pair spins. the first pair is the fastest, the last one barely moves
inline void rope_freqs(float* freqs, double theta = 500000.0) {

    for (int i = 0; i < PAIRS; i++) {
        freqs[i] = (float)pow(theta, -2.0 * i / HEAD_DIM);
    }
}


// each thread turns one pair. nobody needs anyone else's pair, so nobody waits
// you need at least heads * PAIRS threads in total
__global__ void rope(
    const float* x,
    float* out,
    const float* freqs,
    int heads,
    int pos
) {
    // which thread am i, counting across all the blocks
    int id = blockIdx.x * blockDim.x + threadIdx.x;

    // more threads than pairs? the extra ones go home
    if (id >= heads * PAIRS) {
        return;
    }


    // find my pair. the two numbers are 64 apart, not next to each other
    int pair = id % PAIRS;
    int a = (id / PAIRS) * HEAD_DIM + pair;
    int b = a + PAIRS;


    // further along in the sentence means a bigger turn
    float s, c;
    sincosf(pos * freqs[pair], &s, &c);


    // turn the pair
    float xa = x[a];
    float xb = x[b];

    out[a] = xa * c - xb * s;
    out[b] = xb * c + xa * s;
}
