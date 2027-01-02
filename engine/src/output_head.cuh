// the output head on the gpu: give every word in the vocab a score, then pick the best one

#pragma once

#include <cuda_bf16.h>


// a word's score is its row of the embedding table times x, all added up
// 32 threads (one warp) per word, so you need at least words * 32 threads in total
__global__ void output_head(
    const float* x,
    const __nv_bfloat16* table,
    float* scores,
    int words,
    int n
) {
    int word = (blockIdx.x * blockDim.x + threadIdx.x) / 32;   // which word is my team on
    int lane = threadIdx.x % 32;                               // which thread in the team am i

    if (word >= words) {
        return;
    }


    // size_t because the table has 328 million numbers in it
    const __nv_bfloat16* row = table + (size_t)word * n;
    float sum = 0;

    for (int i = lane; i < n; i += 32) {
        sum += x[i] * __bfloat162float(row[i]);
    }


    // add up the 32 threads' sums
    for (int offset = 16; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }

    if (lane == 0) {
        scores[word] = sum;
    }
}


// find the word with the biggest score. run it with 1 block of 256 threads
__global__ void pick_next_word(
    const float* scores,
    int* next_word,
    int words
) {
    // everyone in the block can see this list
    __shared__ int best[256];

    int t = threadIdx.x;
    int threads = blockDim.x;


    // find the best one in my share
    int mine = t;

    for (int word = t; word < words; word += threads) {
        if (scores[word] > scores[mine]) {
            mine = word;
        }
    }

    best[t] = mine;
    __syncthreads();


    // then compare two at a time, until there's only one left
    for (int half = threads / 2; half > 0; half /= 2) {

        if (t < half) {
            int a = best[t];
            int b = best[t + half];

            // on a tie the earlier word wins, same as numpy
            if (scores[b] > scores[a] || (scores[b] == scores[a] && b < a)) {
                best[t] = b;
            }
        }

        __syncthreads();
    }


    if (t == 0) {
        *next_word = best[0];
    }
}
