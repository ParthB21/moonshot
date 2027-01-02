// attention on the gpu, for one new token looking back at every token so far
// run it with 20 blocks of 256 threads, so each head gets its own block
//
// K and V are the kv cache, laid out as (token, 5 heads, 128), same as the numpy one
// before running this, save the new token's k (already turned by rope) and v in its spot:
//     K + cache_spot(pos)   and   V + cache_spot(pos)

#pragma once

#include "rope.cuh"


const int HEADS = 20;
const int KV_HEADS = 5;
const int MAX_TOKENS = 4096;


// where a token's numbers start in the cache
__host__ __device__ inline int cache_spot(int token) {
    return token * KV_HEADS * HEAD_DIM;
}


__global__ void attention(
    const float* q,
    const float* K,
    const float* V,
    float* out,
    int tokens         // how many tokens are in the cache, counting the new one
) {
    // everyone in the block can see these
    __shared__ float scores[MAX_TOKENS];
    __shared__ float list[256];

    int t = threadIdx.x;
    int threads = blockDim.x;

    int head = blockIdx.x;
    int kv = head / (HEADS / KV_HEADS);     // 4 heads share one k and v


    // step 1: score every token. how well does its k match our q?
    // 32 threads (one warp) team up on each token, and every thread does 4 of the 128 numbers
    int warp = t / 32;
    int lane = t % 32;

    for (int token = warp; token < tokens; token += threads / 32) {

        const float* k = K + cache_spot(token) + kv * HEAD_DIM;
        float sum = 0;

        for (int i = lane; i < HEAD_DIM; i += 32) {
            sum += q[head * HEAD_DIM + i] * k[i];
        }

        // add up the 32 threads' sums
        for (int offset = 16; offset > 0; offset /= 2) {
            sum += __shfl_down_sync(0xffffffff, sum, offset);
        }

        if (lane == 0) {
            scores[token] = sum / sqrtf(HEAD_DIM);
        }
    }

    __syncthreads();


    // step 2: softmax, which turns the scores into shares that add up to 1
    // first find the biggest score. taking it away keeps exp from blowing up
    float biggest = -INFINITY;

    for (int token = t; token < tokens; token += threads) {
        biggest = fmaxf(biggest, scores[token]);
    }

    list[t] = biggest;
    __syncthreads();

    for (int half = threads / 2; half > 0; half /= 2) {

        if (t < half) {
            list[t] = fmaxf(list[t], list[t + half]);
        }

        __syncthreads();
    }

    biggest = list[0];

    // everyone has to read the biggest before we reuse the list
    __syncthreads();


    // now do the exp, and add them all up
    float sum = 0;

    for (int token = t; token < tokens; token += threads) {
        scores[token] = expf(scores[token] - biggest);
        sum += scores[token];
    }

    list[t] = sum;
    __syncthreads();

    for (int half = threads / 2; half > 0; half /= 2) {

        if (t < half) {
            list[t] += list[t + half];
        }

        __syncthreads();
    }

    float total = list[0];
    __syncthreads();


    // step 3: mix everyone's v together. a bigger share means it counts more
    // two threads work on each of the 128 numbers: one takes the even tokens, one takes the odd
    int i = t % HEAD_DIM;
    float mix = 0;

    for (int token = t / HEAD_DIM; token < tokens; token += threads / HEAD_DIM) {
        mix += scores[token] * V[cache_spot(token) + kv * HEAD_DIM + i];
    }

    list[t] = mix;
    __syncthreads();

    if (t < HEAD_DIM) {
        out[head * HEAD_DIM + i] = (list[t] + list[t + HEAD_DIM]) / total;
    }
}
