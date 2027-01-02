// runs relu2, attention and the output head on the gpu and checks them against the numpy answers
// run engine/make_day2_tests.py first, then: test_day2 <model.safetensors> engine/build/day2_tests.bin

#include <cmath>

#include "gpu_weights.cuh"
#include "relu2.cuh"
#include "attention.cuh"
#include "output_head.cuh"


enum { RELU2 = 0, ATTENTION = 1, HEAD = 2, PICK = 3 };


// read the next n numbers from the test file
template <typename T>
std::vector<T> read_list(FILE* f, int n) {
    std::vector<T> v(n);

    if (fread(v.data(), sizeof(T), n, f) != (size_t)n) {
        printf("test file cut off\n");
        exit(1);
    }

    return v;
}


// copy a list over to the gpu
float* to_gpu(const std::vector<float>& v) {
    float* p;

    CUDA_CHECK(cudaMalloc(&p, v.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice));

    return p;
}


// start the output as nan, so if a kernel skips a spot we'll notice
float* empty_output(int n) {
    return to_gpu(std::vector<float>(n, NAN));
}


// bring the gpu's answer back and see how far off it is from numpy
double compare(const float* d_out, const std::vector<float>& answer) {
    std::vector<float> out(answer.size());

    CUDA_CHECK(cudaMemcpy(out.data(), d_out, out.size() * sizeof(float), cudaMemcpyDeviceToHost));

    double diff = 0;
    double size = 0;

    for (size_t i = 0; i < out.size(); i++) {
        diff += pow((double)out[i] - answer[i], 2);
        size += pow((double)answer[i], 2);
    }

    return size > 0 ? sqrt(diff / size) : sqrt(diff);
}


double test_relu2(FILE* f, int n) {
    float* gate = to_gpu(read_list<float>(f, n));
    float* up = to_gpu(read_list<float>(f, n));
    float* out = empty_output(n);

    relu2_gate<<<(n + 255) / 256, 256>>>(gate, up, out, n);
    CUDA_CHECK(cudaGetLastError());

    double err = compare(out, read_list<float>(f, n));

    for (float* p : {gate, up, out}) {
        CUDA_CHECK(cudaFree(p));
    }

    return err;
}


double test_attention(FILE* f, int tokens, const float* freqs) {
    int pos = tokens - 1;
    int kv_size = KV_HEADS * HEAD_DIM;

    std::vector<float> h_q = read_list<float>(f, HEADS * HEAD_DIM);
    std::vector<float> h_K = read_list<float>(f, tokens * kv_size);
    std::vector<float> h_V = read_list<float>(f, tokens * kv_size);

    // the last token is the new one, so its k goes in on its own, and its spot starts as nan
    std::vector<float> h_k(h_K.end() - kv_size, h_K.end());
    std::fill(h_K.end() - kv_size, h_K.end(), NAN);

    float* q = to_gpu(h_q);
    float* k = to_gpu(h_k);
    float* K = to_gpu(h_K);
    float* V = to_gpu(h_V);
    float* turned_q = empty_output(HEADS * HEAD_DIM);
    float* out = empty_output(HEADS * HEAD_DIM);


    // turn q and k. k lands straight in the cache, so there's nothing extra to copy
    rope<<<HEADS * PAIRS / 256, 256>>>(q, turned_q, freqs, HEADS, pos);
    CUDA_CHECK(cudaGetLastError());

    rope<<<(KV_HEADS * PAIRS + 255) / 256, 256>>>(k, K + cache_spot(pos), freqs, KV_HEADS, pos);
    CUDA_CHECK(cudaGetLastError());

    attention<<<HEADS, 256>>>(turned_q, K, V, out, tokens);
    CUDA_CHECK(cudaGetLastError());


    double err = compare(out, read_list<float>(f, HEADS * HEAD_DIM));

    for (float* p : {q, k, K, V, turned_q, out}) {
        CUDA_CHECK(cudaFree(p));
    }

    return err;
}


// run the picker and bring back the word it chose
int pick(const float* scores, int words) {
    int* d_word;
    int word = -1;

    CUDA_CHECK(cudaMalloc(&d_word, sizeof(int)));

    pick_next_word<<<1, 256>>>(scores, d_word, words);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(&word, d_word, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_word));

    return word;
}


double test_head(FILE* f, int right_word, const GpuTensor& table) {
    int words = (int)table.shape[0];
    int n = (int)table.shape[1];

    float* x = to_gpu(read_list<float>(f, n));
    float* scores = empty_output(words);

    // 256 threads is 8 teams of 32, so 8 words per block
    output_head<<<(words + 7) / 8, 256>>>(x, (const __nv_bfloat16*)table.ptr, scores, words, n);
    CUDA_CHECK(cudaGetLastError());


    int word = pick(scores, words);
    double err = compare(scores, read_list<float>(f, words));

    CUDA_CHECK(cudaFree(x));
    CUDA_CHECK(cudaFree(scores));

    // picking the wrong word is a fail, no matter how close the scores are
    if (word != right_word) {
        printf("picked word %d, numpy picked %d\n", word, right_word);
        return NAN;
    }

    return err;
}


// 0 if it picked the right word, nan if it didn't
double test_pick(FILE* f, int words) {
    float* scores = to_gpu(read_list<float>(f, words));
    int right_word = (int)read_list<float>(f, 1)[0];

    int word = pick(scores, words);
    CUDA_CHECK(cudaFree(scores));

    if (word != right_word) {
        printf("picked word %d, numpy picked %d\n", word, right_word);
        return NAN;
    }

    return 0;
}


int main(int argc, char** argv) {

    if (argc < 3) {
        printf("usage: test_day2 <model.safetensors> <day2_tests.bin>\n");
        return 1;
    }


    // the output head needs the real embedding table
    SafetensorsFile file;
    std::string problem = load_safetensors(argv[1], file);

    if (!problem.empty()) {
        printf("error: %s\n", problem.c_str());
        return 1;
    }

    std::vector<uint8_t> staging;
    GpuWeights w = upload_weights(file, staging);


    // open the test file
    FILE* f = fopen(argv[2], "rb");

    if (!f) {
        printf("could not open %s (run engine/make_day2_tests.py first)\n", argv[2]);
        return 1;
    }

    std::vector<float> freqs(PAIRS);
    rope_freqs(freqs.data());
    float* d_freqs = to_gpu(freqs);

    const char* names[] = {"relu2", "attention", "output head", "pick word"};
    const char* labels[] = {"n", "tokens", "word", "words"};
    const double limits[] = {1e-6, 1e-3, 1e-5, 1e-6};

    int cases = read_list<int>(f, 1)[0];
    int passed = 0;


    for (int c = 0; c < cases; c++) {
        int kind = read_list<int>(f, 1)[0];
        int n = read_list<int>(f, 1)[0];
        double err;

        if (kind == RELU2) {
            err = test_relu2(f, n);
        } else if (kind == ATTENTION) {
            err = test_attention(f, n, d_freqs);
        } else if (kind == HEAD) {
            err = test_head(f, n, w.get("model.embed_tokens.weight"));
        } else {
            err = test_pick(f, n);
        }

        // nan is never smaller than the limit, so it fails here too
        bool ok = err < limits[kind];
        passed += ok;

        printf(
            "%s %-11s %6s=%-6d relative error %.1e (limit %.0e)\n",
            ok ? "PASS" : "FAIL",
            names[kind],
            labels[kind],
            n,
            err,
            limits[kind]
        );
    }


    CUDA_CHECK(cudaFree(d_freqs));
    w.free_all();
    fclose(f);

    printf("\n%d of %d passed\n", passed, cases);

    return cases > 0 && passed == cases ? 0 : 1;
}
