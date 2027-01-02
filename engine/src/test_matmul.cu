// checks the quantizer and ternary matmul kernels against numpy on the real weights, then times the matmul
// run engine/make_matmul_tests.py first, then: test_matmul <model.safetensors> engine/build/matmul_tests.bin

#include <cmath>
#include "ternary_matvec.cuh"


template <typename T>
std::vector<T> read_list(FILE* f, int n) {
    std::vector<T> v(n);

    if (fread(v.data(), sizeof(T), n, f) != (size_t)n) {
        printf("test file cut off\n");
        exit(1);
    }

    return v;
}


int main(int argc, char** argv) {

    if (argc < 3) {
        printf("usage: test_matmul <model.safetensors> <matmul_tests.bin>\n");
        return 1;
    }

    SafetensorsFile file;
    std::string err = load_safetensors(argv[1], file);

    if (!err.empty()) {
        printf("error: %s\n", err.c_str());
        return 1;
    }

    std::vector<uint8_t> staging;
    GpuWeights w = upload_weights(file, staging);

    FILE* f = fopen(argv[2], "rb");

    if (!f) {
        printf("could not open %s (run engine/make_matmul_tests.py first)\n", argv[2]);
        return 1;
    }

    int cases = read_list<int>(f, 1)[0];
    int passed = 0;

    // scratch space, big enough for the largest layer (6912)
    float *d_x, *d_y, *d_scale;
    int8_t* d_xq;
    CUDA_CHECK(cudaMalloc(&d_x, 6912 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, 6912 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_xq, 6912));
    CUDA_CHECK(cudaMalloc(&d_scale, sizeof(float)));


    for (int c = 0; c < cases; c++) {
        int len = read_list<int>(f, 1)[0];
        std::vector<char> chars = read_list<char>(f, len);
        std::string name(chars.begin(), chars.end());

        std::vector<int> sizes = read_list<int>(f, 2);
        int in = sizes[0];
        int out = sizes[1];

        std::vector<float> x = read_list<float>(f, in);
        std::vector<int8_t> xq_answer = read_list<int8_t>(f, in);
        float scale_answer = read_list<float>(f, 1)[0];
        std::vector<float> y_answer = read_list<float>(f, out);


        CUDA_CHECK(cudaMemcpy(d_x, x.data(), in * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_y, 0xFF, out * sizeof(float)));   // nan, so skipped outputs fail

        bitlinear(w, name, d_x, d_xq, d_scale, d_y);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<int8_t> xq(in);
        std::vector<float> y(out);
        float scale;
        CUDA_CHECK(cudaMemcpy(xq.data(), d_xq, in, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(y.data(), d_y, out * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&scale, d_scale, sizeof(float), cudaMemcpyDeviceToHost));


        // quantizer: every int8 should match exactly
        int wrong = 0;
        for (int i = 0; i < in; i++) wrong += xq[i] != xq_answer[i];

        // matmul: relative error, like test_kernels
        double diff = 0, size = 0;
        for (int i = 0; i < out; i++) {
            diff += pow((double)y[i] - y_answer[i], 2);
            size += pow((double)y_answer[i], 2);
        }
        double rel = size > 0 ? sqrt(diff / size) : sqrt(diff);

        bool ok = wrong == 0 && scale == scale_answer && rel < 1e-6;
        passed += ok;

        printf("%s %-34s %4d -> %-4d  x_q wrong: %d  scale %s  relative error %.1e\n",
               ok ? "PASS" : "FAIL", name.c_str(), in, out, wrong,
               scale == scale_answer ? "same" : "DIFFERENT", rel);
    }

    fclose(f);
    printf("\n%d of %d passed\n", passed, cases);


    // a first speed check: gate_proj (6912 x 2560), cycling through all 30 layers so the
    // weights come from memory each time. one layer alone (4.4 MB) would sit in the 32 MB L2 cache
    std::vector<const uint8_t*> packs;
    std::vector<const __nv_bfloat16*> scales;
    for (int L = 0; L < 30; L++) {
        std::string name = "model.layers." + std::to_string(L) + ".mlp.gate_proj";
        packs.push_back((const uint8_t*)w.get(name + ".weight").ptr);
        scales.push_back((const __nv_bfloat16*)w.get(name + ".weight_scale").ptr);
    }
    const GpuTensor& packed = w.get("model.layers.0.mlp.gate_proj.weight");
    int P = (int)packed.shape[0], in = (int)packed.shape[1];
    int blocks = (P * 32 + 255) / 256;
    const int reps = 900;

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    for (int r = 0; r < 30; r++)   // warm up
        ternary_matvec<<<blocks, 256>>>(packs[r], d_xq, d_scale, scales[r], d_y, in, P);

    CUDA_CHECK(cudaEventRecord(start));
    for (int r = 0; r < reps; r++)
        ternary_matvec<<<blocks, 256>>>(packs[r % 30], d_xq, d_scale, scales[r % 30], d_y, in, P);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    double us = ms * 1000 / reps;
    double gbs = packed.bytes / (us * 1e-6) / 1e9;
    printf("\ngate_proj: %.1f us per call, %.1f GB/s (%.0f%% of the measured 249.5)\n",
           us, gbs, 100 * gbs / 249.5);

    w.free_all();
    return passed == cases ? 0 : 1;
}
