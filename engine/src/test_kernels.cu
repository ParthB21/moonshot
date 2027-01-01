// runs our kernels on the gpu and checks them against the numpy answers
// run engine/make_kernel_tests.py first, then: test_kernels engine/build/kernel_tests.bin

#include <cmath>

#include "gpu_weights.cuh"
#include "rmsnorm.cuh"
#include "rope.cuh"


enum { RMSNORM = 0, ROPE = 1 };


// read the next n numbers from the test file
std::vector<float> read_floats(FILE* f, int n) {
    std::vector<float> v(n);

    if (fread(v.data(), 4, n, f) != (size_t)n) {
        printf("test file cut off\n");
        exit(1);
    }

    return v;
}


// copy a list over to the gpu
template <typename T>
T* to_gpu(const std::vector<T>& v) {
    T* p;

    CUDA_CHECK(cudaMalloc(&p, v.size() * sizeof(T)));
    CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));

    return p;
}


int main(int argc, char** argv) {

    if (argc < 2) {
        printf("usage: test_kernels <path to kernel_tests.bin>\n");
        return 1;
    }


    // open the test file
    FILE* f = fopen(argv[1], "rb");

    if (!f) {
        printf("could not open %s (run engine/make_kernel_tests.py first)\n", argv[1]);
        return 1;
    }

    int cases = 0;
    int passed = 0;

    if (fread(&cases, 4, 1, f) != 1 || cases < 1) {
        printf("bad test file\n");
        return 1;
    }


    // the rope speeds never change, so we only send them once
    std::vector<float> freqs(PAIRS);
    rope_freqs(freqs.data());
    float* d_freqs = to_gpu(freqs);


    for (int c = 0; c < cases; c++) {

        // read one question and its answer
        int head[3];

        if (fread(head, 4, 3, f) != 3) {
            printf("test file cut off\n");
            return 1;
        }

        int kind = head[0];
        int n = head[1];
        int pos = head[2];

        std::vector<float> x = read_floats(f, n);
        std::vector<float> w = read_floats(f, kind == RMSNORM ? n : 0);
        std::vector<float> answer = read_floats(f, n);


        // start the output as nan, so if a kernel skips a spot we'll notice
        float* d_x = to_gpu(x);
        float* d_out = to_gpu(std::vector<float>(n, NAN));
        float limit;


        if (kind == RMSNORM) {

            // the real weights are 16 bit, so the test ones should be too
            std::vector<__nv_bfloat16> bw(n);

            for (int i = 0; i < n; i++) {
                bw[i] = __float2bfloat16(w[i]);
            }

            __nv_bfloat16* d_w = to_gpu(bw);

            rmsnorm<<<1, 256>>>(d_x, d_w, d_out, n, 1e-5f);

            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaFree(d_w));

            limit = 1e-5f;

        } else {

            int heads = n / HEAD_DIM;

            rope<<<(heads * PAIRS + 255) / 256, 256>>>(d_x, d_out, d_freqs, heads, pos);

            CUDA_CHECK(cudaGetLastError());

            limit = 1e-3f;
        }


        // bring the gpu's answer back
        std::vector<float> out(n);

        CUDA_CHECK(cudaMemcpy(out.data(), d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_out));


        // how far off is it from numpy?
        double diff = 0;
        double size = 0;

        for (int i = 0; i < n; i++) {
            diff += pow((double)out[i] - answer[i], 2);
            size += pow((double)answer[i], 2);
        }

        double err = size > 0 ? sqrt(diff / size) : sqrt(diff);

        // nan is never smaller than the limit, so it fails here too
        bool ok = err < limit;
        passed += ok;

        printf(
            "%s %-7s n=%-5d pos=%-5d relative error %.1e (limit %.0e)\n",
            ok ? "PASS" : "FAIL",
            kind == RMSNORM ? "rmsnorm" : "rope",
            n,
            pos,
            err,
            limit
        );
    }


    CUDA_CHECK(cudaFree(d_freqs));
    fclose(f);

    printf("\n%d of %d passed\n", passed, cases);

    return passed == cases ? 0 : 1;
}
