// Day 1 check: load the weights onto the GPU and prove they arrived intact.
// Usage: moonshot <path to model.safetensors>, then compare with engine/check_weights.py

#include <chrono>
#include <cmath>
#include <cuda_bf16.h>
#include "gpu_weights.cuh"

float to_float(const uint8_t* p, const std::string& dtype) {
    if (dtype == "F32") { float v; memcpy(&v, p, 4); return v; }
    if (dtype == "BF16") {   // bf16 = the top 16 bits of a float32
        uint32_t bits = (uint32_t)(p[0] | (p[1] << 8)) << 16;
        float v; memcpy(&v, &bits, 4); return v;
    }
    if (dtype == "U8") return (float)p[0];
    if (dtype == "I8") return (float)(int8_t)p[0];
    return NAN;
}

// Proves a kernel can find and read the weights in GPU memory.
__global__ void read_bf16(const __nv_bfloat16* src, float* dst, int n) {
    int i = threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

void print_tensor(const GpuWeights& w, const std::vector<uint8_t>& back, const std::string& name, int n) {
    const GpuTensor& t = w.get(name);
    int size = dtype_size(t.dtype);
    printf("%-46s %-4s [", name.c_str(), t.dtype.c_str());
    for (size_t i = 0; i < t.shape.size(); i++) printf("%s%lld", i ? ", " : "", (long long)t.shape[i]);
    printf("]  first values:");
    for (int i = 0; i < n && (uint64_t)(i * size) < t.bytes; i++)
        printf(" %.6g", to_float(back.data() + t.offset + i * size, t.dtype));
    printf("\n");
}

int main(int argc, char** argv) {
    if (argc < 2) {
        printf("usage: moonshot <path to model.safetensors>\n");
        return 1;
    }

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s, %d SMs, compute %d.%d\n\n", prop.name, prop.multiProcessorCount, prop.major, prop.minor);

    auto t0 = std::chrono::steady_clock::now();
    SafetensorsFile file;
    std::string err = load_safetensors(argv[1], file);
    if (!err.empty()) { printf("error: %s\n", err.c_str()); return 1; }
    auto t1 = std::chrono::steady_clock::now();
    printf("read %zu tensors, %.1f MB, in %.2f s\n", file.tensors.size(), file.data.size() / 1e6,
           std::chrono::duration<double>(t1 - t0).count());

    size_t free_before, total_mem;
    CUDA_CHECK(cudaMemGetInfo(&free_before, &total_mem));
    std::vector<uint8_t> staging;
    GpuWeights w = upload_weights(file, staging);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t2 = std::chrono::steady_clock::now();
    size_t free_after;
    CUDA_CHECK(cudaMemGetInfo(&free_after, &total_mem));
    printf("copied %.1f MB to the GPU in %.2f s (GPU memory used: %.1f MB of %.1f MB)\n",
           w.total_bytes / 1e6, std::chrono::duration<double>(t2 - t1).count(),
           (free_before - free_after) / 1e6, total_mem / 1e6);

    // check 1: copy everything back, every byte must match
    std::vector<uint8_t> back(w.total_bytes);
    CUDA_CHECK(cudaMemcpy(back.data(), w.base, w.total_bytes, cudaMemcpyDeviceToHost));
    bool same = memcmp(back.data(), staging.data(), w.total_bytes) == 0;
    printf("check 1, every byte came back the same: %s\n", same ? "PASS" : "FAIL");

    // check 2: a kernel reads the embedding table straight from GPU memory
    const GpuTensor& emb = w.get("model.embed_tokens.weight");
    bool kernel_ok = false;
    if (emb.dtype == "BF16") {
        float* d_out;
        float h_out[4];
        CUDA_CHECK(cudaMalloc(&d_out, 4 * sizeof(float)));
        read_bf16<<<1, 32>>>((const __nv_bfloat16*)emb.ptr, d_out, 4);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(d_out));
        kernel_ok = true;
        for (int i = 0; i < 4; i++) kernel_ok &= h_out[i] == to_float(staging.data() + emb.offset + 2 * i, "BF16");
        printf("check 2, a kernel reads the weights: %s (embedding row 0: %.6g %.6g %.6g %.6g)\n",
               kernel_ok ? "PASS" : "FAIL", h_out[0], h_out[1], h_out[2], h_out[3]);
    } else {
        printf("check 2 skipped: embedding is %s, expected BF16\n", emb.dtype.c_str());
    }

    // check 3: these should match check_weights.py
    printf("\ncompare these with check_weights.py:\n");
    print_tensor(w, back, "model.embed_tokens.weight", 4);
    print_tensor(w, back, "model.layers.0.input_layernorm.weight", 4);
    print_tensor(w, back, "model.layers.0.self_attn.q_proj.weight", 4);
    print_tensor(w, back, "model.layers.0.self_attn.q_proj.weight_scale", 1);
    print_tensor(w, back, "model.layers.29.mlp.down_proj.weight", 4);
    print_tensor(w, back, "model.norm.weight", 4);

    w.free_all();
    return same && kernel_ok ? 0 : 1;
}
