// Copies every tensor into one GPU allocation, each starting at a multiple of 256 bytes
// (the file packs them back to back, and kernels read fastest from aligned addresses).
#pragma once

#include <cuda_runtime.h>
#include <cstring>
#include "safetensors.h"

#define CUDA_CHECK(call) do {                                                  \
    cudaError_t err_ = (call);                                                 \
    if (err_ != cudaSuccess) {                                                 \
        fprintf(stderr, "CUDA error: %s\n  at %s:%d\n  in %s\n",               \
                cudaGetErrorString(err_), __FILE__, __LINE__, #call);          \
        exit(1);                                                               \
    }                                                                          \
} while (0)

const uint64_t ALIGN = 256;

inline uint64_t round_up(uint64_t x, uint64_t a) { return (x + a - 1) / a * a; }

struct GpuTensor {
    void* ptr = nullptr;          // GPU address
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t bytes = 0;
    uint64_t offset = 0;          // position inside the big allocation
};

struct GpuWeights {
    uint8_t* base = nullptr;
    uint64_t total_bytes = 0;
    std::map<std::string, GpuTensor> tensors;

    const GpuTensor& get(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) { fprintf(stderr, "no tensor named %s\n", name.c_str()); exit(1); }
        return it->second;
    }

    void free_all() { if (base) cudaFree(base); base = nullptr; }
};

// Lays everything out on the CPU first, then does one big copy (much faster than 542 small ones).
// `staging` is the CPU copy, kept so the caller can check the upload.
inline GpuWeights upload_weights(const SafetensorsFile& file, std::vector<uint8_t>& staging) {
    GpuWeights w;

    uint64_t offset = 0;
    for (const auto& [name, info] : file.tensors) {
        GpuTensor t;
        t.dtype = info.dtype;
        t.shape = info.shape;
        t.bytes = info.bytes();
        t.offset = offset;
        w.tensors[name] = t;
        offset = round_up(offset + t.bytes, ALIGN);
    }
    w.total_bytes = offset;

    staging.assign(w.total_bytes, 0);
    for (const auto& [name, info] : file.tensors)
        memcpy(staging.data() + w.tensors[name].offset, file.data.data() + info.begin, info.bytes());

    CUDA_CHECK(cudaMalloc(&w.base, w.total_bytes));
    CUDA_CHECK(cudaMemcpy(w.base, staging.data(), w.total_bytes, cudaMemcpyHostToDevice));
    for (auto& [name, t] : w.tensors) t.ptr = w.base + t.offset;

    return w;
}
