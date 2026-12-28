   #include <cstdio>
   #include <cuda_runtime.h>

   #define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
     printf("CUDA error: %s (line %d)\n", cudaGetErrorString(e), __LINE__); return 1; } } while (0)

   __global__ void read_kernel(const int4* __restrict__ data, size_t n, int* out) {
     int sum = 0;
     size_t stride = (size_t)gridDim.x * blockDim.x;
     for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
       int4 v = data[i];
       sum += v.x + v.y + v.z + v.w;
     }
     if (sum == 0x12345678) *out = sum;
   }

   int main() {
     const size_t bytes = 1ull << 30;
     const size_t n = bytes / sizeof(int4);
     int4* data; int* out;
     CHECK(cudaMalloc(&data, bytes));
     CHECK(cudaMalloc(&out, sizeof(int)));
     CHECK(cudaMemset(data, 0, bytes));

     const int threads = 256;
     int sms, blocksPerSM;
     CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
     CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSM, read_kernel, threads, 0));
     const int blocks = sms * blocksPerSM;
     printf("SMs: %d, blocks/SM: %d\n", sms, blocksPerSM);

     for (int i = 0; i < 5; i++) read_kernel<<<blocks, threads>>>(data, n, out);
     CHECK(cudaDeviceSynchronize());

     cudaEvent_t start, stop;
     CHECK(cudaEventCreate(&start));
     CHECK(cudaEventCreate(&stop));

     const int iters = 20;
     double best = 0;
     for (int t = 0; t < 5; t++) {
       CHECK(cudaEventRecord(start));
       for (int i = 0; i < iters; i++) read_kernel<<<blocks, threads>>>(data, n, out);
       CHECK(cudaEventRecord(stop));
       CHECK(cudaEventSynchronize(stop));
       CHECK(cudaGetLastError());
       float ms;
       CHECK(cudaEventElapsedTime(&ms, start, stop));
       double gbps = (double)bytes * iters / (ms / 1e3) / 1e9;
       printf("trial %d: %.1f GB/s\n", t + 1, gbps);
       if (gbps > best) best = gbps;
     }
     printf("best: %.1f GB/s (%.1f%% of 256 GB/s spec)\n", best, 100.0 * best / 256.0);

     cudaFree(data); cudaFree(out);
     return 0;
   }