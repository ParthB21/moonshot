   #include <cstdio>
   int main() {
     cudaDeviceProp p; cudaGetDeviceProperties(&p, 0);
     printf("%s  cc %d.%d  SMs %d\n", p.name, p.major, p.minor, p.multiProcessorCount);
     printf("smem/SM %zu  smem/block optin %zu  L2 %d  regs/SM %d\n",
       p.sharedMemPerMultiprocessor, p.sharedMemPerBlockOptin, p.l2CacheSize, p.regsPerMultiprocessor);
   }