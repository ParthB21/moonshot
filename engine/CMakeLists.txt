cmake_minimum_required(VERSION 3.24)
project(moonshot LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 89)   # RTX 4060 (compute 8.9)

add_executable(moonshot src/main.cu)
target_compile_options(moonshot PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)   # source lines in Nsight

add_executable(test_kernels src/test_kernels.cu)   # checks our kernels against numpy
add_executable(test_matmul src/test_matmul.cu)     # quantizer + ternary matmul on the real weights
add_executable(test_day2 src/test_day2.cu)         # relu2, attention and the output head
