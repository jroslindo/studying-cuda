#include "cuda/gpu_lib.h"

#include <cstdio>
#include <vector>

#include <cuda_runtime.h>

namespace {

constexpr int kThreadsPerBlock = 256;

__global__ void blockReduceKernel(const float* input, float* partialSums, int n) {
    __shared__ float shared[kThreadsPerBlock];

    int globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    int localIdx = threadIdx.x;

    shared[localIdx] = (globalIdx < n) ? input[globalIdx] : 0.0f;
    __syncthreads();

    // Repeatedly halve the active range. Shared memory keeps intermediate
    // values close to the block instead of rereading global memory each step.
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (localIdx < stride) {
            shared[localIdx] += shared[localIdx + stride];
        }
        __syncthreads();
    }

    if (localIdx == 0) {
        partialSums[blockIdx.x] = shared[0];
    }
}

}  // namespace

bool reduceSumSharedMemory(const float* input, int n, float* output) {
    if (input == nullptr || output == nullptr || n <= 0) {
        std::fprintf(stderr, "Invalid arguments for reduceSumSharedMemory.\n");
        return false;
    }

    int blocks = (n + kThreadsPerBlock - 1) / kThreadsPerBlock;
    size_t inputBytes = static_cast<size_t>(n) * sizeof(float);
    size_t partialBytes = static_cast<size_t>(blocks) * sizeof(float);

    float* dInput = nullptr;
    float* dPartials = nullptr;
    std::vector<float> hostPartials(blocks, 0.0f);

    cudaError_t err = cudaMalloc(&dInput, inputBytes);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "cudaMalloc(dInput) failed: %s\n", cudaGetErrorString(err));
        return false;
    }

    err = cudaMalloc(&dPartials, partialBytes);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "cudaMalloc(dPartials) failed: %s\n", cudaGetErrorString(err));
        cudaFree(dInput);
        return false;
    }

    err = cudaMemcpy(dInput, input, inputBytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "cudaMemcpy H2D failed: %s\n", cudaGetErrorString(err));
        cudaFree(dInput);
        cudaFree(dPartials);
        return false;
    }

    blockReduceKernel<<<blocks, kThreadsPerBlock>>>(dInput, dPartials, n);

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "Kernel launch failed: %s\n", cudaGetErrorString(err));
        cudaFree(dInput);
        cudaFree(dPartials);
        return false;
    }

    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "Kernel execution failed: %s\n", cudaGetErrorString(err));
        cudaFree(dInput);
        cudaFree(dPartials);
        return false;
    }

    err = cudaMemcpy(hostPartials.data(), dPartials, partialBytes, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "cudaMemcpy D2H failed: %s\n", cudaGetErrorString(err));
        cudaFree(dInput);
        cudaFree(dPartials);
        return false;
    }

    *output = 0.0f;
    for (float value : hostPartials) {
        *output += value;
    }

    cudaFree(dInput);
    cudaFree(dPartials);
    return true;
}
