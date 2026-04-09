#include "cuda/gpu_lib.h"

#include <cstdio>
#include <cuda_runtime.h>

__global__ void vectorAddKernel(const float* a, const float* b, float* c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        c[idx] = a[idx] + b[idx];
    }
}

bool runVectorAdd(const float* a, const float* b, float* c, int n) {
    float* dA = nullptr;
    float* dB = nullptr;
    float* dC = nullptr;

    size_t bytes = static_cast<size_t>(n) * sizeof(float);

    cudaError_t err = cudaMalloc(&dA, bytes);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "cudaMalloc(dA) failed: %s\n", cudaGetErrorString(err));
        return false;
    }

    err = cudaMalloc(&dB, bytes);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "cudaMalloc(dB) failed: %s\n", cudaGetErrorString(err));
        cudaFree(dA);
        return false;
    }

    err = cudaMalloc(&dC, bytes);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "cudaMalloc(dC) failed: %s\n", cudaGetErrorString(err));
        cudaFree(dA);
        cudaFree(dB);
        return false;
    }

    err = cudaMemcpy(dA, a, bytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "cudaMemcpy H2D for a failed: %s\n", cudaGetErrorString(err));
        cudaFree(dA);
        cudaFree(dB);
        cudaFree(dC);
        return false;
    }

    err = cudaMemcpy(dB, b, bytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "cudaMemcpy H2D for b failed: %s\n", cudaGetErrorString(err));
        cudaFree(dA);
        cudaFree(dB);
        cudaFree(dC);
        return false;
    }

    int threadsPerBlock = 128;
    int blocks = (n + threadsPerBlock - 1) / threadsPerBlock;
    vectorAddKernel<<<blocks, threadsPerBlock>>>(dA, dB, dC, n);

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "Kernel launch failed: %s\n", cudaGetErrorString(err));
        cudaFree(dA);
        cudaFree(dB);
        cudaFree(dC);
        return false;
    }

    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "Kernel execution failed: %s\n", cudaGetErrorString(err));
        cudaFree(dA);
        cudaFree(dB);
        cudaFree(dC);
        return false;
    }

    err = cudaMemcpy(c, dC, bytes, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "cudaMemcpy D2H for c failed: %s\n", cudaGetErrorString(err));
        cudaFree(dA);
        cudaFree(dB);
        cudaFree(dC);
        return false;
    }

    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
    return true;
}
