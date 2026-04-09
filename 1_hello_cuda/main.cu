#include <cstdio>
#include <cuda_runtime.h>

__global__ void helloFromGpu() {
    printf("Hello from GPU! block=%d thread=%d\n", blockIdx.x, threadIdx.x);
}

int main() {
    printf("Hello from CPU!\n");

    helloFromGpu<<<2, 4>>>();

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "Kernel launch failed: %s\n", cudaGetErrorString(err));
        return 1;
    }

    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA execution failed: %s\n", cudaGetErrorString(err));
        return 1;
    }

    printf("GPU work finished.\n");
    return 0;
}
