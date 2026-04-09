#include "cuda/gpu_lib.h"

#include <cmath>
#include <iostream>
#include <vector>

namespace {

float computeCpuSum(const std::vector<float>& values) {
    float sum = 0.0f;
    for (float value : values) {
        sum += value;
    }
    return sum;
}

}  // namespace

int main() {
    constexpr int n = 4096;
    std::vector<float> values(n);

    for (int i = 0; i < n; ++i) {
        values[i] = 1.0f + static_cast<float>(i % 5);
    }

    float gpuSum = 0.0f;
    if (!reduceSumSharedMemory(values.data(), n, &gpuSum)) {
        std::cerr << "Shared memory reduction failed.\n";
        return 1;
    }

    float cpuSum = computeCpuSum(values);

    std::cout << "Shared memory reduction example\n";
    std::cout << "Input size: " << n << '\n';
    std::cout << "CPU sum: " << cpuSum << '\n';
    std::cout << "GPU sum: " << gpuSum << '\n';

    if (std::fabs(cpuSum - gpuSum) > 0.001f) {
        std::cerr << "Mismatch between CPU and GPU results.\n";
        return 1;
    }

    std::cout << "CPU and GPU results match.\n";
    return 0;
}
