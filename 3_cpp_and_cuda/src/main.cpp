#include "cuda/gpu_lib.h"

#include <iostream>
#include <vector>

int main()
{
    constexpr int n = 1000;
    std::vector<float> a(n);
    std::vector<float> b(n);
    std::vector<float> c(n, 0.0f);

    for (int i = 0; i < n; ++i)
    {
        a[i] = static_cast<float>(i);
        b[i] = static_cast<float>(i * 10);
    }

    if (!runVectorAdd(a.data(), b.data(), c.data(), n))
    {
        std::cerr << "CUDA vector add failed.\n";
        return 1;
    }

    std::cout << "Result from CUDA for the first 10 values:\n";
    for (int i = 0; i < 1000; ++i)
    {
        std::cout << "c[" << i << "] = " << c[i] << '\n';
    }

    std::cout << "...\n";
    std::cout << "Last value: c[" << (n - 1) << "] = " << c[n - 1] << '\n';

    return 0;
}
