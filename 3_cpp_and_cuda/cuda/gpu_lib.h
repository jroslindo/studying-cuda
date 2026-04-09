#pragma once

// Expose a plain C-style function so regular C++ code can call CUDA-backed work
// without knowing anything about kernels.
bool runVectorAdd(const float* a, const float* b, float* c, int n);
