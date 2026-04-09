# cpp_and_cuda

## Goal

Call CUDA-backed code from a regular C++ file.

## What this exercise teaches

- How to keep CUDA code in a `.cu` file
- How to expose a normal C-style API in a header
- How a `.cpp` file can call into CUDA code without launching kernels directly

## Files

- `src/main.cpp`: regular C++ program
- `cuda/gpu_lib.h`: interface exposed to C++
- `cuda/gpu_lib.cu`: CUDA implementation
- `BUILD.bazel`: uses `cuda_library` and `cc_binary`
- `MODULE.bazel`: Bazel module file and `rules_cuda` setup
- `.bazelrc`: Bazel defaults for CUDA builds and local Windows tool paths

## Build

```powershell
bazelisk build //:cpp_and_cuda
```

## Run

```powershell
bazelisk run //:cpp_and_cuda
```

## Expected behavior

The C++ program calls a function from the CUDA file, the CUDA code launches a
kernel, and the result comes back to the CPU for printing.

## Notes

- This exercise uses `rules_cuda` instead of a custom `genrule`.
- Bazel still uses `nvcc` and MSVC under the hood on Windows.
- `bazelisk` or `bazel` must be installed and available in `PATH`.
- On Windows, `rules_cuda` needs `BAZEL_VC` and `CUDA_PATH`. This exercise sets
  them in `.bazelrc` for the current machine.
- If Visual Studio or CUDA is installed in a different location, update
  `.bazelrc`.
