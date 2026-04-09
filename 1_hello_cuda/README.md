# hello_cuda

## Goal

Run the smallest possible CUDA program and confirm the GPU executes a kernel.

## What this exercise teaches

- What a CUDA kernel looks like
- How to launch a kernel with `<<<blocks, threads>>>`
- The difference between CPU code and GPU code
- Why `cudaDeviceSynchronize()` matters

## Build

```powershell
.\build.ps1
```

Note: `nvcc` and Microsoft C++ (`cl.exe`) must both be available in the shell.
This exercise's `build.ps1` also tries to locate Visual Studio automatically
and force the x64 MSVC toolchain, which avoids common Windows `nvcc` issues.

## Run

```powershell
.\run.ps1
```

## Expected behavior

The CPU prints one line, then the GPU prints one line per thread, then the CPU
prints a final completion line.

## Windows setup note

If the build fails with `Cannot find compiler 'cl.exe' in PATH`, or `cudafe++`
crashes, open one of these shells before building:

- `x64 Native Tools Command Prompt`
- `Developer PowerShell`

Then change into this folder and run the scripts again.
