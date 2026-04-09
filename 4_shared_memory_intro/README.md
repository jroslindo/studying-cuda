# shared_memory_intro

## Goal

Learn why shared memory is useful by doing a block-level sum reduction.

## Why this example uses shared memory

Each block loads its values into shared memory, then reuses that shared data
during the reduction steps. That is a good fit for shared memory because the
same block data is read many times by many threads.

This is very different from plain vector add, where each input value is usually
read once and then never reused.

## Files

- `src/main.cpp`: regular C++ driver program
- `cuda/gpu_lib.h`: interface exposed to C++
- `cuda/gpu_lib.cu`: CUDA reduction implementation using shared memory
- `BUILD.bazel`: Bazel targets
- `MODULE.bazel`: Bazel module setup
- `.bazelversion`: pins the Bazel version used by `bazelisk`
- `.bazelrc`: local Bazel defaults for CUDA on this machine

## Build

```powershell
bazelisk build //:shared_memory_intro
```

## Run

```powershell
bazelisk run //:shared_memory_intro
```

## What to observe

- Each block writes one partial sum
- Shared memory is used inside a block
- The CPU finishes the final sum from the block partials
- GPU and CPU sums should match
