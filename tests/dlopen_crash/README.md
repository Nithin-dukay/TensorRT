# TensorRT dlopen Crash Test (GitHub Issue #4617)

## Overview

This test reproduces and validates the fix for **GitHub Issue #4617**: a crash that occurs when TensorRT 10.1x is used from a dynamic library loaded via `dlopen()`.

## Problem Description

### Symptoms
When a shared library that uses TensorRT is loaded via `dlopen()` and then unloaded via `dlclose()`, the program crashes during termination.

### Root Cause
The crash occurs because TensorRT performs `dlclose()` on `libnvinfer_builder_resource.so.10.x` from a static C++ object destructor. When the user's library is unloaded via `dlclose()`, the library code is unmapped from memory. However, TensorRT's static destructors may still try to execute after this point, attempting to access code that has been unmapped, resulting in a segmentation fault.

### Technical Details
The issue is related to the order of destructor execution in glibc:
1. User calls `dlclose()` on their library
2. The library's code is unmapped from memory
3. During program exit, static C++ destructors are called
4. TensorRT's static destructor tries to `dlclose()` `libnvinfer_builder_resource.so`
5. This destructor code was in the unmapped library → **CRASH**

### Affected Versions
- TensorRT 10.13
- TensorRT 10.14
- Potentially other 10.1x versions

### Environment
- **OS**: Linux (Ubuntu 24.04.3 LTS tested)
- **GPU**: RTX 5090 (and others)
- **CUDA**: 13.0
- **Driver**: 580.95.05

## Proposed Solution

The problem would be resolved if TensorRT unloaded `libnvinfer_builder_resource` from one of these locations instead of a static C++ destructor:
1. `nvinfer1::IBuilder` destructor
2. A normal function marked with `__attribute__((destructor))`

These approaches ensure cleanup happens before the library is unmapped.

## Test Structure

### Files

- **`tensorrt_user.cpp`**: Shared library that uses TensorRT IBuilder API
  - Exports `initializeTensorRT()` function
  - Exports `cleanupTensorRT()` function
  - Uses `__attribute__((constructor))` and `__attribute__((destructor))` for lifecycle tracking

- **`test.cpp`**: Test program that reproduces the issue
  - Loads `libtensorrt_user.so` via `dlopen()`
  - Calls `initializeTensorRT()` to use TensorRT
  - Unloads the library via `dlclose()`
  - Exits (crash may occur here)

- **`Makefile`**: Build system
  - Builds the shared library
  - Builds the test program
  - Provides `run` target for easy testing

## Building the Test

### Prerequisites

- C++ compiler with C++17 support (g++ or clang++)
- TensorRT 10.x installed
- CUDA toolkit

### Build Commands

#### Using default paths (TensorRT installed system-wide):
```bash
make
```

#### Using TensorRT from a tarball:
```bash
export TRT_LIBPATH=/path/to/TensorRT-10.x.x.x
make
```

#### Using custom paths:
```bash
make TRT_INCLUDE_DIR=/path/to/include TRT_LIB_DIR=/path/to/lib
```

## Running the Test

### Quick Run
```bash
make run
```

### Manual Run
```bash
# Build first
make

# Run with proper library path
LD_LIBRARY_PATH=/path/to/tensorrt/lib:. ./test
```

### Expected Output (Without Fix)

```
=== TensorRT dlopen() Crash Reproducer ===
Testing GitHub Issue #4617

[test] Loading library: ./libtensorrt_user.so
[tensorrt_user] Library loaded (constructor called)
[test] Library loaded successfully
[test] Calling initializeTensorRT()...
[tensorrt_user] Initializing TensorRT...
[tensorrt_user] IBuilder created successfully
[tensorrt_user] TensorRT version: 10.x.x
[tensorrt_user] IBuilder destroyed, returning...
[test] initializeTensorRT() completed successfully
[test] Calling cleanupTensorRT()...
[tensorrt_user] Cleanup called
[test] Unloading library with dlclose()...
[tensorrt_user] Library unloading (destructor called)
[test] Library unloaded successfully
[test] Exiting program...

=== If the program crashes after this point ===
=== it confirms GitHub Issue #4617 ===

Segmentation fault (core dumped)
```

### Expected Output (With Fix)

The program should exit cleanly without a segmentation fault:

```
=== TensorRT dlopen() Crash Reproducer ===
Testing GitHub Issue #4617

[test] Loading library: ./libtensorrt_user.so
[tensorrt_user] Library loaded (constructor called)
[test] Library loaded successfully
[test] Calling initializeTensorRT()...
[tensorrt_user] Initializing TensorRT...
[tensorrt_user] IBuilder created successfully
[tensorrt_user] TensorRT version: 10.x.x
[tensorrt_user] IBuilder destroyed, returning...
[test] initializeTensorRT() completed successfully
[test] Calling cleanupTensorRT()...
[tensorrt_user] Cleanup called
[test] Unloading library with dlclose()...
[tensorrt_user] Library unloading (destructor called)
[test] Library unloaded successfully
[test] Exiting program...

=== If the program crashes after this point ===
=== it confirms GitHub Issue #4617 ===

[Program exits cleanly with code 0]
```

## Debugging

### Getting a Stack Trace

If the crash occurs, you can get a stack trace using gdb:

```bash
gdb ./test
(gdb) run
# Wait for crash
(gdb) bt
```

### Using Valgrind

```bash
LD_LIBRARY_PATH=/path/to/tensorrt/lib:. valgrind --leak-check=full ./test
```

### Core Dump Analysis

Enable core dumps:
```bash
ulimit -c unlimited
```

Run the test and analyze the core dump:
```bash
LD_LIBRARY_PATH=/path/to/tensorrt/lib:. ./test
gdb ./test core
(gdb) bt
```

## Workarounds

Until TensorRT is fixed, users can work around this issue by:

1. **Avoid `dlclose()`**: Keep the library loaded for the lifetime of the program
   ```cpp
   void* handle = dlopen("libtensorrt_user.so", RTLD_LAZY | RTLD_NODELETE);
   ```
   The `RTLD_NODELETE` flag prevents the library from being unloaded.

2. **Static Linking**: Link TensorRT statically instead of dynamically loading it

3. **Process Isolation**: Use separate processes instead of dynamic libraries

## Integration with TensorRT Test Suite

This test can be integrated into the TensorRT test suite as a regression test. Once the fix is implemented in TensorRT core, this test should pass consistently.

### CMake Integration

A `CMakeLists.txt` file can be added to integrate this test with the TensorRT build system:

```cmake
add_library(tensorrt_user SHARED tensorrt_user.cpp)
target_link_libraries(tensorrt_user nvinfer)

add_executable(dlopen_crash_test test.cpp)
target_link_libraries(dlopen_crash_test dl)

add_test(NAME dlopen_crash_test COMMAND dlopen_crash_test)
```

## References

- **GitHub Issue**: [#4617](https://github.com/NVIDIA/TensorRT/issues/4617)
- **TensorRT Documentation**: [NVIDIA TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html)
- **Related**: `dlopen(3)`, `dlclose(3)`, `__attribute__((destructor))`

## License

SPDX-License-Identifier: Apache-2.0

Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
