# TensorRT dlopen() Crash Reproducer

## Overview

This sample reproduces and demonstrates a workaround for **GitHub Issue #4617**: crash when TensorRT 10.1x is used from a dynamic library loaded via `dlopen()`.

## Problem Description

When TensorRT is used by a dynamic library that is loaded using `dlopen()`, there is a crash when the program finishes. This crash occurs because TensorRT calls `dlclose()` on `libnvinfer_builder_resource.so.10.x` from a static C++ object destructor.

### Root Cause

The issue is caused by the order in which destructors are called when a dynamically loaded library is unloaded:

1. Application calls `dlclose()` on the user library (e.g., `libtensorrt_user.so`)
2. The user library's destructors run
3. TensorRT's static destructors run
4. TensorRT's static destructor calls `dlclose()` on `libnvinfer_builder_resource.so.10.x`
5. This causes a crash due to glibc's destructor implementation details

The problem would be resolved if TensorRT unloaded `libnvinfer_builder_resource` from:
- `nvinfer1::IBuilder` destructor, OR
- A normal function marked with `__attribute__((destructor))` with appropriate priority

Rather than from a static C++ object destructor.

## Environment

- **TensorRT Version**: 10.13, 10.14 (and likely other 10.1x versions)
- **Operating System**: Linux (Ubuntu 24.04.3 LTS tested)
- **CUDA Version**: 13.0
- **GPU**: RTX 5090 (but issue is not GPU-specific)

## Building the Reproducer

### Prerequisites

- TensorRT 10.1x or later installed
- CUDA toolkit
- g++ compiler with C++14 support
- GNU Make

### Build Instructions

```bash
# If TensorRT is installed in standard location (/usr/lib/x86_64-linux-gnu)
make

# If TensorRT is installed in a custom location
make TRT_LIBPATH=/path/to/tensorrt/lib

# Show all available targets
make help
```

## Running the Reproducer

### Demonstrate the Crash (Without Workaround)

```bash
make run
```

**Expected behavior**: The program may crash on exit with a segmentation fault or similar error.

### Demonstrate the Workaround

```bash
make run-workaround
```

**Expected behavior**: The program should exit cleanly without crashing.

## Workaround

Until NVIDIA fixes this issue in the core TensorRT library, you can work around the problem by using the `RTLD_NODELETE` flag when calling `dlopen()`:

```cpp
// Instead of:
void* handle = dlopen("libtensorrt_user.so", RTLD_LAZY);

// Use:
void* handle = dlopen("libtensorrt_user.so", RTLD_LAZY | RTLD_NODELETE);
```

The `RTLD_NODELETE` flag prevents the library from being unloaded when `dlclose()` is called, which avoids the destructor ordering issue.

### Workaround Implications

- **Memory**: The library remains in memory until the process exits
- **Performance**: Minimal impact - only affects library unloading
- **Compatibility**: Works on all Linux systems with glibc

## Technical Details

### File Structure

- `test_main.cpp` - Main program that uses `dlopen()` to load the TensorRT-using library
- `tensorrt_user.cpp` - Shared library that uses TensorRT's `IBuilder` interface
- `Makefile` - Build system for the reproducer
- `README.md` - This file

### How It Works

1. **test_main.cpp** loads `libtensorrt_user.so` using `dlopen()`
2. **libtensorrt_user.so** creates and uses a TensorRT `IBuilder` object
3. When the builder is created, TensorRT internally loads `libnvinfer_builder_resource.so.10.x`
4. **test_main.cpp** calls `dlclose()` on `libtensorrt_user.so`
5. During library unload, TensorRT's static destructor attempts to call `dlclose()` on the resource library
6. This causes a crash due to destructor ordering issues in glibc

### Debugging

To see more details about the crash, you can run with debugging tools:

```bash
# Run with gdb
LD_LIBRARY_PATH=/path/to/tensorrt/lib:. gdb ./test
(gdb) run

# Run with valgrind
LD_LIBRARY_PATH=/path/to/tensorrt/lib:. valgrind ./test

# Check for memory leaks
LD_LIBRARY_PATH=/path/to/tensorrt/lib:. valgrind --leak-check=full ./test --workaround
```

## Recommended Fix (for NVIDIA)

The TensorRT team should fix this issue in the core library by moving the `dlclose()` call from a static C++ destructor to one of the following:

### Option 1: IBuilder Destructor
```cpp
IBuilder::~IBuilder() {
    // Unload libnvinfer_builder_resource.so here
    if (builderResourceHandle) {
        dlclose(builderResourceHandle);
        builderResourceHandle = nullptr;
    }
}
```

### Option 2: Destructor Function with Priority
```cpp
__attribute__((destructor(101)))
static void cleanup_builder_resource() {
    // Unload libnvinfer_builder_resource.so here
    if (builderResourceHandle) {
        dlclose(builderResourceHandle);
        builderResourceHandle = nullptr;
    }
}
```

### Option 3: Use RTLD_NODELETE When Loading
```cpp
// When TensorRT loads libnvinfer_builder_resource.so
void* handle = dlopen("libnvinfer_builder_resource.so.10.x", 
                      RTLD_LAZY | RTLD_NODELETE);
```

## References

- **GitHub Issue**: [#4617](https://github.com/NVIDIA/TensorRT/issues/4617)
- **TensorRT Documentation**: [NVIDIA TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html)
- **dlopen man page**: `man dlopen`
- **glibc destructor behavior**: [glibc documentation](https://www.gnu.org/software/libc/manual/html_node/Cleanups-on-Exit.html)

## Related Issues

This issue is similar to other dynamic library loading problems:
- Libraries that use static destructors to clean up resources
- Destructor ordering issues in C++
- Dynamic library dependency management

## Testing

To verify that the fix works once implemented by NVIDIA:

1. Build the reproducer: `make`
2. Run without workaround: `make run`
3. Verify it exits cleanly without crashing
4. The workaround should no longer be necessary

## License

This sample is provided under the Apache 2.0 license. See the LICENSE file in the TensorRT repository root for details.

## Support

For issues related to this reproducer, please file a bug report on the [TensorRT GitHub repository](https://github.com/NVIDIA/TensorRT/issues).

For general TensorRT support, please visit the [NVIDIA Developer Forums](https://forums.developer.nvidia.com/c/accelerated-computing/deep-learning/tensorrt/).
