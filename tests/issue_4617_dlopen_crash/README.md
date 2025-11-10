# TensorRT Issue #4617: dlopen() Crash Test

## Overview

This test reproduces GitHub Issue #4617, where TensorRT 10.1x crashes when used from a dynamic library loaded with `dlopen()`.

## Problem Description

When TensorRT is used by a dynamic library that is loaded using `dlopen()`, there is a crash when the program finishes. This is caused by TensorRT calling `dlclose()` on `libnvinfer_builder_resource.so.10.x` from a static C++ object destructor.

The crash occurs due to destructor ordering issues in glibc:
1. The main program calls `dlclose()` on the wrapper library
2. The wrapper library's destructors run
3. TensorRT's static destructors attempt to `dlclose()` the builder resource library
4. This causes a crash because the library unloading order conflicts with glibc's destructor execution order

## Environment

- **TensorRT Version**: 10.13, 10.14 (and likely other 10.1x versions)
- **Operating System**: Linux (Ubuntu 24.04.3 LTS tested)
- **Architecture**: x86_64

## Building

### Prerequisites

- TensorRT 10.1x installed
- GCC/G++ with C++17 support
- Make

### Build Commands

```bash
# Default build (assumes TensorRT in /usr/lib/x86_64-linux-gnu)
make

# Build with custom TensorRT path
make TRT_LIB_DIR=/path/to/TensorRT-10.13.3.9/lib
```

## Running the Test

### Reproduce the Crash

```bash
# Run the test (will likely crash on exit)
make run

# Or manually:
LD_LIBRARY_PATH=/path/to/tensorrt/lib:. ./test
```

**Expected Behavior**: The program will execute successfully but crash during exit with a segmentation fault or similar error.

### Test Output

```
=== TensorRT dlopen() Crash Test (Issue #4617) ===
Loading TensorRT wrapper library...
Library loaded successfully.
Calling TensorRT builder test...
  Creating TensorRT builder...
  Builder created successfully
  TensorRT version: 10.13.3
  Testing builder operations...
  Number of DLA engines: 0
  Destroying builder...
  Builder destroyed
Test function returned: 0
Closing library...
Library closed successfully.
Exiting program...
NOTE: If the program crashes after this message, it's due to Issue #4617
Segmentation fault (core dumped)
```

## Workarounds

### Workaround 1: Use RTLD_NODELETE Flag

Modify the `dlopen()` call to use the `RTLD_NODELETE` flag:

```cpp
void* handle = dlopen("./libtrt_wrapper.so", RTLD_LAZY | RTLD_NODELETE);
```

This prevents the library from being unloaded, avoiding the destructor ordering issue.

**Pros**: Simple, effective
**Cons**: Library remains in memory until process exit

### Workaround 2: Don't Use dlclose()

Simply don't call `dlclose()` on libraries that use TensorRT. Let the OS clean up on process exit.

```cpp
// Load library
void* handle = dlopen("./libtrt_wrapper.so", RTLD_LAZY);

// Use library...

// Don't call dlclose(handle);
// Let OS clean up on exit
```

### Workaround 3: Static Linking

Link TensorRT statically instead of dynamically loading it.

## Proposed Solution

The issue should be fixed in TensorRT itself by:

1. **Moving cleanup to IBuilder destructor**: Unload `libnvinfer_builder_resource.so` from the `IBuilder` destructor instead of a static destructor
2. **Using __attribute__((destructor))**: Use a function marked with `__attribute__((destructor))` instead of C++ static destructors for cleanup
3. **Reference counting**: Implement proper reference counting for the builder resource library

## Files

- `test.cpp` - Main test program that loads the wrapper library via dlopen()
- `trt_wrapper.cpp` - Dynamic library that uses TensorRT IBuilder
- `trt_wrapper.h` - Header for the wrapper library
- `Makefile` - Build system
- `README.md` - This file

## Related Issues

- GitHub Issue: #4617
- TensorRT Version: 10.13, 10.14

## References

- [TensorRT Documentation](https://docs.nvidia.com/deeplearning/tensorrt/)
- [dlopen man page](https://man7.org/linux/man-pages/man3/dlopen.3.html)
- [glibc destructor ordering](https://sourceware.org/glibc/wiki/Destructor_Ordering)
