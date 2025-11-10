# TensorRT Tests

This directory contains regression tests and unit tests for TensorRT OSS components.

## Test Categories

### Regression Tests

#### dlopen_crash (GitHub Issue #4617)
Tests for the crash that occurs when TensorRT 10.1x is used from a dynamic library loaded via `dlopen()`.

**Location**: `tests/dlopen_crash/`

**Description**: This test reproduces and validates the fix for a crash during program termination when TensorRT is used from a dynamically loaded library. The issue occurs because TensorRT's static destructors try to execute after the library has been unloaded.

**Quick Start**:
```bash
cd tests/dlopen_crash
make run
```

**Documentation**: See [tests/dlopen_crash/README.md](dlopen_crash/README.md) for detailed information.

## Building Tests

### Using Make
```bash
cd tests/dlopen_crash
make
```

### Using CMake
```bash
mkdir build && cd build
cmake .. -DTRT_LIB_DIR=/path/to/tensorrt/lib
make
ctest
```

## Running Tests

### Individual Test
```bash
cd tests/dlopen_crash
./run_test.sh
```

### All Tests (via CMake)
```bash
cd build
ctest --verbose
```

## Adding New Tests

To add a new test:

1. Create a new directory under `tests/`
2. Add your test source files
3. Create a `CMakeLists.txt` file
4. Add the subdirectory to `tests/CMakeLists.txt`
5. Document your test in this README

## Test Requirements

- C++ compiler with C++17 support
- TensorRT 10.x or later
- CUDA toolkit
- CMake 3.13 or later (for CMake builds)
- GNU Make (for Makefile builds)

## Contributing

When contributing tests, please ensure:

- Tests are well-documented
- Tests include both positive and negative cases
- Tests follow TensorRT coding guidelines
- Tests include proper license headers
- Tests are reproducible and deterministic

## License

SPDX-License-Identifier: Apache-2.0

Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
