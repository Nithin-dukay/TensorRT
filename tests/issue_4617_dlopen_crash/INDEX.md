# Issue #4617 Test Suite - File Index

## Quick Navigation

- **Getting Started**: [README.md](README.md)
- **Technical Analysis**: [ISSUE_ANALYSIS.md](ISSUE_ANALYSIS.md)
- **Test Suite Overview**: [SUMMARY.md](SUMMARY.md)
- **This Index**: INDEX.md

## File Organization

### 📋 Documentation Files

| File | Purpose | Audience |
|------|---------|----------|
| [README.md](README.md) | User guide with quick start instructions | All users |
| [ISSUE_ANALYSIS.md](ISSUE_ANALYSIS.md) | Deep technical analysis of the issue | Developers, TensorRT team |
| [SUMMARY.md](SUMMARY.md) | Overview of the test suite | All users |
| [INDEX.md](INDEX.md) | This file - navigation guide | All users |

### 🧪 Test Programs

| File | Purpose | Expected Behavior |
|------|---------|-------------------|
| [test.cpp](test.cpp) | Basic reproducer | **Crashes on exit** |
| [test_with_workaround.cpp](test_with_workaround.cpp) | RTLD_NODELETE workaround | Exits cleanly |
| [test_dlopen_scenarios.cpp](test_dlopen_scenarios.cpp) | Comprehensive unit tests | Tests multiple scenarios |

### 📚 Library Components

| File | Purpose | Type |
|------|---------|------|
| [trt_wrapper.h](trt_wrapper.h) | Wrapper library header | C header |
| [trt_wrapper.cpp](trt_wrapper.cpp) | Wrapper library implementation | C++ source |

### 🔧 Build System

| File | Purpose |
|------|---------|
| [Makefile](Makefile) | Build system for all tests |
| [verify_setup.sh](verify_setup.sh) | Setup verification script |

## Usage Workflows

### Workflow 1: Reproduce the Issue

```bash
# 1. Verify setup
./verify_setup.sh

# 2. Build tests
make

# 3. Run basic test (will crash)
make run
```

**Expected**: Program crashes on exit

### Workflow 2: Test Workaround

```bash
# 1. Build tests
make

# 2. Run with workaround
make run-with-workaround
```

**Expected**: Program exits cleanly

### Workflow 3: Run Unit Tests

```bash
# 1. Build tests
make

# 2. Run comprehensive tests
make test
```

**Expected**: All tests pass (with workarounds)

### Workflow 4: Custom TensorRT Path

```bash
# Build with custom paths
make TRT_INCLUDE_DIR=/path/to/include TRT_LIB_DIR=/path/to/lib

# Run tests
make test
```

## Code Examples

### Example 1: Reproducing the Crash

See: [test.cpp](test.cpp)

```cpp
void* handle = dlopen("./libtrt_wrapper.so", RTLD_LAZY);
// ... use library ...
dlclose(handle);  // Crash occurs during program exit
```

### Example 2: Using RTLD_NODELETE Workaround

See: [test_with_workaround.cpp](test_with_workaround.cpp)

```cpp
void* handle = dlopen("./libtrt_wrapper.so", RTLD_LAZY | RTLD_NODELETE);
// ... use library ...
dlclose(handle);  // No crash - library stays in memory
```

### Example 3: TensorRT Wrapper

See: [trt_wrapper.cpp](trt_wrapper.cpp)

```cpp
extern "C" int test_tensorrt_builder() {
    nvinfer1::IBuilder* builder = nvinfer1::createInferBuilder(gLogger);
    // ... use builder ...
    delete builder;
    return 0;
}
```

## Makefile Targets

| Target | Description |
|--------|-------------|
| `make` or `make all` | Build all executables and libraries |
| `make run` | Run basic test (reproduces crash) |
| `make run-with-workaround` | Run test with RTLD_NODELETE |
| `make test` | Run comprehensive unit tests |
| `make clean` | Remove all build artifacts |
| `make help` | Show help message |

## Environment Variables

| Variable | Default | Purpose |
|----------|---------|---------|
| `TRT_INCLUDE_DIR` | `../../include` | Path to TensorRT headers |
| `TRT_LIB_DIR` | `/usr/lib/x86_64-linux-gnu` | Path to TensorRT libraries |

## Test Matrix

| Test | dlopen Flags | dlclose Called | Expected Result |
|------|--------------|----------------|-----------------|
| Basic | `RTLD_LAZY` | Yes | **Crash on exit** |
| RTLD_NODELETE | `RTLD_LAZY \| RTLD_NODELETE` | Yes | Clean exit |
| No dlclose | `RTLD_LAZY` | No | Clean exit |
| RTLD_GLOBAL | `RTLD_LAZY \| RTLD_GLOBAL \| RTLD_NODELETE` | Yes | Clean exit |

## Workaround Comparison

| Workaround | Pros | Cons | Recommended |
|------------|------|------|-------------|
| RTLD_NODELETE | Simple, effective | Library stays in memory | ✅ Yes |
| Skip dlclose() | Very simple | Less explicit | ⚠️ Maybe |
| RTLD_GLOBAL | Good for plugins | Symbol conflicts | ⚠️ Situational |

## For Different Audiences

### 👤 End Users

Start here:
1. [README.md](README.md) - Quick start guide
2. [test_with_workaround.cpp](test_with_workaround.cpp) - Working example
3. Run: `make run-with-workaround`

### 👨‍💻 Application Developers

Read these:
1. [README.md](README.md) - Problem overview
2. [ISSUE_ANALYSIS.md](ISSUE_ANALYSIS.md) - Technical details
3. [test_dlopen_scenarios.cpp](test_dlopen_scenarios.cpp) - Test patterns

### 🔬 TensorRT Developers

Focus on:
1. [ISSUE_ANALYSIS.md](ISSUE_ANALYSIS.md) - Root cause and proposed fixes
2. [test.cpp](test.cpp) - Minimal reproducer
3. [test_dlopen_scenarios.cpp](test_dlopen_scenarios.cpp) - Validation suite

### 🧪 QA Engineers

Use these:
1. [verify_setup.sh](verify_setup.sh) - Environment validation
2. [test_dlopen_scenarios.cpp](test_dlopen_scenarios.cpp) - Test suite
3. [Makefile](Makefile) - Automated testing

## Related Resources

### Internal References
- TensorRT OSS: [../../README.md](../../README.md)
- TensorRT Changelog: [../../CHANGELOG.md](../../CHANGELOG.md)

### External References
- GitHub Issue: [#4617](https://github.com/NVIDIA/TensorRT/issues/4617)
- dlopen man page: https://man7.org/linux/man-pages/man3/dlopen.3.html
- TensorRT Documentation: https://docs.nvidia.com/deeplearning/tensorrt/

## Troubleshooting

### Build Fails

1. Check TensorRT installation: `./verify_setup.sh`
2. Set correct paths: `export TRT_LIB_DIR=/path/to/lib`
3. Check compiler: `g++ --version` (need C++17 support)

### Test Crashes Immediately

- This is expected for `make run` (basic test)
- Use `make run-with-workaround` for clean execution
- See [README.md](README.md) for details

### Library Not Found

```bash
# Set LD_LIBRARY_PATH
export LD_LIBRARY_PATH=/path/to/tensorrt/lib:$LD_LIBRARY_PATH

# Or use make with custom path
make run TRT_LIB_DIR=/path/to/tensorrt/lib
```

## Contributing

To add new tests:
1. Add test function to [test_dlopen_scenarios.cpp](test_dlopen_scenarios.cpp)
2. Update [SUMMARY.md](SUMMARY.md) with new test description
3. Update this index if adding new files

## Version Information

- **Created**: 2025-11-10
- **TensorRT Versions Affected**: 10.13, 10.14, likely all 10.1x
- **Test Suite Version**: 1.0

## License

All files: Apache 2.0 (see file headers)

---

**Need Help?**
- Start with [README.md](README.md)
- For technical details: [ISSUE_ANALYSIS.md](ISSUE_ANALYSIS.md)
- For test overview: [SUMMARY.md](SUMMARY.md)
