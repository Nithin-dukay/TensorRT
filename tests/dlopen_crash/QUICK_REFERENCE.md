# Quick Reference - TensorRT dlopen Crash Test

## One-Line Summary
Test for GitHub Issue #4617: TensorRT 10.1x crashes when used from a library loaded via `dlopen()`.

## Quick Commands

### Build and Run
```bash
cd tests/dlopen_crash
./run_test.sh
```

### Manual Build
```bash
make                                    # Build with system TensorRT
make TRT_LIBPATH=/path/to/TensorRT-10.x # Build with custom TensorRT
```

### Manual Run
```bash
LD_LIBRARY_PATH=/path/to/tensorrt/lib:. ./test
```

### Clean
```bash
make clean
```

## Expected Results

### Issue Present (Crash)
```
[test] Exiting program...
Segmentation fault (core dumped)
```
Exit code: 139

### Issue Fixed (Success)
```
[test] Exiting program...
[Program exits cleanly]
```
Exit code: 0

## Files Overview

| File | Purpose |
|------|---------|
| `tensorrt_user.cpp` | Shared library using TensorRT |
| `test.cpp` | Test program with dlopen/dlclose |
| `Makefile` | Build system |
| `CMakeLists.txt` | CMake integration |
| `run_test.sh` | Automated test runner |
| `README.md` | Full documentation |

## Workaround

If the crash occurs, use `RTLD_NODELETE`:
```cpp
dlopen("lib.so", RTLD_LAZY | RTLD_NODELETE);
```

## Debug Commands

### Get Stack Trace
```bash
gdb ./test
(gdb) run
(gdb) bt
```

### Enable Core Dumps
```bash
ulimit -c unlimited
./test
gdb ./test core
```

### Valgrind
```bash
LD_LIBRARY_PATH=/path/to/tensorrt/lib:. valgrind ./test
```

## Environment Variables

| Variable | Description | Example |
|----------|-------------|---------|
| `TRT_LIBPATH` | TensorRT installation | `/opt/TensorRT-10.13.3.9` |
| `TRT_INCLUDE_DIR` | TensorRT headers | `/opt/TensorRT/include` |
| `TRT_LIB_DIR` | TensorRT libraries | `/opt/TensorRT/lib` |
| `LD_LIBRARY_PATH` | Runtime library path | `/opt/TensorRT/lib:.` |

## Issue Details

- **Issue**: #4617
- **Versions**: TensorRT 10.13, 10.14
- **Platform**: Linux
- **Root Cause**: Static destructor ordering
- **Fix Location**: TensorRT core library

## Contact

For questions or issues with this test, please refer to the GitHub issue or TensorRT documentation.
