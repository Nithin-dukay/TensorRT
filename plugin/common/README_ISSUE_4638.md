# Fix for Issue #4638: cuModuleLoadData Illegal Address Error

## Quick Start

If you're experiencing intermittent "illegal address" errors when using `cuModuleLoadData` in your TensorRT plugin, follow these steps:

### 1. Include the Required Header
```cpp
#include "common/cudaDriverWrapper.h"
```

### 2. Initialize Context Before Loading PTX
```cpp
// Get device ID
int32_t deviceId;
cudaGetDevice(&deviceId);
cudaDeviceSynchronize();

// Create Driver API wrapper
CUDADriverWrapper driverAPI;

// CRITICAL: Initialize context
CUresult result = ensureCudaContextInitialized(driverAPI, deviceId);
if (result != CUDA_SUCCESS)
{
    // Handle error
    const char* errMsg = nullptr;
    driverAPI.cuGetErrorName(result, &errMsg);
    std::cerr << "Context init failed: " << errMsg << std::endl;
    return;
}

// Now safe to load PTX
CUmodule module = nullptr;
result = driverAPI.cuModuleLoadData(&module, ptxData.c_str());
```

## Documentation Files

- **CUDA_CONTEXT_INITIALIZATION.md** - Detailed explanation of the issue and solution
- **EXAMPLE_PLUGIN_WITH_PTX.cpp** - Complete working example
- **ISSUE_4638_FIX_SUMMARY.md** - Technical summary of the fix

## What Changed

### New Functions in CUDADriverWrapper
- `cuInit()` - Initialize CUDA Driver API
- `cuCtxGetCurrent()` - Query current context
- `cuDevicePrimaryCtxRetain()` - Retain primary context

### New Helper Function
- `ensureCudaContextInitialized()` - One-call solution to ensure context is ready

## Why This Fix Works

The CUDA Driver API requires an explicitly initialized context. The CUDA Runtime API (used by most TensorRT code) performs lazy initialization, creating a race condition. This fix ensures the context is ready before any Driver API calls.

## Need Help?

1. Read `CUDA_CONTEXT_INITIALIZATION.md` for detailed explanation
2. Check `EXAMPLE_PLUGIN_WITH_PTX.cpp` for working code
3. Review `ISSUE_4638_FIX_SUMMARY.md` for technical details

## Testing Your Fix

```bash
# Build your plugin
mkdir build && cd build
cmake .. -DTRT_LIB_DIR=/path/to/tensorrt
make -j$(nproc)

# Test with CUDA sanitizer
compute-sanitizer --tool memcheck ./your_test

# Stress test (run multiple times)
for i in {1..100}; do ./your_test; done
```

## Questions?

Refer to the comprehensive documentation in this directory or consult the CUDA Driver API documentation at:
https://docs.nvidia.com/cuda/cuda-driver-api/
