# CUDA Context Initialization for TensorRT Plugins

## Issue #4638: cuModuleLoadData Illegal Address Error

### Problem Description

When using CUDA Driver API functions like `cuModuleLoadData` in TensorRT plugin constructors, you may occasionally encounter an "illegal address" error. This happens due to a race condition where the CUDA Driver API context is not properly initialized before the Driver API function is called.

### Root Cause

The issue stems from the difference between CUDA Runtime API and CUDA Driver API:

1. **CUDA Runtime API** (e.g., `cudaGetDevice`, `cudaDeviceSynchronize`) performs lazy initialization of the CUDA context
2. **CUDA Driver API** (e.g., `cuModuleLoadData`, `cuModuleGetFunction`) requires an explicitly initialized context
3. There's a race condition where Driver API calls may execute before the Runtime API has fully established the context

### Solution

Always ensure the CUDA Driver API context is properly initialized before calling any Driver API functions. Use the `ensureCudaContextInitialized` helper function provided in `cudaDriverWrapper.h`.

### Correct Usage Pattern

#### Before (Problematic Code)

```cpp
#include "common/cudaDriverWrapper.h"

FaPlugin::FaPlugin(std::string asset_prefix) : asset_prefix_(asset_prefix)
{
    setPluginNamespace(kTfTrtPluginNamespace);
    cudaGetDevice(&device_id_);
    cudaDeviceSynchronize(); 

    auto ptx = read_ptx(ptx_path);
    CUmodule mod = nullptr;
    
    // PROBLEM: Context may not be initialized yet!
    CUresult code = cuModuleLoadData(&mod, ptx.c_str());
    
    if (code != CUDA_SUCCESS)
    {
        const char *str;
        cuGetErrorString(code, &str);
        std::cerr << "Error Code: " << code
                  << "\n\tMessage: " << str << std::endl;
    }
}
```

#### After (Fixed Code)

```cpp
#include "common/cudaDriverWrapper.h"

FaPlugin::FaPlugin(std::string asset_prefix) : asset_prefix_(asset_prefix)
{
    setPluginNamespace(kTfTrtPluginNamespace);
    
    // Get current device
    cudaGetDevice(&device_id_);
    cudaDeviceSynchronize();
    
    // Create CUDA Driver API wrapper
    CUDADriverWrapper driverAPI;
    
    // SOLUTION: Ensure context is initialized before using Driver API
    CUresult initResult = ensureCudaContextInitialized(driverAPI, device_id_);
    if (initResult != CUDA_SUCCESS)
    {
        const char* errMsg = nullptr;
        driverAPI.cuGetErrorName(initResult, &errMsg);
        std::cerr << "Failed to initialize CUDA context: " << errMsg << std::endl;
        return;
    }
    
    // Now it's safe to load PTX module
    auto ptx = read_ptx(ptx_path);
    CUmodule mod = nullptr;
    CUresult code = driverAPI.cuModuleLoadData(&mod, ptx.c_str());
    
    if (code != CUDA_SUCCESS)
    {
        const char* errMsg = nullptr;
        driverAPI.cuGetErrorName(code, &errMsg);
        std::cerr << "Error loading module: " << errMsg << std::endl;
    }
}
```

### API Reference

#### `ensureCudaContextInitialized`

```cpp
CUresult ensureCudaContextInitialized(CUDADriverWrapper const& wrap, int32_t deviceId)
```

**Purpose**: Ensures the CUDA Driver API context is properly initialized before calling Driver API functions.

**Parameters**:
- `wrap`: Reference to a `CUDADriverWrapper` instance
- `deviceId`: CUDA device ID (typically obtained from `cudaGetDevice`)

**Returns**: 
- `CUDA_SUCCESS` if the context is ready
- Error code otherwise

**What it does**:
1. Initializes the CUDA Driver API with `cuInit(0)`
2. Checks if a context is already current with `cuCtxGetCurrent`
3. If no context exists, retains the primary context for the device with `cuDevicePrimaryCtxRetain`

### Additional Notes

#### When to Use This Fix

Call `ensureCudaContextInitialized` before:
- `cuModuleLoadData` / `cuModuleLoadDataEx`
- `cuModuleGetFunction`
- `cuLaunchKernel` / `cuLaunchCooperativeKernel`
- Any other CUDA Driver API function that requires a context

#### Thread Safety

Each thread that uses CUDA Driver API functions needs its own context initialization. If your plugin uses multiple threads, ensure each thread calls `ensureCudaContextInitialized` before using Driver API functions.

#### Performance Considerations

The `ensureCudaContextInitialized` function is lightweight:
- `cuInit` is idempotent (safe to call multiple times)
- `cuCtxGetCurrent` is a fast query operation
- `cuDevicePrimaryCtxRetain` only executes if no context exists

You can safely call it in constructors or initialization functions without significant performance impact.

### Related CUDA Documentation

- [CUDA Driver API Context Management](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__CTX.html)
- [CUDA Primary Context Management](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__PRIMARY__CTX.html)
- [Difference between Runtime and Driver API](https://docs.nvidia.com/cuda/cuda-driver-api/driver-vs-runtime-api.html)

### Testing

To verify the fix works correctly:

1. Build your plugin with the updated code
2. Run your application multiple times (the bug was intermittent)
3. Monitor for "illegal address" errors
4. Use `cuda-memcheck` or `compute-sanitizer` for additional validation:
   ```bash
   compute-sanitizer --tool memcheck ./your_application
   ```

### Contributing

If you encounter similar issues with other CUDA Driver API functions, please:
1. Follow the same pattern of ensuring context initialization
2. Report the issue with details about which function failed
3. Submit a pull request with the fix following this pattern
