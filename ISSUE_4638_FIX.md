# Fix for GitHub Issue #4638: cuModuleLoadData Illegal Address Error

## Problem Description

In TensorRT plugin constructors, `cuModuleLoadData` occasionally fails with `CUDA_ERROR_ILLEGAL_ADDRESS` (error code 700). This is a race condition that occurs when:

1. The CUDA Driver API is not properly initialized before calling `cuModuleLoadData`
2. No valid CUDA context exists for the current thread/device
3. Multiple plugin instances are created concurrently

## Root Cause

The CUDA Driver API (functions starting with `cu*`) requires explicit initialization via `cuInit()` and a valid CUDA context, unlike the CUDA Runtime API (functions starting with `cuda*`) which auto-initializes. The issue code was:

```cpp
FaPlugin::FaPlugin(std::string asset_prefix) : asset_prefix_(asset_prefix)
{
    setPluginNamespace(kTfTrtPluginNamespace);
    cudaGetDevice(&device_id_);        // Runtime API
    cudaDeviceSynchronize();           // Runtime API
    
    auto ptx = read_ptx(ptx_path);
    CUmodule mod = nullptr;
    CUresult code = cuModuleLoadData(&mod, ptx.c_str());  // Driver API - FAILS!
}
```

The problem: `cudaGetDevice()` and `cudaDeviceSynchronize()` are Runtime API calls that don't guarantee the Driver API is initialized or that a Driver API context exists.

## Solution

The fix involves three steps:

### 1. Initialize CUDA Driver API
Call `cuInit(0)` before any Driver API calls.

### 2. Ensure CUDA Context Exists
Establish a primary context for the device using `cuDevicePrimaryCtxRetain()` or ensure one exists via `cuCtxGetCurrent()`.

### 3. Handle Errors Properly
Check for context existence and create/retain as needed.

## Implementation

### Option A: Simple Fix (Recommended for most cases)

Add initialization before `cuModuleLoadData`:

```cpp
FaPlugin::FaPlugin(std::string asset_prefix) : asset_prefix_(asset_prefix)
{
    setPluginNamespace(kTfTrtPluginNamespace);
    
    // Get device using Runtime API
    cudaGetDevice(&device_id_);
    cudaDeviceSynchronize();
    
    // Initialize CUDA Driver API (safe to call multiple times)
    CUresult initResult = cuInit(0);
    if (initResult != CUDA_SUCCESS)
    {
        const char* errStr;
        cuGetErrorString(initResult, &errStr);
        std::cerr << "cuInit failed: " << errStr << std::endl;
        return;
    }
    
    // Ensure a CUDA context exists for the current device
    // This is critical for cuModuleLoadData to work
    CUcontext currentContext;
    CUresult ctxResult = cuCtxGetCurrent(&currentContext);
    if (ctxResult != CUDA_SUCCESS || currentContext == nullptr)
    {
        // No context exists, establish the primary context
        CUdevice cuDevice;
        cuDeviceGet(&cuDevice, device_id_);
        CUcontext primaryContext;
        cuDevicePrimaryCtxRetain(&primaryContext, cuDevice);
        cuCtxSetCurrent(primaryContext);
    }
    
    // Now safe to load PTX module
    auto ptx = read_ptx(ptx_path);
    CUmodule mod = nullptr;
    CUresult code = cuModuleLoadData(&mod, ptx.c_str());
    
    if (code != CUDA_SUCCESS)
    {
        const char *str;
        cuGetErrorString(code, &str);
        std::cerr << "Error Code: " << code
                  << "\n\tMessage: " << str
                  << "\n\tAt " << __FILE__ << ":" << __LINE__ << std::endl;
    }
}
```

### Option B: Using Runtime API to Establish Context (Simpler)

The simplest approach is to make a Runtime API call that forces context creation:

```cpp
FaPlugin::FaPlugin(std::string asset_prefix) : asset_prefix_(asset_prefix)
{
    setPluginNamespace(kTfTrtPluginNamespace);
    
    // Get device
    cudaGetDevice(&device_id_);
    
    // Force CUDA context creation by making a Runtime API call
    // This establishes the primary context for the device
    cudaFree(0);  // This is a common idiom to force context creation
    
    // Initialize CUDA Driver API
    cuInit(0);
    
    // Now safe to load PTX module
    auto ptx = read_ptx(ptx_path);
    CUmodule mod = nullptr;
    CUresult code = cuModuleLoadData(&mod, ptx.c_str());
    
    if (code != CUDA_SUCCESS)
    {
        const char *str;
        cuGetErrorString(code, &str);
        std::cerr << "Error Code: " << code
                  << "\n\tMessage: " << str
                  << "\n\tAt " << __FILE__ << ":" << __LINE__ << std::endl;
    }
}
```

### Option C: Enhanced CUDADriverWrapper (Best for Framework Integration)

For a more robust solution integrated into the TensorRT plugin framework, enhance the `CUDADriverWrapper` class.

## Files Modified

The following files should be modified to implement the framework-level fix:

1. `plugin/common/cudaDriverWrapper.h` - Add context management functions
2. `plugin/common/cudaDriverWrapper.cpp` - Implement context management
3. Plugin constructor files - Use the new helper functions

## Testing

After applying the fix:

1. **Single Instance Test**: Create a single plugin instance and verify `cuModuleLoadData` succeeds
2. **Concurrent Test**: Create multiple plugin instances concurrently (e.g., 10-100 instances in parallel threads)
3. **Stress Test**: Repeatedly create and destroy plugin instances in a loop
4. **Multi-GPU Test**: If applicable, test on systems with multiple GPUs

## Additional Notes

### Why cudaDeviceSynchronize() Wasn't Enough

`cudaDeviceSynchronize()` only synchronizes Runtime API operations. It doesn't:
- Initialize the Driver API
- Guarantee a Driver API context exists
- Make the context current for Driver API calls

### Thread Safety

If plugins are created from multiple threads:
- Each thread needs its own context OR
- Use `cuCtxPushCurrent()`/`cuCtxPopCurrent()` to manage context stack OR
- Ensure context is created on the thread that will use it

### Performance Considerations

- `cuInit(0)` is safe to call multiple times (it's idempotent)
- Context creation has overhead but is typically done once per device
- Consider lazy initialization if plugin creation is performance-critical

## References

- [CUDA Driver API Documentation](https://docs.nvidia.com/cuda/cuda-driver-api/index.html)
- [CUDA Context Management](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__CTX.html)
- [Mixing Runtime and Driver APIs](https://docs.nvidia.com/cuda/cuda-driver-api/driver-vs-runtime-api.html)
