# Fix for GitHub Issue #4638: cuModuleLoadData Illegal Address Error

## Problem Analysis

### Root Cause
The `cuModuleLoadData` function from CUDA Driver API occasionally fails with `CUDA_ERROR_ILLEGAL_ADDRESS` (error code 700) when called in TensorRT plugin constructors. This happens because:

1. **Missing CUDA Driver API Initialization**: The CUDA Driver API (`cuModuleLoadData`, `cuModuleGetFunction`, etc.) requires explicit initialization via `cuInit(0)` before use.

2. **No Active CUDA Context**: The CUDA Driver API functions require an active CUDA context on the calling thread. When a plugin constructor is called, there may not be a valid CUDA context associated with the current thread.

3. **Race Condition**: In multi-threaded environments or when multiple plugins are instantiated simultaneously, the context may not be properly established before `cuModuleLoadData` is called.

### Why It Works "Most of the Time"
- If TensorRT or other CUDA Runtime API calls have been made before the plugin constructor, a primary context is implicitly created
- The CUDA Runtime API automatically initializes the driver and creates contexts
- However, this is not guaranteed, especially during early initialization or in certain execution paths

## Solution

The fix involves ensuring proper CUDA Driver API initialization and context availability before calling `cuModuleLoadData`. There are two approaches:

### Approach 1: Initialize CUDA Driver API (Recommended)
Add `cuInit(0)` call before using any CUDA Driver API functions. This is the standard practice when using the CUDA Driver API.

### Approach 2: Ensure CUDA Context via Runtime API
Use CUDA Runtime API calls (like `cudaFree(0)`) to force primary context creation before calling Driver API functions.

## Implementation

### Option 1: Modify CUDADriverWrapper Constructor (Recommended)

Add CUDA Driver API initialization in the `CUDADriverWrapper` constructor:

```cpp
// In plugin/common/cudaDriverWrapper.cpp

CUDADriverWrapper::CUDADriverWrapper()
{
    // Initialize CUDA Driver API - MUST be called before any other driver API functions
    CUresult initResult = cuInit(0);
    if (initResult != CUDA_SUCCESS)
    {
        const char* errStr = nullptr;
        // Note: cuGetErrorString might not work if cuInit failed, so handle carefully
        fprintf(stderr, "CUDA Driver API initialization failed with error code: %d\n", initResult);
        PLUGIN_ASSERT(false && "Failed to initialize CUDA Driver API");
    }

    handle = dllOpen(CUDA_LIB_NAME);
    PLUGIN_ASSERT(handle != nullptr);

    auto load_sym = [](void* handle, char const* name) {
        void* ret = dllGetSym(handle, name);
        PLUGIN_ASSERT(ret != nullptr);
        return ret;
    };

    // Load cuInit symbol first
    *(void**) (&_cuInit) = load_sym(handle, "cuInit");
    *(void**) (&_cuGetErrorName) = load_sym(handle, "cuGetErrorName");
    // ... rest of the symbols
}
```

### Option 2: Add Context Initialization Helper Function

Create a helper function to ensure CUDA context is available:

```cpp
// In plugin/common/cudaDriverWrapper.h

namespace nvinfer1
{

// Helper function to ensure CUDA Driver API is initialized and context is available
inline CUresult ensureCudaContext()
{
    static std::once_flag initFlag;
    static CUresult initResult = CUDA_SUCCESS;
    
    std::call_once(initFlag, []() {
        // Initialize CUDA Driver API
        initResult = cuInit(0);
        if (initResult != CUDA_SUCCESS)
        {
            return;
        }
        
        // Ensure a context exists on the current thread
        CUcontext ctx = nullptr;
        CUresult ctxResult = cuCtxGetCurrent(&ctx);
        
        if (ctxResult == CUDA_SUCCESS && ctx == nullptr)
        {
            // No context exists, create one using CUDA Runtime API
            // This is safer than creating a driver API context directly
            cudaFree(0); // Forces primary context creation
        }
    });
    
    return initResult;
}

} // namespace nvinfer1
```

### Option 3: Fix in Plugin Constructor (User-Level Fix)

For users experiencing this issue, modify the plugin constructor:

```cpp
FaPlugin::FaPlugin(std::string asset_prefix) : asset_prefix_(asset_prefix)
{
    setPluginNamespace(kTfTrtPluginNamespace);
    
    // Get device and ensure CUDA is initialized
    cudaGetDevice(&device_id_);
    
    // CRITICAL FIX: Initialize CUDA Driver API before using cuModuleLoadData
    CUresult initResult = cuInit(0);
    if (initResult != CUDA_SUCCESS)
    {
        const char* errStr = nullptr;
        cuGetErrorString(initResult, &errStr);
        std::cerr << "Failed to initialize CUDA Driver API: " << errStr << std::endl;
        throw std::runtime_error("CUDA Driver API initialization failed");
    }
    
    // Ensure a CUDA context exists on this thread
    // Option A: Use CUDA Runtime API to force context creation
    cudaFree(0);
    
    // Option B: Or check and create context using Driver API
    CUcontext currentCtx = nullptr;
    cuCtxGetCurrent(&currentCtx);
    if (currentCtx == nullptr)
    {
        // Force primary context creation via runtime API
        cudaFree(0);
    }
    
    // Now safe to call cuModuleLoadData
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
        throw std::runtime_error("Failed to load CUDA module");
    }
}
```

## Best Practices

1. **Always call `cuInit(0)` before using CUDA Driver API functions**
2. **Ensure a CUDA context exists** before calling context-dependent functions like `cuModuleLoadData`
3. **Use `cudaFree(0)` to force primary context creation** when mixing Runtime and Driver APIs
4. **Add proper error handling** for all CUDA API calls
5. **Consider thread safety** when initializing CUDA in multi-threaded environments

## Testing

After applying the fix, verify:
1. The plugin loads successfully on first attempt
2. No intermittent failures occur
3. The fix works across different GPU architectures
4. Multi-threaded scenarios work correctly

## References

- [CUDA Driver API Documentation](https://docs.nvidia.com/cuda/cuda-driver-api/index.html)
- [CUDA Context Management](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__CTX.html)
- [cuInit Documentation](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__INITIALIZE.html)
- [Primary Context Management](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__PRIMARY__CTX.html)
