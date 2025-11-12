# CUDA Context Best Practices for TensorRT Plugins

## Overview

When developing TensorRT plugins that use CUDA Driver API functions (like `cuModuleLoadData`, `cuModuleGetFunction`, etc.), it's critical to ensure proper CUDA initialization and context availability to avoid errors like `CUDA_ERROR_ILLEGAL_ADDRESS`.

## The Problem

The CUDA Driver API requires:
1. **Initialization**: `cuInit(0)` must be called before any other driver API functions
2. **Active Context**: A CUDA context must be active on the calling thread

Without these, functions like `cuModuleLoadData` will fail intermittently with errors such as:
- `CUDA_ERROR_ILLEGAL_ADDRESS` (error 700)
- `CUDA_ERROR_NOT_INITIALIZED` (error 3)
- `CUDA_ERROR_INVALID_CONTEXT` (error 201)

## The Solution

### Automatic Initialization (Recommended)

The `CUDADriverWrapper` class now automatically handles CUDA Driver API initialization in its constructor. Simply use the wrapper class:

```cpp
#include "common/cudaDriverWrapper.h"

class MyPlugin : public IPluginV2
{
private:
    nvinfer1::CUDADriverWrapper mDriver;
    CUmodule mModule;
    
public:
    MyPlugin()
    {
        // CUDADriverWrapper constructor automatically calls cuInit(0)
        // No additional initialization needed!
        
        // Load your CUDA module
        unsigned char* cubin = /* your cubin data */;
        CUmodule hmod = nullptr;
        cuErrCheck(mDriver.cuModuleLoadData(&hmod, cubin), mDriver);
        mModule = hmod;
    }
};
```

### Manual Context Ensuring (When Needed)

If you need to ensure a CUDA context exists before loading modules, use the `ensureCudaContext()` helper:

```cpp
#include "common/cudaDriverWrapper.h"

class MyPlugin : public IPluginV2
{
public:
    MyPlugin()
    {
        // Ensure CUDA context is available
        cudaError_t err = nvinfer1::ensureCudaContext();
        if (err != cudaSuccess)
        {
            throw std::runtime_error("Failed to ensure CUDA context");
        }
        
        // Now safe to use Driver API functions
        nvinfer1::CUDADriverWrapper driver;
        // ... use driver API
    }
};
```

### Legacy Code Migration

If you have existing code that directly calls `cuModuleLoadData`, update it as follows:

**Before (Problematic):**
```cpp
FaPlugin::FaPlugin(std::string asset_prefix) : asset_prefix_(asset_prefix)
{
    setPluginNamespace(kTfTrtPluginNamespace);
    cudaGetDevice(&device_id_);
    cudaDeviceSynchronize(); 

    auto ptx = read_ptx(ptx_path);
    CUmodule mod = nullptr;
    CUresult code = cuModuleLoadData(&mod, ptx.c_str());  // May fail!
    
    if (code != CUDA_SUCCESS)
    {
        // Error handling
    }
}
```

**After (Fixed):**
```cpp
FaPlugin::FaPlugin(std::string asset_prefix) : asset_prefix_(asset_prefix)
{
    setPluginNamespace(kTfTrtPluginNamespace);
    cudaGetDevice(&device_id_);
    
    // Option 1: Use CUDADriverWrapper (Recommended)
    nvinfer1::CUDADriverWrapper driver;
    auto ptx = read_ptx(ptx_path);
    CUmodule mod = nullptr;
    cuErrCheck(driver.cuModuleLoadData(&mod, ptx.c_str()), driver);
    
    // Option 2: Manual initialization (if not using wrapper)
    // CUresult initResult = cuInit(0);
    // if (initResult != CUDA_SUCCESS) { /* handle error */ }
    // cudaFree(0);  // Ensure context exists
    // CUresult code = cuModuleLoadData(&mod, ptx.c_str());
}
```

## Common Patterns

### Pattern 1: Plugin with CUDA Module Loading

```cpp
#include "common/cudaDriverWrapper.h"

class MyCustomPlugin : public nvinfer1::IPluginV2DynamicExt
{
private:
    nvinfer1::CUDADriverWrapper mDriver;
    CUmodule mModule{nullptr};
    CUfunction mKernel{nullptr};
    
public:
    MyCustomPlugin()
    {
        // Driver API is automatically initialized by CUDADriverWrapper
        loadCudaModule();
    }
    
    void loadCudaModule()
    {
        // Load module from embedded cubin
        extern unsigned char my_kernel_cubin[];
        cuErrCheck(mDriver.cuModuleLoadData(&mModule, my_kernel_cubin), mDriver);
        
        // Get kernel function
        cuErrCheck(mDriver.cuModuleGetFunction(&mKernel, mModule, "myKernelName"), mDriver);
    }
    
    ~MyCustomPlugin()
    {
        if (mModule != nullptr)
        {
            mDriver.cuModuleUnload(mModule);
        }
    }
};
```

### Pattern 2: Lazy Module Loading

```cpp
class MyLazyPlugin : public nvinfer1::IPluginV2DynamicExt
{
private:
    nvinfer1::CUDADriverWrapper mDriver;
    CUmodule mModule{nullptr};
    std::once_flag mInitFlag;
    
    void ensureModuleLoaded()
    {
        std::call_once(mInitFlag, [this]() {
            // Ensure context (usually not needed if using CUDADriverWrapper)
            nvinfer1::ensureCudaContext();
            
            // Load module
            extern unsigned char my_kernel_cubin[];
            cuErrCheck(mDriver.cuModuleLoadData(&mModule, my_kernel_cubin), mDriver);
        });
    }
    
public:
    int32_t enqueue(...) override
    {
        ensureModuleLoaded();
        // Use mModule...
        return 0;
    }
};
```

### Pattern 3: Multi-GPU Support

```cpp
class MultiGPUPlugin : public nvinfer1::IPluginV2DynamicExt
{
private:
    // One driver wrapper per device
    std::unordered_map<int, nvinfer1::CUDADriverWrapper> mDrivers;
    std::unordered_map<int, CUmodule> mModules;
    
    void loadModuleForDevice(int deviceId)
    {
        int currentDevice;
        cudaGetDevice(&currentDevice);
        
        if (currentDevice != deviceId)
        {
            cudaSetDevice(deviceId);
        }
        
        // Ensure context for this device
        nvinfer1::ensureCudaContext();
        
        // Create driver wrapper for this device
        auto& driver = mDrivers[deviceId];
        
        // Load module
        extern unsigned char my_kernel_cubin[];
        CUmodule module;
        cuErrCheck(driver.cuModuleLoadData(&module, my_kernel_cubin), driver);
        mModules[deviceId] = module;
        
        if (currentDevice != deviceId)
        {
            cudaSetDevice(currentDevice);
        }
    }
};
```

## Debugging Tips

### Check if CUDA Driver API is Initialized

```cpp
CUcontext ctx;
CUresult result = cuCtxGetCurrent(&ctx);
if (result == CUDA_ERROR_NOT_INITIALIZED)
{
    std::cerr << "CUDA Driver API not initialized!" << std::endl;
}
else if (result == CUDA_SUCCESS && ctx == nullptr)
{
    std::cerr << "No CUDA context on current thread!" << std::endl;
}
```

### Verify Context Before Module Loading

```cpp
void safeModuleLoad(CUDADriverWrapper& driver, CUmodule* module, const void* image)
{
    // Ensure context exists
    cudaError_t err = nvinfer1::ensureCudaContext();
    if (err != cudaSuccess)
    {
        throw std::runtime_error("Failed to ensure CUDA context");
    }
    
    // Now load module
    cuErrCheck(driver.cuModuleLoadData(module, image), driver);
}
```

## Performance Considerations

1. **Initialization Overhead**: `cuInit(0)` is called once per `CUDADriverWrapper` instance. Consider using a singleton pattern if you have many plugin instances.

2. **Context Creation**: `cudaFree(0)` is lightweight but not free. Call it only when necessary.

3. **Module Caching**: Cache loaded modules per device to avoid reloading:

```cpp
static std::unordered_map<int, CUmodule> s_moduleCache;
static std::mutex s_cacheMutex;

CUmodule getOrLoadModule(CUDADriverWrapper& driver, const void* cubin)
{
    int device;
    cudaGetDevice(&device);
    
    std::lock_guard<std::mutex> lock(s_cacheMutex);
    auto it = s_moduleCache.find(device);
    if (it != s_moduleCache.end())
    {
        return it->second;
    }
    
    CUmodule module;
    cuErrCheck(driver.cuModuleLoadData(&module, cubin), driver);
    s_moduleCache[device] = module;
    return module;
}
```

## Summary

✅ **DO:**
- Use `CUDADriverWrapper` for all CUDA Driver API operations
- Call `ensureCudaContext()` if you need to guarantee context availability
- Handle errors from all CUDA API calls
- Cache modules per device when possible

❌ **DON'T:**
- Call `cuModuleLoadData` without ensuring CUDA is initialized
- Assume a context exists on the current thread
- Ignore return codes from CUDA API functions
- Load the same module multiple times unnecessarily

## References

- [CUDA Driver API Documentation](https://docs.nvidia.com/cuda/cuda-driver-api/)
- [CUDA Context Management](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__CTX.html)
- [TensorRT Plugin API](https://docs.nvidia.com/deeplearning/tensorrt/api/)
