# Fix for GitHub Issue #4638: cuModuleLoadData Illegal Address Error

## Problem Description

In TensorRT plugin constructors, `cuModuleLoadData` occasionally fails with an "illegal address" error. This is an intermittent issue that occurs when loading CUDA modules using the CUDA Driver API.

## Root Cause

The issue stems from improper CUDA context initialization when using the CUDA Driver API. The CUDA Driver API requires:

1. **Explicit initialization** via `cuInit(0)` before any other Driver API calls
2. **A valid CUDA context** must be active on the current thread when calling `cuModuleLoadData`

Simply calling CUDA Runtime API functions like `cudaGetDevice()` and `cudaDeviceSynchronize()` does not guarantee that a CUDA Driver API context is properly initialized and active.

## Solution

The fix involves three main changes:

### 1. Enhanced CUDADriverWrapper with Context Management Functions

**File: `plugin/common/cudaDriverWrapper.h`**
- Added `cuInit()` - Initializes the CUDA Driver API
- Added `cuCtxGetCurrent()` - Gets the current CUDA context
- Added `cuDevicePrimaryCtxRetain()` - Retains the primary context for a device

**File: `plugin/common/cudaDriverWrapper.cpp`**
- Loaded the new function symbols from the CUDA driver library
- Implemented wrapper methods for the new functions

### 2. Context Initialization in Module Loading

**File: `plugin/bertQKVToContextPlugin/fused_multihead_attention/fused_multihead_attention.h`**

Modified the `loadXMMAKernels()` method to:
1. Initialize the CUDA Driver API once using `cuInit(0)`
2. Check if a CUDA context exists using `cuCtxGetCurrent()`
3. If no context exists, create/retain the primary context for the current device using `cuDevicePrimaryCtxRetain()`

This ensures that before any call to `cuModuleLoadData()`, the CUDA Driver API is properly initialized and a valid context is active.

## Technical Details

### Why This Fix Works

1. **cuInit(0)**: Initializes the CUDA Driver API. This must be called before any other Driver API functions. The static boolean ensures it's only called once per process.

2. **Context Check**: `cuCtxGetCurrent()` checks if a context is already active. If the Runtime API has already created a context, we don't need to do anything.

3. **Primary Context**: If no context exists, `cuDevicePrimaryCtxRetain()` creates and activates the primary context for the current device. This is the same context that the CUDA Runtime API would use, ensuring compatibility.

### Thread Safety

The fix uses a static boolean with proper initialization checks. In multi-threaded scenarios:
- The first thread to call `loadXMMAKernels()` will initialize the Driver API
- Subsequent calls will skip initialization
- Each thread will check and ensure it has a valid context

### Compatibility

This fix is compatible with:
- Existing code that uses CUDA Runtime API
- Code that already has a CUDA context initialized
- Multi-GPU scenarios (context is per-device)

## Code Changes Summary

### cudaDriverWrapper.h
```cpp
// Added public methods:
CUresult cuInit(uint32_t flags) const;
CUresult cuCtxGetCurrent(CUcontext* pctx) const;
CUresult cuDevicePrimaryCtxRetain(CUcontext* pctx, CUdevice dev) const;

// Added private function pointers:
CUresult (*_cuInit)(uint32_t);
CUresult (*_cuCtxGetCurrent)(CUcontext*);
CUresult (*_cuDevicePrimaryCtxRetain)(CUcontext*, CUdevice);
```

### cudaDriverWrapper.cpp
```cpp
// In constructor, load symbols:
*(void**) (&_cuInit) = load_sym(handle, "cuInit");
*(void**) (&_cuCtxGetCurrent) = load_sym(handle, "cuCtxGetCurrent");
*(void**) (&_cuDevicePrimaryCtxRetain) = load_sym(handle, "cuDevicePrimaryCtxRetain");

// Implement wrapper methods:
CUresult CUDADriverWrapper::cuInit(uint32_t flags) const { ... }
CUresult CUDADriverWrapper::cuCtxGetCurrent(CUcontext* pctx) const { ... }
CUresult CUDADriverWrapper::cuDevicePrimaryCtxRetain(CUcontext* pctx, CUdevice dev) const { ... }
```

### fused_multihead_attention.h
```cpp
void loadXMMAKernels(uint32_t smVersion)
{
    // Initialize CUDA Driver API once
    static bool cudaInitialized = false;
    if (!cudaInitialized)
    {
        cuErrCheck(mDriver.cuInit(0), mDriver);
        cudaInitialized = true;
    }

    // Ensure valid CUDA context exists
    CUcontext currentCtx = nullptr;
    CUresult ctxResult = mDriver.cuCtxGetCurrent(&currentCtx);
    if (ctxResult == CUDA_SUCCESS && currentCtx == nullptr)
    {
        int32_t deviceID{0};
        cudaGetDevice(&deviceID);
        CUcontext primaryCtx = nullptr;
        cuErrCheck(mDriver.cuDevicePrimaryCtxRetain(&primaryCtx, deviceID), mDriver);
    }
    
    // ... rest of the function
}
```

## Testing

To verify this fix:
1. Build the TensorRT OSS project with the changes
2. Run applications that use the affected plugins multiple times
3. The "illegal address" error should no longer occur intermittently
4. Verify that plugins load correctly in both single and multi-threaded scenarios

## References

- CUDA Driver API Documentation: https://docs.nvidia.com/cuda/cuda-driver-api/
- CUDA Context Management: https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__CTX.html
- TensorRT Plugin Development Guide: https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/
