# Fix for GitHub Issue #4638: cuModuleLoadData Illegal Address Error

## Problem Description
In TensorRT plugin constructors, `cuModuleLoadData` occasionally fails with an "illegal address" error. This is an intermittent issue that occurs when the CUDA Driver API is not properly initialized before attempting to load CUDA modules.

## Root Cause
The CUDA Driver API requires explicit initialization via `cuInit()` and an active CUDA context before calling functions like `cuModuleLoadData`. The original code was using CUDA Runtime API functions (`cudaGetDevice`, `cudaDeviceSynchronize`) but did not initialize the CUDA Driver API or ensure a valid context existed.

## Solution
The fix involves three main changes:

### 1. Extended CUDADriverWrapper with Context Management Functions
**Files Modified:** 
- `plugin/common/cudaDriverWrapper.h`
- `plugin/common/cudaDriverWrapper.cpp`

**Changes:**
- Added `cuInit()` - Initializes the CUDA Driver API
- Added `cuCtxGetCurrent()` - Gets the current CUDA context
- Added `cuDevicePrimaryCtxRetain()` - Retains the primary context for a device

These functions are now available through the `CUDADriverWrapper` class, which already wraps other CUDA Driver API functions.

### 2. Initialize CUDA Context Before Module Loading
**File Modified:** 
- `plugin/bertQKVToContextPlugin/fused_multihead_attention/fused_multihead_attention.h`

**Changes:**
In the `loadXMMAKernels()` method, added initialization code that:
1. Calls `cuInit(0)` to initialize the CUDA Driver API (done once using `std::call_once`)
2. Checks if a CUDA context exists using `cuCtxGetCurrent()`
3. If no context exists, retains the primary context for the current device using `cuDevicePrimaryCtxRetain()`

This ensures that before any call to `cuModuleLoadData`, the CUDA Driver API is properly initialized and a valid context is active.

## Technical Details

### Why This Fix Works
1. **Proper Initialization**: `cuInit()` must be called before any other CUDA Driver API function. This was missing in the original code.

2. **Context Requirement**: CUDA Driver API functions operate on contexts. Without an active context, operations like `cuModuleLoadData` can fail with "illegal address" or other cryptic errors.

3. **Primary Context**: Using `cuDevicePrimaryCtxRetain()` ensures we have a valid context that's compatible with both CUDA Runtime API (which the rest of the code uses) and CUDA Driver API.

4. **Thread Safety**: Using `std::call_once` ensures the initialization happens exactly once, even in multi-threaded environments where multiple plugins might be initialized concurrently.

### Why the Error Was Intermittent
The error was intermittent because:
- Sometimes the CUDA Runtime API would have already initialized a context (through other CUDA operations)
- In those cases, `cuModuleLoadData` would work fine
- When the plugin constructor was called before any other CUDA operations, no context existed, causing the failure

## Testing Recommendations
1. Build the project with the changes
2. Test plugin initialization in various scenarios:
   - Cold start (no prior CUDA operations)
   - After other CUDA operations have been performed
   - Multi-threaded plugin initialization
   - Multiple GPU scenarios

## Compatibility
This fix is backward compatible and follows NVIDIA's recommended practices for mixing CUDA Runtime and Driver APIs. The primary context obtained via `cuDevicePrimaryCtxRetain()` is the same context used by the CUDA Runtime API, ensuring seamless interoperability.

## References
- CUDA Driver API Documentation: https://docs.nvidia.com/cuda/cuda-driver-api/
- CUDA Context Management: https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__CTX.html
- Primary Context Management: https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__PRIMARY__CTX.html
