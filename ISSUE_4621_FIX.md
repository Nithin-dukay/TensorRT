# Fix for GitHub Issue #4621: trtexec CUDA Driver Version Check

## Problem Description

When running `trtexec` with CUDA driver 570 (supporting CUDA 12.8), users encountered the error:
```
Cuda failure at /_src/samples/common/common.h:1038: CUDA driver version is insufficient for CUDA runtime version
```

This error occurred even when the driver version appeared adequate. The issue was that:
1. TensorRT was built with a specific CUDA runtime version (e.g., CUDA 12.4)
2. The first CUDA API call (`cudaGetDeviceCount()`) triggered CUDA initialization
3. If there was a version mismatch, CUDA initialization failed with error code 35 (cudaErrorInsufficientDriver)
4. The error message was cryptic and didn't provide actionable guidance

## Root Cause

The `setCudaDevice()` function in `samples/common/sampleDevice.cpp` called `cudaGetDeviceCount()` immediately without checking CUDA driver/runtime version compatibility first. This caused CUDA initialization to fail before any meaningful error message could be displayed.

## Solution

Added an early CUDA driver/runtime version compatibility check in `sampleDevice.cpp` before any CUDA API calls that trigger initialization.

### Changes Made

**File: `samples/common/sampleDevice.cpp`**

1. **Added `checkCudaVersionCompatibility()` function**:
   - Calls `cudaDriverGetVersion()` to get the driver version (this doesn't trigger full CUDA initialization)
   - Compares driver version with `CUDART_VERSION` (compile-time runtime version)
   - Provides clear, actionable error messages if versions are incompatible
   - Includes:
     - Current driver version and what CUDA version it supports
     - Required runtime version
     - Two resolution options:
       - Upgrade NVIDIA driver
       - Rebuild TensorRT with matching CUDA version
     - Links to NVIDIA documentation

2. **Modified `setCudaDevice()` function**:
   - Added call to `checkCudaVersionCompatibility()` at the beginning
   - This check runs before `cudaGetDeviceCount()` and other CUDA calls

### Example Error Message

When a version mismatch is detected, users now see:

```
=== Device Information ===
Error: CUDA driver version is insufficient for CUDA runtime version.

  CUDA Driver Version:  12.0 (supports CUDA 12.0)
  CUDA Runtime Version: 12.4 (required by this build)

To resolve this issue, you have two options:
  1. Upgrade your NVIDIA driver to support CUDA 12.4 or higher
     Download from: https://www.nvidia.com/Download/index.aspx
  2. Rebuild TensorRT with CUDA 12.0 or lower to match your driver
     Use: cmake .. -DCUDA_VERSION=12.0 ...

For more information, see:
  http://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html
```

## Benefits

1. **Clear Error Messages**: Users immediately understand what's wrong
2. **Actionable Guidance**: Provides specific steps to resolve the issue
3. **Early Detection**: Catches version mismatches before CUDA initialization fails
4. **Better User Experience**: No more cryptic error codes or stack traces

## Testing

The fix should be tested with:
1. Compatible CUDA driver/runtime versions (should work normally)
2. Incompatible versions where driver < runtime (should show clear error)
3. Missing or broken CUDA drivers (should show appropriate error)

## Compatibility

This fix is backward compatible and doesn't change the behavior for systems with compatible CUDA versions. It only adds better error handling for incompatible configurations.

## Related Files

- `samples/common/sampleDevice.cpp` - Main fix location
- `samples/common/sampleDevice.h` - Interface (no changes needed)
- `samples/common/common.h` - Contains CHECK macro used for error handling
