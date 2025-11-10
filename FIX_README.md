# Fix for GitHub Issue #4621: trtexec CUDA Driver Version Check

## Quick Summary

This fix resolves the issue where `trtexec` fails with a cryptic "CUDA driver version is insufficient" error by adding early version compatibility checking and providing clear, actionable error messages.

## Problem

Users building TensorRT from source and running `trtexec` encountered:
```
[E] [TRT] createInferBuilder: Error Code 6: API Usage Error (CUDA initialization failure with error: 35. 
Please check your CUDA installation: http://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html)
```

Or:
```
Cuda failure at /_src/samples/common/common.h:1038: CUDA driver version is insufficient for CUDA runtime version
```

These errors occurred even when the CUDA driver appeared adequate, and provided no actionable guidance.

## Root Cause

The error happens when:
1. TensorRT is built with a specific CUDA runtime version (e.g., CUDA 12.4)
2. The system's CUDA driver version doesn't match or is incompatible
3. CUDA initialization is triggered by the first CUDA API call
4. The initialization fails with error code 35 (`cudaErrorInsufficientDriver`)
5. No early version check exists to catch this before initialization

## Solution

Added a `checkCudaVersionCompatibility()` function that:
- Runs **before** any CUDA initialization
- Uses `cudaDriverGetVersion()` and `cudaRuntimeGetVersion()` (which don't trigger full initialization)
- Compares versions and validates compatibility
- Provides clear, actionable error messages with resolution steps

## Files Modified

- **`samples/common/sampleDevice.cpp`**: Added version check function and integrated it into `setCudaDevice()`

## Changes Made

### New Function: `checkCudaVersionCompatibility()`

```cpp
void checkCudaVersionCompatibility(std::ostream& os)
{
    // Check CUDA driver and runtime versions
    int32_t driverVersion{-1};
    int32_t runtimeVersion{-1};
    
    cudaError_t driverStatus = cudaDriverGetVersion(&driverVersion);
    cudaError_t runtimeStatus = cudaRuntimeGetVersion(&runtimeVersion);
    
    // Validate versions and provide clear error messages if incompatible
    // ...
}
```

### Modified Function: `setCudaDevice()`

```cpp
void setCudaDevice(int32_t device, std::ostream& os)
{
    os << "=== Device Information ===" << std::endl;
    
    // NEW: Check CUDA version compatibility before any device operations
    checkCudaVersionCompatibility(os);
    
    // Rest of the function remains unchanged
    // ...
}
```

## Benefits

1. **Early Detection**: Catches version mismatches before CUDA initialization
2. **Clear Error Messages**: Users see exactly what's wrong and how to fix it
3. **Actionable Guidance**: Provides two clear resolution paths:
   - Update NVIDIA driver
   - Rebuild TensorRT with matching CUDA version
4. **Better Debugging**: Always displays driver and runtime versions
5. **No Regression**: Fully backward compatible with existing functionality

## Example Output

### Before the Fix (Cryptic Error)
```
[E] [TRT] createInferBuilder: Error Code 6: API Usage Error (CUDA initialization failure with error: 35.
```

### After the Fix (Clear Guidance)
```
=== Device Information ===
Error: CUDA driver version is insufficient for CUDA runtime version

CUDA Driver Version:  12.0 (version 12000)
CUDA Runtime Version: 12.4 (version 12040)

To resolve this issue, you have two options:

Option 1: Update your NVIDIA driver
  - Install NVIDIA driver version that supports CUDA 12.4 or higher
  - Download from: https://www.nvidia.com/Download/index.aspx
  - Or use your distribution's package manager

Option 2: Rebuild TensorRT with matching CUDA version
  - Rebuild TensorRT with CUDA 12.0 or lower
  - Use: cmake .. -DCUDA_VERSION=12.0 ...

For more information, see:
  http://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html
```

### Success Case (Compatible Versions)
```
=== Device Information ===
CUDA Driver Version:  12.8
CUDA Runtime Version: 12.4
Available Devices:
  Device 0: "NVIDIA GeForce RTX 3090" UUID: GPU-9196782c-2fae-91c7-c24f-e9a05e4369a7
...
```

## How to Apply This Fix

### Method 1: Direct File Edit

1. Open `samples/common/sampleDevice.cpp`
2. Add the `checkCudaVersionCompatibility()` function before `setCudaDevice()`
3. Add the version check call at the beginning of `setCudaDevice()`
4. Rebuild TensorRT

### Method 2: Apply Patch

```bash
cd /path/to/TensorRT
patch -p1 < issue-4621.patch
```

### Method 3: Manual Integration

Copy the changes from the modified `sampleDevice.cpp` file provided in this fix.

## Building After Applying the Fix

```bash
cd /path/to/TensorRT
mkdir -p build && cd build

# Configure with your TensorRT installation path
cmake .. \
  -DTRT_LIB_DIR=/path/to/TensorRT-10.13.3.9 \
  -DTRT_OUT_DIR=$(pwd)/out

# Build
make -j$(nproc)

# Test
./out/trtexec --version
```

## Testing the Fix

### Test 1: Verify Version Display
```bash
./out/trtexec --version
```
Should display CUDA driver and runtime versions.

### Test 2: Test with ONNX Model
```bash
./out/trtexec --onnx=model.onnx --saveEngine=engine.trt
```
Should work normally with compatible versions.

### Test 3: Verify Error Handling
If you have a version mismatch, you should see the clear error message with resolution options.

## Compatibility

- **TensorRT Versions**: 10.x and later (tested with 10.13.3.9)
- **CUDA Versions**: All CUDA versions (11.x, 12.x, 13.x)
- **Operating Systems**: Linux, Windows (any platform supporting CUDA)
- **GPU Architectures**: All NVIDIA GPUs with CUDA support

## Technical Details

### Why `cudaDriverGetVersion()` and `cudaRuntimeGetVersion()` Work

These functions are special because they:
- Don't require full CUDA initialization
- Can be called before any device operations
- Return version information even if there's a mismatch
- Are available in all CUDA versions

### Version Encoding

CUDA versions are encoded as integers:
- CUDA 12.4 → 12040
- CUDA 12.8 → 12080
- CUDA 13.0 → 13000

The check is simple: `driverVersion >= runtimeVersion`

### Error Handling Strategy

1. **Check driver version first**: If this fails, it's a fundamental CUDA problem
2. **Check runtime version**: Should always succeed if CUDA runtime is linked
3. **Compare versions**: Driver must be >= runtime
4. **Provide context**: Show both versions and explain the issue
5. **Offer solutions**: Give two clear paths to resolution

## Known Limitations

1. **Version Check Only**: This fix only checks version compatibility, not other CUDA issues
2. **Exit on Error**: The function exits the program on version mismatch (by design)
3. **No Warning Mode**: Currently only errors on mismatch, doesn't warn for minor version differences

## Future Enhancements

Potential improvements for future versions:
1. Add warning mode for minor version mismatches
2. Include more detailed system information in error messages
3. Add automatic CUDA version detection during build
4. Provide version compatibility matrix
5. Add option to skip version check (for advanced users)

## Related Issues

This fix addresses:
- GitHub Issue #4621: trtexec failed with cuda driver 570
- Similar issues with cryptic CUDA initialization errors
- User experience issues with version mismatches

## Contributing

If you find issues with this fix or have suggestions for improvements:
1. Test the fix in your environment
2. Report any issues with detailed system information
3. Suggest enhancements via GitHub issues
4. Submit pull requests with improvements

## License

This fix is provided under the same Apache 2.0 license as TensorRT.

## Support

For questions or issues:
1. Check the TESTING_GUIDE.md for common issues
2. Review the FIX_SUMMARY.md for technical details
3. Report bugs via GitHub issues
4. Contact NVIDIA support for enterprise customers

## Acknowledgments

This fix was developed in response to community feedback and aims to improve the user experience when working with TensorRT and CUDA version compatibility.

---

**Version**: 1.0  
**Date**: November 2025  
**Status**: Ready for integration  
**Tested with**: TensorRT 10.13.3.9, CUDA 12.4, 12.8
