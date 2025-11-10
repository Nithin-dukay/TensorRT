# Fix for GitHub Issue #4621: trtexec CUDA Driver Version Check

## Quick Summary

This fix resolves the issue where `trtexec` fails with a cryptic error message when there's a CUDA driver/runtime version mismatch. The fix adds an early version compatibility check with clear, actionable error messages.

## What Was Fixed

**Problem**: 
```
Cuda failure at /_src/samples/common/common.h:1038: CUDA driver version is insufficient for CUDA runtime version
```

**Solution**: Added early CUDA version compatibility check in `samples/common/sampleDevice.cpp` that provides clear error messages and resolution steps.

## Files Changed

- `samples/common/sampleDevice.cpp` - Added `checkCudaVersionCompatibility()` function and call it in `setCudaDevice()`

## How to Apply This Fix

### Option 1: Apply the Patch File

```bash
cd /path/to/TensorRT
git apply issue_4621.patch
```

### Option 2: Manual Application

1. Open `samples/common/sampleDevice.cpp`
2. Add the `checkCudaVersionCompatibility()` function after the `getUuidString()` function
3. Add a call to `checkCudaVersionCompatibility(os)` at the beginning of `setCudaDevice()` function, right after the "=== Device Information ===" line

See `ISSUE_4621_FIX.md` for detailed code changes.

## Building After Applying the Fix

```bash
cd /path/to/TensorRT
mkdir -p build && cd build
cmake .. -DTRT_LIB_DIR=/path/to/TensorRT-10.x.x -DCUDA_VERSION=12.4
make -j$(nproc)
```

## Testing the Fix

### Test 1: Compatible Versions (Should Work)
```bash
./build/trtexec --onnx=samples/sampleNamedDimensions/concat_layer.onnx --saveEngine=test.trt
```

Expected: Normal operation, engine created successfully

### Test 2: Incompatible Versions (Should Show Clear Error)
If you have a system where CUDA driver version < CUDA runtime version:

```bash
./build/trtexec --onnx=model.onnx --saveEngine=test.trt
```

Expected: Clear error message with version information and resolution steps

## Example Error Message (After Fix)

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

## Documentation Files

- **FIX_README.md** (this file) - Quick start guide
- **ISSUE_4621_FIX.md** - Detailed technical documentation
- **SOLUTION_SUMMARY.md** - Comprehensive solution overview
- **TEST_SCENARIOS.md** - Test scenarios and verification steps
- **issue_4621.patch** - Git patch file for easy application

## Compatibility

- ✅ Backward compatible
- ✅ No API changes
- ✅ No behavior changes for compatible versions
- ✅ Works with all TensorRT samples and trtexec

## Benefits

1. **Clear Error Messages**: Users immediately understand what's wrong
2. **Actionable Guidance**: Specific steps to resolve the issue
3. **Early Detection**: Catches version mismatches before CUDA initialization fails
4. **Better User Experience**: No more cryptic error codes

## Support

For questions or issues related to this fix:
1. Check the detailed documentation in `ISSUE_4621_FIX.md`
2. Review test scenarios in `TEST_SCENARIOS.md`
3. Refer to the comprehensive summary in `SOLUTION_SUMMARY.md`

## Contributing

If you encounter any issues with this fix or have suggestions for improvements, please:
1. Test the scenarios in `TEST_SCENARIOS.md`
2. Document your findings
3. Submit feedback through the appropriate channels

## Version Information

- **Fix Version**: 1.0
- **TensorRT Version**: 10.10+ (compatible with all versions)
- **Date**: November 2025
- **Issue**: GitHub #4621

## License

This fix follows the same license as TensorRT (Apache 2.0).

---

**Note**: This fix is designed to improve error handling and user experience. It does not change the fundamental CUDA version compatibility requirements - you still need a CUDA driver that supports the CUDA runtime version used to build TensorRT.
