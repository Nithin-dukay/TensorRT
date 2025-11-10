# Test Scenarios for Issue #4621 Fix

## Overview
This document outlines test scenarios to verify the CUDA driver/runtime version compatibility check fix.

## Test Scenario 1: Compatible Versions (Normal Operation)
**Setup:**
- CUDA Driver Version: 12.8 (e.g., driver 570.133.07)
- CUDA Runtime Version: 12.4 (built with CUDA 12.4)

**Expected Result:**
- `trtexec` runs normally
- No error messages about version incompatibility
- Device information is displayed correctly
- ONNX models can be converted to TensorRT engines

**Command:**
```bash
./trtexec --onnx=model.onnx --saveEngine=output.trt
```

## Test Scenario 2: Incompatible Versions (Driver < Runtime)
**Setup:**
- CUDA Driver Version: 12.0 (older driver)
- CUDA Runtime Version: 12.4 (built with CUDA 12.4)

**Expected Result:**
- `trtexec` exits gracefully with clear error message
- Error message shows:
  - Current driver version (12.0)
  - Required runtime version (12.4)
  - Two resolution options with specific commands
  - Links to documentation

**Expected Output:**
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

## Test Scenario 3: Missing or Broken CUDA Driver
**Setup:**
- No CUDA driver installed or driver is corrupted
- CUDA Runtime Version: 12.4

**Expected Result:**
- `trtexec` exits gracefully with error message
- Error message indicates driver query failure
- Provides link to CUDA installation guide

**Expected Output:**
```
=== Device Information ===
Error: Failed to query CUDA driver version.
CUDA Error: [error message from CUDA]
Please ensure NVIDIA drivers are properly installed.
Installation guide: http://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html
```

## Test Scenario 4: Version Check with --version Flag
**Setup:**
- Any CUDA driver/runtime configuration

**Expected Result:**
- Version information is displayed
- If incompatible, error message appears before version info

**Command:**
```bash
./trtexec --version
```

## Test Scenario 5: Multiple GPU System
**Setup:**
- System with multiple GPUs
- Compatible CUDA versions

**Expected Result:**
- Version check passes
- All GPUs are listed correctly
- Selected GPU is used for inference

**Command:**
```bash
./trtexec --device=1 --onnx=model.onnx --saveEngine=output.trt
```

## Verification Checklist

### Before Fix
- [ ] Cryptic error: "CUDA driver version is insufficient for CUDA runtime version"
- [ ] Error occurs at line 1038 in common.h
- [ ] No clear guidance on how to resolve
- [ ] Stack trace or CUDA error code 35

### After Fix
- [ ] Clear, human-readable error message
- [ ] Specific version numbers displayed
- [ ] Two resolution options provided
- [ ] Links to documentation included
- [ ] Error occurs before CUDA initialization
- [ ] Compatible versions work without issues

## Manual Testing Steps

1. **Build TensorRT with the fix:**
   ```bash
   cd /path/to/TensorRT
   mkdir -p build && cd build
   cmake .. -DTRT_LIB_DIR=/path/to/TensorRT-10.x.x -DCUDA_VERSION=12.4
   make -j$(nproc)
   ```

2. **Test with compatible versions:**
   ```bash
   ./build/trtexec --onnx=samples/sampleNamedDimensions/concat_layer.onnx --saveEngine=test.trt
   ```

3. **Simulate incompatible versions (if possible):**
   - Use a system with older CUDA driver
   - Or build with newer CUDA runtime than driver supports

4. **Verify error messages:**
   - Check that error messages are clear and actionable
   - Verify version numbers are displayed correctly
   - Confirm links are valid

## Automated Testing (Future Enhancement)

Consider adding unit tests for the `checkCudaVersionCompatibility()` function:

```cpp
// Mock test cases
TEST(CudaVersionCheck, CompatibleVersions) {
    // Test when driver >= runtime
}

TEST(CudaVersionCheck, IncompatibleVersions) {
    // Test when driver < runtime
}

TEST(CudaVersionCheck, DriverQueryFailure) {
    // Test when cudaDriverGetVersion fails
}
```

## Notes

- The fix is in `samples/common/sampleDevice.cpp`
- The check runs before any CUDA initialization
- The fix is backward compatible
- No changes needed to existing code that uses `setCudaDevice()`
