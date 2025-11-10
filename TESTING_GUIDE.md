# Testing Guide for Issue #4621 Fix

## Overview

This guide explains how to test the fix for GitHub Issue #4621, which adds early CUDA driver/runtime version compatibility checking to prevent cryptic error messages.

## Prerequisites

- NVIDIA GPU with CUDA support
- NVIDIA driver installed
- CUDA toolkit installed
- CMake 3.13 or higher
- TensorRT GA release (10.13.3.9 or compatible)

## Building TensorRT with the Fix

### Step 1: Clone and Build

```bash
# Navigate to TensorRT source directory
cd /path/to/TensorRT

# Create build directory
mkdir -p build && cd build

# Configure CMake (adjust paths as needed)
cmake .. \
  -DTRT_LIB_DIR=/path/to/TensorRT-10.13.3.9 \
  -DTRT_OUT_DIR=$(pwd)/out \
  -DCUDA_VERSION=12.4

# Build
make -j$(nproc)
```

### Step 2: Verify Build

```bash
# Check that trtexec was built
ls -lh out/trtexec

# Should show the executable with recent timestamp
```

## Test Scenarios

### Test 1: Compatible CUDA Versions (Expected: Success)

**Scenario**: CUDA driver version >= CUDA runtime version

**Setup**:
- Build TensorRT with CUDA 12.4
- Run on system with CUDA driver 12.4 or higher (e.g., driver 570.x supporting CUDA 12.8)

**Test Command**:
```bash
./out/trtexec --version
```

**Expected Output**:
```
=== Device Information ===
CUDA Driver Version:  12.8
CUDA Runtime Version: 12.4
Available Devices:
  Device 0: "NVIDIA GeForce RTX 3090" UUID: GPU-...
...
TensorRT version: 10.13.3
```

**Result**: ✅ Should work normally and display version information

### Test 2: Incompatible CUDA Versions (Expected: Clear Error)

**Scenario**: CUDA driver version < CUDA runtime version

**Setup**:
- Build TensorRT with CUDA 12.4
- Run on system with CUDA driver 12.0 (if available for testing)

**Test Command**:
```bash
./out/trtexec --version
```

**Expected Output**:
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

**Result**: ✅ Should display clear error message with actionable guidance

### Test 3: Missing CUDA Driver (Expected: Clear Error)

**Scenario**: No CUDA driver installed or driver not accessible

**Setup**:
- Unload NVIDIA driver module (if testing in controlled environment)
- Or test on system without NVIDIA driver

**Test Command**:
```bash
./out/trtexec --version
```

**Expected Output**:
```
=== Device Information ===
Error: Failed to get CUDA driver version.
CUDA Error: CUDA driver version is insufficient for CUDA runtime version

This usually indicates:
  1. CUDA driver is not properly installed
  2. CUDA driver version is too old for this CUDA runtime
  3. GPU is not accessible or not present

Please check:
  - NVIDIA driver installation: run 'nvidia-smi' to verify
  - CUDA installation guide: http://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html
```

**Result**: ✅ Should display helpful error message

### Test 4: ONNX Model Conversion (Expected: Success with Compatible Versions)

**Scenario**: Full trtexec workflow with ONNX model

**Setup**:
- Have a sample ONNX model (e.g., from TensorRT samples)
- Compatible CUDA versions

**Test Command**:
```bash
./out/trtexec \
  --onnx=samples/sampleNamedDimensions/concat_layer.onnx \
  --saveEngine=test.trt
```

**Expected Output**:
```
=== Device Information ===
CUDA Driver Version:  12.8
CUDA Runtime Version: 12.4
Available Devices:
  Device 0: "NVIDIA GeForce RTX 3090" UUID: GPU-...
Selected Device: NVIDIA GeForce RTX 3090
...
TensorRT version: 10.13.3
Loading standard plugins
[TRT] [I] Building engine...
[TRT] [I] Engine built successfully
```

**Result**: ✅ Should complete successfully

### Test 5: Multiple GPU System (Expected: Success)

**Scenario**: System with multiple GPUs

**Test Command**:
```bash
# Test with default GPU (device 0)
./out/trtexec --version

# Test with specific GPU
./out/trtexec --device=1 --version
```

**Expected Output**:
```
=== Device Information ===
CUDA Driver Version:  12.8
CUDA Runtime Version: 12.4
Available Devices:
  Device 0: "NVIDIA GeForce RTX 3090" UUID: GPU-...
  Device 1: "NVIDIA GeForce RTX 3090" UUID: GPU-...
Selected Device: NVIDIA GeForce RTX 3090
Selected Device ID: 1
...
```

**Result**: ✅ Should work with any valid device ID

## Verification Checklist

- [ ] Build completes without errors
- [ ] trtexec executable is created
- [ ] Version check displays driver and runtime versions
- [ ] Compatible versions proceed normally
- [ ] Incompatible versions show clear error message
- [ ] Error message includes both resolution options
- [ ] Error message includes correct version numbers
- [ ] ONNX model conversion works with compatible versions
- [ ] Multiple GPU systems work correctly

## Debugging Tips

### Check CUDA Driver Version

```bash
nvidia-smi
# Look for "CUDA Version: X.Y" in the output
```

### Check CUDA Runtime Version

```bash
nvcc --version
# Shows the CUDA toolkit version installed
```

### Check TensorRT Build Configuration

```bash
# In the build directory
cat CMakeCache.txt | grep CUDA_VERSION
```

### Enable Verbose Logging

```bash
./out/trtexec --verbose --version
```

## Common Issues and Solutions

### Issue: "Cannot find any available devices (GPUs)!"

**Cause**: No NVIDIA GPU detected or driver not loaded

**Solution**:
1. Check if GPU is present: `lspci | grep -i nvidia`
2. Check if driver is loaded: `lsmod | grep nvidia`
3. Verify with nvidia-smi: `nvidia-smi`

### Issue: Build fails with CUDA errors

**Cause**: CUDA toolkit not properly installed or configured

**Solution**:
1. Verify CUDA installation: `which nvcc`
2. Check CUDA path: `echo $CUDA_HOME`
3. Reinstall CUDA toolkit if necessary

### Issue: Version mismatch even with correct driver

**Cause**: Multiple CUDA versions installed, wrong one being used

**Solution**:
1. Check which CUDA is being used: `which nvcc`
2. Verify runtime version: `nvcc --version`
3. Rebuild with specific CUDA version: `cmake .. -DCUDA_VERSION=X.Y`

## Reporting Issues

If you encounter problems with this fix, please report:

1. **System Information**:
   - OS version: `uname -a`
   - NVIDIA driver version: `nvidia-smi`
   - CUDA toolkit version: `nvcc --version`

2. **Build Information**:
   - CMake version: `cmake --version`
   - Build command used
   - CMake configuration output

3. **Error Output**:
   - Complete error message
   - Output of `./out/trtexec --version`
   - Any relevant log files

4. **Steps to Reproduce**:
   - Exact commands used
   - Expected vs actual behavior

## Success Criteria

The fix is working correctly if:

1. ✅ Version information is displayed before device enumeration
2. ✅ Incompatible versions are caught early with clear error messages
3. ✅ Error messages provide actionable guidance
4. ✅ Compatible versions proceed without issues
5. ✅ No regression in existing functionality
6. ✅ Error messages are user-friendly and informative

## Additional Testing

For comprehensive testing, consider:

1. **Different CUDA Versions**: Test with CUDA 11.x, 12.x, 13.x
2. **Different GPU Architectures**: Test on various NVIDIA GPUs (Pascal, Volta, Turing, Ampere, Ada, Hopper)
3. **Different Operating Systems**: Test on Ubuntu, CentOS, Windows
4. **Container Environments**: Test in Docker containers with different base images
5. **CI/CD Integration**: Verify the fix works in automated build systems

## Conclusion

This fix significantly improves the user experience by:
- Detecting CUDA version mismatches early
- Providing clear, actionable error messages
- Guiding users to the correct resolution
- Maintaining backward compatibility

The testing should confirm that all scenarios work as expected and users receive helpful guidance when issues occur.
