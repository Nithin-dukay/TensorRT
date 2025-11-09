# Testing Guide for Issue #4621 Fix

## Overview

This guide explains how to test the fix for GitHub Issue #4621 that addresses CUDA driver/runtime version mismatch errors.

## Prerequisites

- NVIDIA GPU with CUDA support
- NVIDIA driver installed (any version)
- CUDA toolkit installed
- TensorRT source code with the applied fixes

## Building TensorRT with the Fix

1. **Clone and prepare the repository:**
   ```bash
   git clone -b main https://github.com/nvidia/TensorRT TensorRT
   cd TensorRT
   git submodule update --init --recursive
   ```

2. **Apply the fixes** (if not already in the repository):
   - Modified files:
     - `samples/common/common.h`
     - `samples/common/sampleDevice.cpp`

3. **Build TensorRT:**
   ```bash
   mkdir -p build && cd build
   cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=`pwd`/out
   make -j$(nproc)
   ```

## Test Scenarios

### Test 1: Driver Newer Than Runtime (Issue #4621 Scenario)

**Setup:**
- NVIDIA Driver 570 (supports CUDA 12.8)
- Build TensorRT with CUDA 12.4

**Expected Output:**
```
=== Device Information ===
INFO: CUDA Driver version (12.8) is newer than Runtime version (12.4). This is typically fine due to forward compatibility.

Available Devices:
  Device 0: "NVIDIA GeForce RTX 3090" UUID: GPU-...
  ...
```

**Test Command:**
```bash
./build/out/trtexec --onnx=./samples/sampleNamedDimensions/concat_layer.onnx --saveEngine=test.trt
```

**Expected Result:** ✅ Should work without errors, showing the INFO message about forward compatibility.

---

### Test 2: Driver Older Than Runtime (Problematic)

**Setup:**
- NVIDIA Driver 520 (supports CUDA 11.8)
- Build TensorRT with CUDA 12.4

**Expected Output:**
```
=== Device Information ===
WARNING: CUDA Driver/Runtime Version Mismatch Detected!
  CUDA Driver Version:  11.8
  CUDA Runtime Version: 12.4

The CUDA driver version is older than the CUDA runtime version used to build this application.
This may cause initialization failures.

Recommended actions:
  1. Update your NVIDIA driver to version supporting CUDA 12.4 or higher
  2. Or rebuild TensorRT with CUDA 11.8 toolkit to match your driver
  3. Visit: http://docs.nvidia.com/cuda/cuda-installation-guide-linux/

[Followed by detailed error if initialization fails]
```

**Test Command:**
```bash
./build/out/trtexec --onnx=./samples/sampleNamedDimensions/concat_layer.onnx --saveEngine=test.trt
```

**Expected Result:** ⚠️ Should show warning and likely fail with detailed error message.

---

### Test 3: Matching Versions (Ideal)

**Setup:**
- NVIDIA Driver 535 (supports CUDA 12.4)
- Build TensorRT with CUDA 12.4

**Expected Output:**
```
=== Device Information ===
Available Devices:
  Device 0: "NVIDIA GeForce RTX 3090" UUID: GPU-...
  ...
```

**Test Command:**
```bash
./build/out/trtexec --onnx=./samples/sampleNamedDimensions/concat_layer.onnx --saveEngine=test.trt
```

**Expected Result:** ✅ Should work perfectly without any version warnings.

---

### Test 4: Version Query

**Test Command:**
```bash
./build/out/trtexec --version
```

**Expected Behavior:**
- Should display TensorRT version
- Should show CUDA version compatibility info if there's a mismatch
- Should not crash with "CUDA driver version is insufficient" error

---

## Verification Checklist

- [ ] Test with driver newer than runtime (forward compatibility)
- [ ] Test with driver older than runtime (backward incompatibility)
- [ ] Test with matching driver and runtime versions
- [ ] Verify error messages are clear and actionable
- [ ] Verify INFO message appears for forward-compatible scenarios
- [ ] Verify WARNING message appears for potentially problematic scenarios
- [ ] Verify detailed diagnostics appear when CUDA initialization fails
- [ ] Test with multiple ONNX models to ensure fix doesn't break functionality

## Checking Your CUDA Versions

### Check Driver Version:
```bash
nvidia-smi
```
Look for "CUDA Version: X.Y" in the output.

### Check Runtime Version (after building):
```bash
nvcc --version
```
Or check the CUDA toolkit installation directory.

### Programmatic Check:
```bash
# Create a simple test program
cat > check_cuda_version.cu << 'EOF'
#include <cuda_runtime.h>
#include <iostream>

int main() {
    int driverVersion = 0, runtimeVersion = 0;
    cudaDriverGetVersion(&driverVersion);
    cudaRuntimeGetVersion(&runtimeVersion);
    
    std::cout << "CUDA Driver Version:  " << driverVersion / 1000 << "." 
              << (driverVersion % 1000) / 10 << std::endl;
    std::cout << "CUDA Runtime Version: " << runtimeVersion / 1000 << "." 
              << (runtimeVersion % 1000) / 10 << std::endl;
    
    return 0;
}
EOF

nvcc check_cuda_version.cu -o check_cuda_version
./check_cuda_version
```

## Common Issues and Solutions

### Issue: "command not found: trtexec"
**Solution:** Make sure you're running from the correct directory and the build completed successfully.

### Issue: Still getting "CUDA driver version is insufficient"
**Solution:** 
1. Check if the fix was properly applied to the source files
2. Rebuild TensorRT completely (clean build)
3. Verify you're running the newly built trtexec, not an old version

### Issue: No version warning appears
**Solution:** This is expected if your driver and runtime versions match exactly.

## Automated Testing Script

```bash
#!/bin/bash
# test_cuda_versions.sh

echo "=== CUDA Version Compatibility Test ==="
echo ""

# Check driver version
echo "Checking NVIDIA Driver..."
nvidia-smi --query-gpu=driver_version,cuda_version --format=csv,noheader

# Check runtime version
echo ""
echo "Checking CUDA Runtime..."
nvcc --version | grep "release"

# Test trtexec
echo ""
echo "Testing trtexec..."
./build/out/trtexec --version

echo ""
echo "Test completed!"
```

## Expected Improvements

### Before Fix:
```
Cuda failure at /_src/samples/common/common.h:1038: CUDA driver version is insufficient for CUDA runtime version
```
- Cryptic error message
- No version information
- No guidance on how to fix
- Fails even when driver is newer (forward compatible)

### After Fix:
```
INFO: CUDA Driver version (12.8) is newer than Runtime version (12.4). 
This is typically fine due to forward compatibility.
```
- Clear version information
- Explains the situation
- Provides actionable guidance
- Distinguishes between problematic and benign mismatches

## Reporting Results

When reporting test results, please include:
1. NVIDIA driver version (from `nvidia-smi`)
2. CUDA toolkit version used for building
3. GPU model
4. Operating system
5. Complete output from trtexec
6. Whether the test passed or failed

## Additional Resources

- [CUDA Compatibility Guide](https://docs.nvidia.com/deploy/cuda-compatibility/)
- [TensorRT Installation Guide](https://docs.nvidia.com/deeplearning/tensorrt/install-guide/)
- [NVIDIA Driver Downloads](https://www.nvidia.com/download/index.aspx)
