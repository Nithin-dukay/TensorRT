# How to Apply the GridSample Fix

This guide explains how to apply the fix for GitHub Issue #4619 to your TensorRT installation.

## Quick Summary

**What**: Add dimension validation to GridSample ONNX importer  
**Where**: `parsers/onnx/onnxOpImporters.cpp`  
**Why**: Provide clear error messages for unsupported 5D tensors  

## Prerequisites

- TensorRT OSS source code (version 10.13.3.9 or later)
- Git
- Build tools (cmake, make, gcc/g++)
- CUDA toolkit
- TensorRT libraries

## Option 1: Apply the Patch Manually

### Step 1: Navigate to TensorRT OSS Directory
```bash
cd /path/to/TensorRT
```

### Step 2: Initialize ONNX Parser Submodule (if not already done)
```bash
git submodule update --init --recursive parsers/onnx
```

### Step 3: Edit the File
Open `parsers/onnx/onnxOpImporters.cpp` and locate the `DEFINE_BUILTIN_OP_IMPORTER(GridSample)` function (around line 5453).

### Step 4: Add Validation Checks

**After line 5462** (after the scalar check for input), add:
```cpp
ONNXTRT_CHECK_NODE((inputRank == 4),
    "TensorRT only supports 4D input tensors for GridSample (NCHW format). Input tensor has "
        << inputRank << " dimensions.",
    node, nodeIdx, ErrorCode::kUNSUPPORTED_NODE);
```

**After line 5467** (after the scalar check for grid), add:
```cpp
ONNXTRT_CHECK_NODE((gridRank == 4),
    "TensorRT only supports 4D grid tensors for GridSample. Grid tensor has " << gridRank << " dimensions.",
    node, nodeIdx, ErrorCode::kUNSUPPORTED_NODE);
```

### Step 5: Verify the Changes
```bash
cd parsers/onnx
git diff onnxOpImporters.cpp
```

You should see the diff showing the two new validation checks.

## Option 2: Apply Using Git Patch

### Step 1: Create Patch File
Save the following as `gridsample_fix.patch`:

```diff
diff --git a/onnxOpImporters.cpp b/onnxOpImporters.cpp
index 0971f5f..63a6041 100644
--- a/onnxOpImporters.cpp
+++ b/onnxOpImporters.cpp
@@ -5460,11 +5460,18 @@ DEFINE_BUILTIN_OP_IMPORTER(GridSample)
     int32_t const inputRank = input.getDimensions().nbDims;
     ONNXTRT_CHECK_NODE(
         (inputRank > 0), "The input tensor cannot be a scalar.", node, nodeIdx, ErrorCode::kUNSUPPORTED_NODE);
+    ONNXTRT_CHECK_NODE((inputRank == 4),
+        "TensorRT only supports 4D input tensors for GridSample (NCHW format). Input tensor has "
+            << inputRank << " dimensions.",
+        node, nodeIdx, ErrorCode::kUNSUPPORTED_NODE);
 
     nvinfer1::ITensor& grid = convertToTensor(inputs.at(1), ctx);
     int32_t const gridRank = grid.getDimensions().nbDims;
     ONNXTRT_CHECK_NODE(
         (gridRank > 0), "The grid tensor cannot be a scalar.", node, nodeIdx, ErrorCode::kUNSUPPORTED_NODE);
+    ONNXTRT_CHECK_NODE((gridRank == 4),
+        "TensorRT only supports 4D grid tensors for GridSample. Grid tensor has " << gridRank << " dimensions.",
+        node, nodeIdx, ErrorCode::kUNSUPPORTED_NODE);
     ONNXTRT_CHECK_NODE((gridRank == inputRank),
         "The input tensor and the grid tensor must have the same rank. Rank of grid tensor = "
             << gridRank << ", rank of input = " << inputRank << ".",
```

### Step 2: Apply the Patch
```bash
cd /path/to/TensorRT/parsers/onnx
git apply gridsample_fix.patch
```

## Building TensorRT with the Fix

### Step 1: Set Up Build Environment
```bash
cd /path/to/TensorRT
export TRT_LIBPATH=/path/to/TensorRT-10.13.3.9
```

### Step 2: Configure Build
```bash
mkdir -p build && cd build
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=`pwd`/out
```

### Step 3: Build
```bash
make -j$(nproc)
```

### Step 4: Install (Optional)
```bash
sudo make install
```

## Verifying the Fix

### Test 1: Verify 4D Tensors Still Work
Create a test ONNX model with 4D GridSample:
```python
import torch
import torch.onnx

class GridSampleModel(torch.nn.Module):
    def forward(self, input, grid):
        return torch.nn.functional.grid_sample(input, grid)

model = GridSampleModel()
input_4d = torch.randn(1, 3, 224, 224)
grid_4d = torch.randn(1, 224, 224, 2)

torch.onnx.export(model, (input_4d, grid_4d), "gridsample_4d.onnx")
```

Convert to TensorRT - should succeed:
```bash
trtexec --onnx=gridsample_4d.onnx --saveEngine=gridsample_4d.trt
```

### Test 2: Verify 5D Tensors Show Clear Error
Create a test ONNX model with 5D GridSample:
```python
import torch
import torch.onnx

class GridSampleModel5D(torch.nn.Module):
    def forward(self, input, grid):
        return torch.nn.functional.grid_sample(input, grid)

model = GridSampleModel5D()
input_5d = torch.randn(1, 1, 512, 32, 32)
grid_5d = torch.randn(1, 512, 32, 32, 3)

torch.onnx.export(model, (input_5d, grid_5d), "gridsample_5d.onnx")
```

Convert to TensorRT - should fail with clear message:
```bash
trtexec --onnx=gridsample_5d.onnx --saveEngine=gridsample_5d.trt
```

Expected error:
```
TensorRT only supports 4D input tensors for GridSample (NCHW format). Input tensor has 5 dimensions.
```

## Troubleshooting

### Issue: Patch doesn't apply cleanly
**Solution**: The line numbers may have changed. Apply the changes manually following Option 1.

### Issue: Build fails
**Solution**: Ensure you have all prerequisites installed:
- CUDA toolkit
- TensorRT libraries
- CMake 3.13+
- GCC/G++ compiler

### Issue: Can't find TensorRT libraries
**Solution**: Set the `TRT_LIBPATH` environment variable:
```bash
export TRT_LIBPATH=/path/to/TensorRT-10.13.3.9
```

## Docker Build (Recommended)

For a clean build environment, use the provided Docker container:

```bash
# Build container
./docker/build.sh --file docker/ubuntu-22.04.Dockerfile --tag tensorrt-ubuntu22.04-cuda13.0

# Launch container
./docker/launch.sh --tag tensorrt-ubuntu22.04-cuda13.0 --gpus all

# Inside container, apply patch and build
cd $TRT_OSSPATH/parsers/onnx
# Apply patch here
cd $TRT_OSSPATH
mkdir -p build && cd build
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=`pwd`/out
make -j$(nproc)
```

## Support

If you encounter issues:
1. Check the TensorRT version matches (10.13.3.9+)
2. Verify the ONNX parser submodule is initialized
3. Ensure all build dependencies are installed
4. Review the build logs for specific errors

## Additional Resources

- **TensorRT Documentation**: https://docs.nvidia.com/deeplearning/tensorrt/
- **TensorRT OSS Repository**: https://github.com/NVIDIA/TensorRT
- **Issue #4619**: https://github.com/NVIDIA/TensorRT/issues/4619

## Summary

This patch adds proper dimension validation to the GridSample ONNX importer, providing users with clear error messages when attempting to use unsupported tensor dimensions. The fix is minimal, non-breaking, and significantly improves the user experience.
