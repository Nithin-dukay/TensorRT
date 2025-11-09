# Fix for GitHub Issue #4618: GridSample 5D Input Validation

## Issue Summary

**Problem**: Users attempting to convert ONNX models with 5D GridSample inputs to TensorRT encounter a cryptic error:
```
addGridsample: Error Code 3: API Usage Error
```

**Root Cause**: 
- ONNX GridSample operator supports inputs of rank r+2 (4D for 2D spatial, 5D for 3D volumetric)
- TensorRT's `IGridSampleLayer` only supports 4D tensors (N, C, H, W)
- The ONNX parser didn't validate tensor rank before calling TensorRT API

## Solution Implemented

### Code Changes

**File**: `parsers/onnx/onnxOpImporters.cpp`  
**Function**: `DEFINE_BUILTIN_OP_IMPORTER(GridSample)` (around line 5453)

Added validation to check that input tensors are 4D before creating the GridSample layer:

```cpp
// TensorRT only supports 4D input for GridSample (N, C, H, W)
// ONNX spec allows rank r+2, but TensorRT IGridSampleLayer is limited to rank 4
ONNXTRT_CHECK_NODE((inputRank == 4),
    "TensorRT only supports 4D input for GridSample operator (N, C, H, W). Input tensor has rank "
        << inputRank << ". The ONNX GridSample operator supports 5D inputs for volumetric data, "
        << "but TensorRT does not. Consider reshaping the input or using alternative approaches.",
    node, nodeIdx, ErrorCode::kUNSUPPORTED_NODE);
```

### Error Message Improvements

**Before (cryptic)**:
```
addGridsample: Error Code 3: API Usage Error
```

**After (clear and actionable)**:
```
TensorRT only supports 4D input for GridSample operator (N, C, H, W). 
Input tensor has rank 5. The ONNX GridSample operator supports 5D inputs 
for volumetric data, but TensorRT does not. Consider reshaping the input 
or using alternative approaches.
```

## Technical Details

### ONNX GridSample Specification
According to ONNX specification (opset 16+):
- Supports inputs of rank r+2
- 4D: (N, C, H, W) for 2D spatial data
- 5D: (N, C, D, H, W) for 3D volumetric data
- Grid shape: (N, D1_out, D2_out, ..., Dr_out, r)

### TensorRT Limitation
From `include/NvInfer.h` documentation:
```cpp
//! The input and grid tensors must be shape tensors of rank 4.
```

TensorRT's `IGridSampleLayer` is designed for 2D spatial transformations only.

## Workarounds for Users

If you need 5D GridSample functionality, consider these approaches:

### 1. Reshape to 4D
Reshape the 5D tensor to 4D, apply GridSample, then reshape back:

```python
# Original: (N, C, D, H, W)
# Option A: Merge batch and depth
reshaped = input.reshape(N*D, C, H, W)
result = grid_sample(reshaped, grid_4d)
output = result.reshape(N, C, D, H_out, W_out)

# Option B: Merge channel and depth
reshaped = input.reshape(N, C*D, H, W)
result = grid_sample(reshaped, grid_4d)
output = result.reshape(N, C, D, H_out, W_out)
```

### 2. Loop Over Depth Dimension
Process each depth slice separately:

```python
outputs = []
for d in range(D):
    slice_4d = input[:, :, d, :, :]  # (N, C, H, W)
    grid_4d = grid[:, d, :, :, :]     # (N, H, W, 2)
    output_slice = grid_sample(slice_4d, grid_4d)
    outputs.append(output_slice)
output = torch.stack(outputs, dim=2)  # (N, C, D, H_out, W_out)
```

### 3. Custom TensorRT Plugin
Implement a custom plugin that supports 5D GridSample:
- See TensorRT plugin documentation
- Reference: `plugin/` directory in TensorRT-OSS

### 4. Use Alternative Runtime
If TensorRT is not strictly required:
- PyTorch: Native support for 5D grid_sample
- ONNX Runtime: Full ONNX GridSample support

## Testing

### Test Case 1: 5D Input (Should Fail with Clear Error)
```python
import torch

# From issue #4618
img = torch.ones((1, 1, 512, 32, 32), dtype=torch.float32)
grid = torch.ones((1, 512, 32, 32, 3), dtype=torch.float32)
result = torch.nn.functional.grid_sample(img, grid)

# Export to ONNX
torch.onnx.export(model, (img, grid), "gridsample_5d.onnx")

# Convert to TensorRT -> Should show clear error message
```

### Test Case 2: 4D Input (Should Succeed)
```python
import torch

# 4D tensors (supported)
img = torch.ones((1, 1, 32, 32), dtype=torch.float32)
grid = torch.ones((1, 32, 32, 2), dtype=torch.float32)
result = torch.nn.functional.grid_sample(img, grid)

# Export to ONNX
torch.onnx.export(model, (img, grid), "gridsample_4d.onnx")

# Convert to TensorRT -> Should succeed
```

## Impact

### Benefits
1. **Clear Error Messages**: Users immediately understand the limitation
2. **Actionable Guidance**: Error message suggests workarounds
3. **Early Detection**: Fails during ONNX parsing, not deep in TensorRT
4. **Better Developer Experience**: Reduces debugging time

### Compatibility
- **No Breaking Changes**: Only adds validation, doesn't change behavior for valid inputs
- **Backward Compatible**: 4D inputs continue to work as before
- **Standards Compliant**: Aligns with TensorRT API documentation

## References

- **Issue**: GitHub Issue #4618
- **ONNX Spec**: [GridSample Operator](https://github.com/onnx/onnx/blob/main/docs/Operators.md#GridSample)
- **TensorRT API**: `include/NvInfer.h` - `IGridSampleLayer` class
- **Parser Code**: `parsers/onnx/onnxOpImporters.cpp`
- **Documentation**: `parsers/onnx/docs/operators.md`

## Build Instructions

To build TensorRT-OSS with this fix:

```bash
cd /path/to/TensorRT
git submodule update --init --recursive

# Build (requires TensorRT GA release)
mkdir -p build && cd build
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=`pwd`/out
make -j$(nproc)
```

## Verification

After building, the fix can be verified by:

1. Creating an ONNX model with 5D GridSample
2. Attempting to parse it with the updated parser
3. Confirming the clear error message appears
4. Verifying 4D GridSample models still work correctly
