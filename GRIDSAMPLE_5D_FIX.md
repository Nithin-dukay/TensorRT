# Fix for GitHub Issue #4619: GridSample 5D Tensor Support

## Issue Summary

**Problem**: Converting ONNX models with 5D GridSample operations to TensorRT fails with a cryptic error:
```
INetworkDefinition::addGridsample: Error Code 3: API Usage Error
```

**Root Cause**: TensorRT's `IGridSampleLayer` only supports 4D tensors, but the ONNX parser didn't validate this constraint before attempting to create the layer.

## Solution Implemented

### Code Changes

**File**: `parsers/onnx/onnxOpImporters.cpp`

Added validation check at line ~5474 (after existing rank checks):

```cpp
// TensorRT's IGridSampleLayer only supports 4D tensors
ONNXTRT_CHECK_NODE((inputRank == 4),
    "TensorRT only supports 4D input tensors for GridSample. Input tensor has rank "
        << inputRank << ". Consider reshaping 5D tensors (N, C, D, H, W) to 4D by "
        << "merging batch and channel dimensions or processing slices separately.",
    node, nodeIdx, ErrorCode::kUNSUPPORTED_NODE);
```

### What This Fix Does

1. **Early Detection**: Catches unsupported tensor dimensions before calling TensorRT API
2. **Clear Error Message**: Provides actionable guidance instead of cryptic API error
3. **Workaround Suggestions**: Suggests practical solutions for users

## Error Messages

### Before Fix
```
[TensorRT] ERROR: INetworkDefinition::addGridsample: Error Code 3: API Usage Error
```

### After Fix
```
[ONNX Parser] ERROR: TensorRT only supports 4D input tensors for GridSample. 
Input tensor has rank 5. Consider reshaping 5D tensors (N, C, D, H, W) to 4D 
by merging batch and channel dimensions or processing slices separately.
```

## Workarounds for 5D GridSample

Since TensorRT only supports 4D GridSample, users with 5D tensors have several options:

### Option 1: Reshape to 4D by Merging Dimensions

```python
import torch

# Original 5D tensors
img = torch.ones((1, 1, 512, 32, 32))  # (N, C, D, H, W)
grid = torch.ones((1, 512, 32, 32, 3))  # (N, D, H, W, 3)

# Reshape to 4D by merging batch and channel
N, C, D, H, W = img.shape
img_4d = img.view(N * C * D, 1, H, W)  # (N*C*D, 1, H, W)

# Adjust grid accordingly
grid_4d = grid.view(N * D, H, W, 3)  # (N*D, H, W, 3)

# Now use 4D GridSample
result_4d = torch.nn.functional.grid_sample(img_4d, grid_4d)

# Reshape back to 5D if needed
result = result_4d.view(N, C, D, H, W)
```

### Option 2: Process Depth Slices Separately

```python
import torch

# Original 5D tensors
img = torch.ones((1, 1, 512, 32, 32))  # (N, C, D, H, W)
grid = torch.ones((1, 512, 32, 32, 3))  # (N, D, H, W, 3)

# Process each depth slice
results = []
for d in range(img.shape[2]):
    img_slice = img[:, :, d, :, :]  # (N, C, H, W)
    grid_slice = grid[:, d, :, :, :]  # (N, H, W, 3)
    
    # Use 2D grid (last 2 coordinates)
    grid_2d = grid_slice[:, :, :, :2]  # (N, H, W, 2)
    
    result_slice = torch.nn.functional.grid_sample(img_slice, grid_2d)
    results.append(result_slice)

# Stack results back to 5D
result = torch.stack(results, dim=2)
```

### Option 3: Custom TensorRT Plugin

For performance-critical applications, implement a custom TensorRT plugin that supports 5D GridSample:

```cpp
// Custom plugin implementation (pseudocode)
class GridSample5DPlugin : public IPluginV2DynamicExt {
    // Implement 5D grid sampling logic
    // This requires CUDA kernel implementation
};
```

### Option 4: Decompose GridSample into Supported Operations

Implement GridSample using other TensorRT operations:
- Use `ISliceLayer` for coordinate extraction
- Use `IGatherLayer` for sampling
- Use `IElementWiseLayer` for interpolation

## Testing

### Test Case 1: 5D Input (Should Fail with Clear Message)

```python
import torch

# Create 5D GridSample model
img = torch.ones((1, 1, 512, 32, 32), dtype=torch.float32)
grid = torch.ones((1, 512, 32, 32, 3), dtype=torch.float32)

# Export to ONNX
torch.onnx.export(
    lambda x, g: torch.nn.functional.grid_sample(x, g),
    (img, grid),
    "gridsample_5d.onnx",
    opset_version=16
)

# Attempt to convert to TensorRT
# Expected: Clear error message about 4D requirement
```

### Test Case 2: 4D Input (Should Work)

```python
import torch

# Create 4D GridSample model
img = torch.ones((1, 1, 32, 32), dtype=torch.float32)
grid = torch.ones((1, 32, 32, 2), dtype=torch.float32)

# Export to ONNX
torch.onnx.export(
    lambda x, g: torch.nn.functional.grid_sample(x, g),
    (img, grid),
    "gridsample_4d.onnx",
    opset_version=16
)

# Convert to TensorRT
# Expected: Success
```

## Technical Details

### TensorRT API Constraint

From `include/NvInfer.h` (line 6031):
```cpp
//! \\class IGridSampleLayer
//!
//! \\brief A GridSample layer in a network definition.
//!
//! This layer uses an input tensor and a grid tensor to produce an interpolated output tensor.
//! The input and grid tensors must be shape tensors of rank 4.
```

### ONNX Specification

The ONNX GridSample operator supports N-dimensional inputs (including 5D), but TensorRT's implementation is limited to 4D for performance and hardware optimization reasons.

### Supported Configurations

| Input Rank | Grid Rank | TensorRT Support | Status |
|------------|-----------|------------------|--------|
| 4D         | 4D        | ✅ Yes           | Supported |
| 5D         | 5D        | ❌ No            | Use workarounds |
| 3D         | 3D        | ❌ No            | Use workarounds |

## Impact

- **Users**: Get clear, actionable error messages instead of cryptic API errors
- **Developers**: Can quickly identify and resolve the issue
- **Documentation**: Already states "Input must be 4D" in `docs/operators.md`

## Related Files

- `parsers/onnx/onnxOpImporters.cpp` - Main fix location
- `parsers/onnx/docs/operators.md` - Documentation (already accurate)
- `include/NvInfer.h` - TensorRT API definition

## References

- GitHub Issue: #4619
- TensorRT Version: 10.6.0.26+
- ONNX Operator: GridSample (opset 16+)
- PyTorch Function: `torch.nn.functional.grid_sample()`

## Building and Testing

To build TensorRT with this fix:

```bash
cd /path/to/TensorRT
git submodule update --init --recursive
mkdir -p build && cd build
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=`pwd`/out
make -j$(nproc)
```

The fix will be included in the ONNX parser library (`libnvonnxparser.so`).
