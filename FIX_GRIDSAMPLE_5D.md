# Fix for GitHub Issue #4618: GridSample 5D Input Validation

## Issue Summary

**Issue**: Convert ONNX to TensorRT failure with 5D GridSample operation  
**Error**: `addGridsample: Error Code 3: API Usage Error`  
**Environment**: TensorRT 10.6+, Windows 11, CUDA 12.8, cuDNN 9  

### Problem Description

When users attempted to convert ONNX models containing 5D GridSample operations to TensorRT, they encountered a cryptic error message during engine building:

```
addGridsample: Error Code 3: API Usage Error
```

This occurred because:
1. TensorRT's `IGridSampleLayer` API only supports 4D tensors
2. The ONNX parser didn't validate tensor dimensions before calling the TensorRT API
3. The error occurred late in the pipeline with no helpful guidance

### User's Code Example

```python
import torch

data = torch.ones((1, 1, 512, 32, 32), dtype=torch.float32)  # 5D tensor
grid = torch.ones((1, 512, 32, 32, 3), dtype=torch.float32)  # 5D tensor
res = torch.nn.functional.grid_sample(data, grid)
```

## Solution

### Changes Made

#### 1. Added Input Validation in ONNX Parser

**File**: `parsers/onnx/onnxOpImporters.cpp`  
**Function**: `DEFINE_BUILTIN_OP_IMPORTER(GridSample)`

Added validation check to ensure input tensors are 4D before calling TensorRT API:

```cpp
// TensorRT only supports 4D tensors for GridSample
ONNXTRT_CHECK_NODE((inputRank == 4),
    "TensorRT only supports 4D input tensors for GridSample. Input tensor has rank " << inputRank
        << ". For 5D tensors, consider reshaping to 4D by merging batch and depth dimensions, "
        << "processing in a loop, or using alternative interpolation methods.",
    node, nodeIdx, ErrorCode::kUNSUPPORTED_NODE);
```

**Benefits**:
- Error caught during ONNX parsing (earlier in pipeline)
- Clear error message explaining the limitation
- Provides actual tensor rank
- Suggests workarounds

#### 2. Updated Documentation

**File**: `parsers/onnx/docs/operators.md`

**Before**:
```
| GridSample | Y | FP32, FP16 | Input must be 4D input.
```

**After**:
```
| GridSample | Y | FP32, FP16 | Input and grid tensors must be 4D (NCHW format). 5D tensors are not supported.
```

### Behavior Comparison

| Aspect | Before Fix | After Fix |
|--------|-----------|-----------|
| **Error Timing** | During TensorRT engine building | During ONNX parsing |
| **Error Message** | "addGridsample: Error Code 3: API Usage Error" | "TensorRT only supports 4D input tensors for GridSample. Input tensor has rank 5..." |
| **Clarity** | ❌ Cryptic | ✅ Clear and actionable |
| **Guidance** | ❌ None | ✅ Suggests workarounds |
| **Debug Time** | ❌ High | ✅ Low |

## Workarounds for 5D GridSample

Since TensorRT's GridSample only supports 4D tensors, users with 5D data have several options:

### Option 1: Reshape to 4D (Recommended)

Merge batch and depth dimensions, process, then reshape back:

```python
import torch

# Original 5D tensors
B, C, D, H, W = 1, 1, 512, 32, 32
data = torch.ones((B, C, D, H, W), dtype=torch.float32)
grid = torch.ones((B, D, H, W, 3), dtype=torch.float32)

# Reshape to 4D
data_4d = data.reshape(B * D, C, H, W)  # Shape: (512, 1, 32, 32)
# Adjust grid to 4D format (B*D, H, W, 2) - note: 3D grid needs special handling
grid_4d = grid[..., :2].reshape(B * D, H, W, 2)  # Use only x,y coordinates

# Apply GridSample
result_4d = torch.nn.functional.grid_sample(data_4d, grid_4d, align_corners=False)

# Reshape back to 5D
result = result_4d.reshape(B, C, D, H, W)
```

**Pros**: 
- Single operation, efficient
- Works well when depth dimension can be treated independently

**Cons**: 
- May not work for all 5D use cases
- Grid coordinates need adjustment

### Option 2: Loop Over Depth Dimension

Process each depth slice separately:

```python
import torch

B, C, D, H, W = 1, 1, 512, 32, 32
data = torch.ones((B, C, D, H, W), dtype=torch.float32)
grid = torch.ones((B, D, H, W, 2), dtype=torch.float32)

results = []
for d in range(D):
    # Extract 2D slice
    slice_2d = data[:, :, d, :, :]  # Shape: (B, C, H, W)
    grid_2d = grid[:, d, :, :, :]   # Shape: (B, H, W, 2)
    
    # Apply GridSample
    result_slice = torch.nn.functional.grid_sample(slice_2d, grid_2d, align_corners=False)
    results.append(result_slice)

# Stack results
result = torch.stack(results, dim=2)  # Shape: (B, C, D, H, W)
```

**Pros**: 
- More flexible for complex grid patterns
- Easier to understand and debug

**Cons**: 
- Multiple operations (slower)
- Higher memory usage

### Option 3: Custom TensorRT Plugin

Implement a custom plugin that natively supports 5D GridSample:

```cpp
// Custom plugin implementation
class GridSample5DPlugin : public nvinfer1::IPluginV3 {
    // Implement 5D grid sampling logic
    // ...
};
```

**Pros**: 
- Native 5D support
- Optimal performance

**Cons**: 
- Requires C++ implementation
- More complex to maintain

### Option 4: Alternative Interpolation

Use other TensorRT layers to approximate grid sampling:

- Resize layers
- Slice and concatenate operations
- Deconvolution layers

**Pros**: 
- Uses standard TensorRT layers

**Cons**: 
- May not exactly match GridSample behavior
- More complex network

## Technical Details

### TensorRT API Limitation

From `include/NvInfer.h`:

```cpp
//! \\class IGridSampleLayer
//!
//! \\brief A GridSample layer in a network definition.
//!
//! This layer uses an input tensor and a grid tensor to produce an interpolated output tensor.
//! The input and grid tensors must be shape tensors of rank 4.
```

### ONNX Specification

The ONNX GridSample operator supports N-dimensional tensors, but TensorRT's implementation is restricted to 4D for performance and implementation reasons.

### Error Code

- **kUNSUPPORTED_NODE**: Appropriate error code for unsupported tensor dimensions
- Indicates the operation exists but this specific configuration is not supported

## Testing

### Test Script

Run the provided test script to see the fix in action:

```bash
python3 test_gridsample_fix.py
```

### Building TensorRT with the Fix

```bash
cd /path/to/TensorRT
git submodule update --init --recursive
mkdir -p build && cd build
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=`pwd`/out
make -j$(nproc)
```

### Verification

1. **With 5D input**: Should produce clear error message during ONNX parsing
2. **With 4D input**: Should work normally without any changes

## Files Modified

1. **parsers/onnx/onnxOpImporters.cpp**
   - Added input rank validation
   - Added helpful error message with workarounds
   - Location: `DEFINE_BUILTIN_OP_IMPORTER(GridSample)` function

2. **parsers/onnx/docs/operators.md**
   - Updated GridSample documentation
   - Explicitly stated 4D requirement
   - Clarified 5D tensors are not supported

## Impact

- **Breaking Change**: No - 4D inputs continue to work as before
- **API Change**: No - only validation added
- **Performance Impact**: Negligible - single rank check
- **User Experience**: Significantly improved error messages

## Related Issues

- GitHub Issue #4618: Convert ONNX to TensorRT failure with 5D GridSample
- TensorRT API documentation: IGridSampleLayer

## Future Considerations

If 5D GridSample support is needed in the future:

1. Extend TensorRT's `IGridSampleLayer` to support N-D tensors
2. Update CUDA kernels to handle higher dimensions
3. Update ONNX parser to remove the 4D restriction
4. Add comprehensive tests for N-D cases

## Conclusion

This fix improves the user experience by:
- ✅ Catching errors early in the pipeline
- ✅ Providing clear, actionable error messages
- ✅ Suggesting multiple workarounds
- ✅ Updating documentation
- ✅ Following TensorRT coding conventions

Users will now immediately understand the limitation and have clear guidance on how to proceed, rather than struggling with cryptic API errors.
