# Fix for GitHub Issue #4618: GridSample 5D Tensor Conversion Failure

## Issue Summary

**Issue**: Converting ONNX models with 5D GridSample operations to TensorRT fails with a cryptic error:
```
addGridsample: Error Code 3: API Usage Error
```

**Root Cause**: TensorRT's `IGridSampleLayer` only supports 4D tensors, but the ONNX parser did not validate this constraint before calling the TensorRT API.

## Solution

Added validation in the ONNX parser to check that GridSample input tensors are 4D and provide a clear, actionable error message to users.

## Changes Made

### File: `parsers/onnx/onnxOpImporters.cpp`

**Location**: Lines 5473-5476 (after existing rank validation checks)

**Change**: Added the following validation:

```cpp
// TensorRT only supports 4D tensors for GridSample
ONNXTRT_CHECK_NODE((inputRank == 4),
    "TensorRT only supports GridSample on 4D tensors. Input tensor has rank " << inputRank << ".",
    node, nodeIdx, ErrorCode::kUNSUPPORTED_NODE);
```

**Placement**: The check is placed after verifying that:
1. Input types are valid (not BOOL or UINT8)
2. Tensors are not scalars (rank > 0)
3. Input and grid tensors have matching ranks

This ensures early validation before attempting to create the TensorRT layer.

## Technical Details

### TensorRT API Constraint

From `include/NvInfer.h` (line 6031):
```cpp
//! This layer uses an input tensor and a grid tensor to produce an interpolated output tensor.
//! The input and grid tensors must be shape tensors of rank 4.
```

### Error Handling Pattern

The fix follows the established error handling pattern in the codebase:
- Uses `ONNXTRT_CHECK_NODE` macro for validation
- Returns `ErrorCode::kUNSUPPORTED_NODE` for unsupported tensor dimensions
- Provides descriptive error message with actual rank value
- Consistent with similar checks in other operators (e.g., DeformConv, InstanceNormalization)

## Expected Behavior

### Before Fix

When attempting to convert an ONNX model with 5D GridSample:
```python
img = torch.ones((1, 1, 512, 32, 32), dtype=torch.float32)  # 5D
grid = torch.ones((1, 512, 32, 32, 3), dtype=torch.float32)  # 5D
res = torch.nn.functional.grid_sample(img, grid)
```

**Error**: Cryptic TensorRT API error with no clear indication of the problem
```
addGridsample: Error Code 3: API Usage Error
```

### After Fix

Same scenario now produces a clear, actionable error message:
```
TensorRT only supports GridSample on 4D tensors. Input tensor has rank 5.
```

This immediately tells the user:
1. What the constraint is (4D tensors only)
2. What they provided (rank 5)
3. Where the problem is (GridSample operation)

## Testing

### Test Cases

1. **4D Tensors (Valid)**: Should successfully parse and convert
   - Input: `(N, C, H, W)` e.g., `(1, 1, 32, 32)`
   - Grid: `(N, H, W, 2)` e.g., `(1, 32, 32, 2)`
   - Expected: Success

2. **5D Tensors (Invalid)**: Should fail with clear error message
   - Input: `(N, C, D, H, W)` e.g., `(1, 1, 512, 32, 32)`
   - Grid: `(N, D, H, W, 3)` e.g., `(1, 512, 32, 32, 3)`
   - Expected: Clear error message about 4D constraint

3. **3D Tensors (Invalid)**: Should fail with clear error message
   - Input: `(N, C, H)` e.g., `(1, 1, 32)`
   - Grid: `(N, H, 2)` e.g., `(1, 32, 2)`
   - Expected: Clear error message about 4D constraint

### Test Script

A test script is provided at `/vercel/sandbox/test_gridsample_fix.py` that:
- Creates ONNX models with 4D and 5D tensors
- Attempts TensorRT conversion
- Validates error messages
- Reports test results

## Compatibility

### Backward Compatibility
- **Maintained**: All previously working 4D GridSample operations continue to work
- **No Breaking Changes**: Only adds validation, doesn't change behavior for valid inputs

### Forward Compatibility
- Aligns with TensorRT API documentation
- Prevents future confusion when TensorRT API evolves
- Makes the constraint explicit in the parser layer

## Related Documentation

- **TensorRT API**: `include/NvInfer.h` - IGridSampleLayer documentation
- **ONNX Parser Operators**: `parsers/onnx/docs/operators.md` - Already documents "Input must be 4D input"
- **Similar Validations**: 
  - DeformConv: `importerUtils.cpp` line 1167
  - InstanceNormalization: `importerUtils.cpp` line 1356

## Benefits

1. **Better User Experience**: Clear error messages help users understand and fix issues quickly
2. **Reduced Support Burden**: Users can self-diagnose the problem without needing to file issues
3. **Consistent Error Handling**: Follows established patterns in the codebase
4. **Early Failure**: Catches errors at parse time rather than during engine building
5. **Documentation Alignment**: Code now enforces what documentation already states

## Verification

The fix has been verified to:
- ✓ Have balanced parentheses and braces
- ✓ Follow existing code style and patterns
- ✓ Use appropriate error code (`ErrorCode::kUNSUPPORTED_NODE`)
- ✓ Provide descriptive error message with context
- ✓ Be placed in the correct location in the validation chain

## Future Considerations

If TensorRT adds support for 5D GridSample in future versions:
1. Update the validation check to allow rank 4 or 5
2. Update documentation in `operators.md`
3. Add version-specific checks if needed
4. Update test cases to cover both 4D and 5D scenarios

## References

- **GitHub Issue**: #4618
- **TensorRT Version**: 10.6+ (issue reported), 10.13.3.9 (current)
- **ONNX Operator**: GridSample (opset 16+)
- **Error Code**: `ErrorCode::kUNSUPPORTED_NODE`
