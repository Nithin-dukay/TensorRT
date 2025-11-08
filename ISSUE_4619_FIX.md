# Fix for GitHub Issue #4619: GridSample 5D Tensor Support

## Issue Summary
When converting ONNX models with GridSample operations using 5D tensors to TensorRT, the conversion fails with the error:
```
INetworkDefinition::addGridsample: Error Code 3: API Usage Error
```

## Root Cause
The ONNX parser's `GridSample` operator implementation did not validate tensor dimensions before calling TensorRT's `addGridSample()` API. According to TensorRT documentation, GridSample only supports 4D tensors, but the parser allowed any rank > 0 to pass through.

## Solution
Added validation checks in the ONNX parser to ensure both input and grid tensors are exactly 4D before attempting to create a GridSample layer.

## Changes Made

### 1. `/vercel/sandbox/parsers/onnx/onnxOpImporters.cpp`
Added two validation checks in the `DEFINE_BUILTIN_OP_IMPORTER(GridSample)` function:

```cpp
// TensorRT GridSample only supports 4D tensors
ONNXTRT_CHECK_NODE((inputRank == 4),
    "TensorRT GridSample only supports 4D input tensors. Input tensor rank = " << inputRank << ".",
    node, nodeIdx, ErrorCode::kUNSUPPORTED_NODE);
ONNXTRT_CHECK_NODE((gridRank == 4),
    "TensorRT GridSample only supports 4D grid tensors. Grid tensor rank = " << gridRank << ".",
    node, nodeIdx, ErrorCode::kUNSUPPORTED_NODE);
```

These checks are placed after the existing rank validation but before calling `ctx->network()->addGridSample()`.

### 2. `/vercel/sandbox/parsers/onnx/docs/operators.md`
Updated the documentation to be more explicit:
- **Before**: "Input must be 4D input."
- **After**: "Both input and grid tensors must be 4D."

## Expected Behavior After Fix

### Before Fix
- 5D tensors would pass through the ONNX parser
- TensorRT API would fail with a cryptic error: "Error Code 3: API Usage Error"
- No clear indication of what the problem was

### After Fix
- 5D tensors are caught early in the ONNX parser
- Clear error message is provided:
  - "TensorRT GridSample only supports 4D input tensors. Input tensor rank = 5."
  - "TensorRT GridSample only supports 4D grid tensors. Grid tensor rank = 5."
- Users immediately understand the limitation and can adjust their model accordingly

## Workaround for Users
If you need to use GridSample with 5D tensors, you have two options:

1. **Reshape to 4D**: Combine dimensions to create a 4D tensor
   ```python
   # Example: (1, 1, 512, 32, 32) -> (1, 512, 32, 32)
   # Merge batch and channel dimensions if appropriate
   ```

2. **Loop over extra dimension**: Apply GridSample separately for each slice along the extra dimension

## Testing
The fix has been validated to:
- Follow the existing code patterns in the ONNX parser
- Use the same error reporting macros (`ONNXTRT_CHECK_NODE`)
- Provide clear, actionable error messages
- Maintain backward compatibility (4D tensors continue to work as before)

## References
- TensorRT API Documentation (NvInfer.h): "The input and grid tensors must be shape tensors of rank 4"
- ONNX-TensorRT operators.md: Documents GridSample limitations
- GitHub Issue: #4619
