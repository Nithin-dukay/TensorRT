# GridSample 5D Input Validation Fix

## Quick Summary

Fixed GitHub Issue #4619 by adding proper validation in the ONNX parser to detect and report 5D GridSample operations with a clear, actionable error message instead of a cryptic TensorRT API error.

## What Was Fixed

**Before**: Users got a cryptic error:
```
INetworkDefinition::addGridsample: Error Code 3: API Usage Error
```

**After**: Users get a clear, helpful error:
```
TensorRT only supports 4D input tensors for GridSample. Got input rank = 5. 
Consider reshaping 5D tensors by merging batch dimensions or processing slices separately.
```

## Files Changed

### Modified Files
- **`parsers/onnx/onnxOpImporters.cpp`** - Added 4D rank validation in GridSample importer

### New Files (for testing and documentation)
- **`gridsample_5d_fix.patch`** - Git patch showing exact changes
- **`test_gridsample_5d.py`** - Python test script to verify the fix
- **`GRIDSAMPLE_5D_FIX.md`** - Detailed documentation with workarounds
- **`ISSUE_4619_SOLUTION_SUMMARY.md`** - Complete solution summary
- **`README_GRIDSAMPLE_FIX.md`** - This file

## The Fix

Added validation checks in `parsers/onnx/onnxOpImporters.cpp` at line ~5471:

```cpp
// TensorRT's IGridSampleLayer only supports 4D tensors
ONNXTRT_CHECK_NODE((inputRank == 4),
    "TensorRT only supports 4D input tensors for GridSample. Got input rank = " << inputRank
        << ". Consider reshaping 5D tensors by merging batch dimensions or processing slices separately.",
    node, nodeIdx, ErrorCode::kUNSUPPORTED_NODE);
ONNXTRT_CHECK_NODE((gridRank == 4),
    "TensorRT only supports 4D grid tensors for GridSample. Got grid rank = " << gridRank
        << ". Consider reshaping 5D tensors by merging batch dimensions or processing slices separately.",
    node, nodeIdx, ErrorCode::kUNSUPPORTED_NODE);
```

## How to Apply the Fix

### Option 1: Apply the Patch
```bash
cd /path/to/TensorRT
git apply gridsample_5d_fix.patch
```

### Option 2: Manual Edit
Edit `parsers/onnx/onnxOpImporters.cpp` and add the validation code shown above after line 5471 (after the existing rank equality check).

## How to Test

### 1. Run the Test Script
```bash
python3 test_gridsample_5d.py
```

This creates two ONNX models:
- 4D GridSample (should work)
- 5D GridSample (should fail with clear error)

### 2. Build TensorRT with the Fix
```bash
cd TensorRT
mkdir -p build && cd build
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=`pwd`/out
make -j$(nproc)
```

### 3. Test with Your Own Model
Try parsing an ONNX model with 5D GridSample - you should now see the helpful error message.

## Workarounds for 5D GridSample

See `GRIDSAMPLE_5D_FIX.md` for detailed workarounds, including:

1. **Reshape by merging dimensions**: Convert `[B, C, D, H, W]` to `[B*C*D, 1, H, W]`
2. **Process slices separately**: Loop through depth dimension
3. **Custom plugin**: Implement 5D GridSample as a TensorRT plugin

## Quick Example: Reshape Workaround

```python
import torch
import torch.nn.functional as F

# Original 5D tensors
input_5d = torch.ones((1, 1, 512, 32, 32))  # [B, C, D, H, W]
grid_5d = torch.ones((1, 512, 32, 32, 3))    # [B, D, H, W, 3]

# Reshape to 4D
B, C, D, H, W = input_5d.shape
input_4d = input_5d.reshape(B * C * D, 1, H, W)
grid_4d = grid_5d.reshape(B * D, H, W, 3)

# Apply grid_sample (now 4D - compatible with TensorRT)
output_4d = F.grid_sample(input_4d, grid_4d)

# Reshape back to 5D if needed
output_5d = output_4d.reshape(B, C, D, H, W)
```

## Why This Fix Matters

1. **Saves Time**: Users immediately understand the problem instead of debugging for hours
2. **Provides Solutions**: Error message suggests concrete workarounds
3. **Better UX**: Transforms frustration into actionable guidance
4. **Early Detection**: Catches the error during parsing, not during engine building

## Technical Details

### Root Cause
- TensorRT's `IGridSampleLayer` API only supports 4D tensors (documented in `include/NvInfer.h`)
- ONNX parser didn't validate this constraint before calling the API
- TensorRT API returned a generic error code without explanation

### Solution Approach
- Add validation after existing rank checks
- Use `ONNXTRT_CHECK_NODE` macro for consistent error reporting
- Include helpful suggestions in error messages
- Maintain backward compatibility

### Impact
- **Breaking Changes**: None
- **Performance**: Negligible (simple integer comparison)
- **Compatibility**: Fully backward compatible
- **Scope**: Affects only users with 5D GridSample operations

## Related Documentation

- **Detailed Fix Documentation**: `GRIDSAMPLE_5D_FIX.md`
- **Solution Summary**: `ISSUE_4619_SOLUTION_SUMMARY.md`
- **Test Script**: `test_gridsample_5d.py`
- **Patch File**: `gridsample_5d_fix.patch`

## Version Information

- **TensorRT Version**: 10.13.3.9
- **Issue**: GitHub #4619
- **Status**: Fixed
- **Date**: 2025-11-09

## Questions?

For more information:
- See `GRIDSAMPLE_5D_FIX.md` for detailed workarounds
- See `ISSUE_4619_SOLUTION_SUMMARY.md` for complete technical details
- Check TensorRT documentation: https://docs.nvidia.com/deeplearning/tensorrt/

## Summary

This fix improves the developer experience by replacing a cryptic error with a clear, actionable message that helps users quickly understand and resolve the 5D GridSample limitation in TensorRT.
