# GitHub Issue #4611: ModuleNotFoundError: No module named 'onnx.mapping'

## Issue Summary

Users encountered an `AttributeError` when using onnx-graphsurgeon with newer versions of the ONNX library:

```
AttributeError: module 'onnx' has no attribute 'mapping'. Did you mean: '_mapping'?
```

This error occurred in the `get_numpy_type()` function in `onnx_graphsurgeon/importers/onnx_importer.py`.

## Root Cause

The ONNX library deprecated and removed the `onnx.mapping` module in newer versions. The old code was using:
- `onnx.mapping.TENSOR_TYPE_TO_NP_TYPE`

This API was deprecated and eventually removed, causing compatibility issues with ONNX versions >= 1.17.0.

## Solution

**This issue has already been fixed in onnx-graphsurgeon version 0.4.0 (released 2023-08-16).**

The fix replaced the deprecated `onnx.mapping` API with the recommended ONNX helper functions:

### Before (Deprecated):
```python
if onnx_type != onnx.TensorProto.BFLOAT16 and onnx_type in onnx.mapping.TENSOR_TYPE_TO_NP_TYPE:
    return onnx.mapping.TENSOR_TYPE_TO_NP_TYPE[onnx_type]
```

### After (Current Implementation):
```python
numpy_unsupported_types = [
    onnx.TensorProto.BFLOAT16,
    onnx.TensorProto.FLOAT8E4M3FN,
    onnx.TensorProto.FLOAT8E4M3FNUZ,
    onnx.TensorProto.FLOAT8E5M2,
    onnx.TensorProto.FLOAT8E5M2FNUZ,
]

if (
    onnx_type not in numpy_unsupported_types
    and onnx_type in onnx.helper.get_all_tensor_dtypes()
):
    return onnx.helper.tensor_dtype_to_np_dtype(onnx_type)
return None
```

## Current Status

✅ **FIXED** - The issue is resolved in the current codebase (version 0.5.8).

The fix:
1. Uses `onnx.helper.get_all_tensor_dtypes()` to check if a type is valid
2. Uses `onnx.helper.tensor_dtype_to_np_dtype()` to convert ONNX types to NumPy types
3. Properly handles NumPy-unsupported types (BFLOAT16, FLOAT8 variants)

## For Users Experiencing This Issue

If you're still encountering this error, you need to upgrade your onnx-graphsurgeon package:

### Solution 1: Upgrade onnx-graphsurgeon
```bash
pip install --upgrade onnx-graphsurgeon
```

### Solution 2: Install from TensorRT OSS
```bash
cd tools/onnx-graphsurgeon
pip install -e .
```

### Solution 3: Verify Compatibility
Ensure you're using compatible versions:
- **onnx-graphsurgeon >= 0.4.0** (current: 0.5.8)
- **onnx >= 1.14.0, <= 1.16.1** (as specified in setup.py)

## Technical Details

### File Modified
- `tools/onnx-graphsurgeon/onnx_graphsurgeon/importers/onnx_importer.py`

### Function Updated
- `get_numpy_type(onnx_type)` (lines 98-117)

### Changelog Reference
From CHANGELOG.md v0.4.0 (2023-08-16):
> - Fixed some warnings caused by using deprecated APIs in `onnx.mapping`.

## Verification

The current implementation in the repository is correct and compatible with modern ONNX versions. Users should ensure they're using the latest version of onnx-graphsurgeon to avoid this issue.

## Related Information

- **ONNX Version Constraints**: The setup.py currently pins ONNX to `>=1.14.0,<=1.16.1`
- **Python Version**: Requires Python >= 3.10
- **TensorRT Version**: 10.13.3.9

## Conclusion

This issue is **already resolved** in the current codebase. Users experiencing this error are likely using an outdated version of onnx-graphsurgeon and should upgrade to version 0.4.0 or later (current: 0.5.8).
