# Fix for GitHub Issue #4635: ONNX 1.20.0 Compatibility

## Problem
In ONNX 1.20.0, dtype conversion functions were deprecated and moved from `onnx.helper` to `onnx.numpy_helper`. This caused `onnx_graphsurgeon` to fail on import with the following error:

```python
AttributeError: module 'onnx.helper' has no attribute 'float32_to_bfloat16'
```

## Root Cause
The code in `tools/onnx-graphsurgeon/onnx_graphsurgeon/exporters/onnx_exporter.py` was directly referencing:
- `onnx.helper.float32_to_bfloat16` (line 134)
- `onnx.helper.float32_to_float8e4m3` (line 139)

These functions were moved to `onnx.numpy_helper` in ONNX 1.20.0.

## Solution
Added a compatibility layer that:
1. Checks if the conversion functions exist in `onnx.helper` (ONNX < 1.20.0)
2. Falls back to `onnx.numpy_helper` (ONNX >= 1.20.0)
3. Raises a clear error if neither module has the functions

### Changes Made
**File**: `tools/onnx-graphsurgeon/onnx_graphsurgeon/exporters/onnx_exporter.py`

Added two helper functions before the `_NUMPY_ARRAY_CONVERTERS` dictionary:

```python
# Compatibility layer for ONNX 1.20.0+
# In ONNX 1.20.0, dtype conversion functions were moved from onnx.helper to onnx.numpy_helper
def _get_float32_to_bfloat16():
    """Get the float32_to_bfloat16 conversion function from the appropriate module."""
    if hasattr(onnx.helper, 'float32_to_bfloat16'):
        return onnx.helper.float32_to_bfloat16
    elif hasattr(onnx.numpy_helper, 'float32_to_bfloat16'):
        return onnx.numpy_helper.float32_to_bfloat16
    else:
        raise AttributeError("float32_to_bfloat16 not found in onnx.helper or onnx.numpy_helper")


def _get_float32_to_float8e4m3():
    """Get the float32_to_float8e4m3 conversion function from the appropriate module."""
    if hasattr(onnx.helper, 'float32_to_float8e4m3'):
        return onnx.helper.float32_to_float8e4m3
    elif hasattr(onnx.numpy_helper, 'float32_to_float8e4m3'):
        return onnx.numpy_helper.float32_to_float8e4m3
    else:
        raise AttributeError("float32_to_float8e4m3 not found in onnx.helper or onnx.numpy_helper")
```

Updated the `_NUMPY_ARRAY_CONVERTERS` dictionary to use these helper functions:

```python
_NUMPY_ARRAY_CONVERTERS = {
    onnx.TensorProto.BFLOAT16: NumpyArrayConverter(
        np.uint16, _get_float32_to_bfloat16()
    ),
    onnx.TensorProto.FLOAT8E4M3FN: NumpyArrayConverter(
        np.uint8, lambda x: _get_float32_to_float8e4m3()(x, fn=True, uz=False)
    ),
}
```

## Backward Compatibility
✅ The fix maintains full backward compatibility with ONNX versions < 1.20.0
✅ The fix supports ONNX versions >= 1.20.0
✅ All existing unit tests pass (31 tests in test_exporters.py)

## Testing
1. **Import Test**: Successfully imports `onnx_graphsurgeon` module
2. **BFLOAT16 Conversion**: Successfully converts float32 to bfloat16
3. **FLOAT8E4M3FN Conversion**: Successfully converts float32 to float8e4m3fn
4. **Unit Tests**: All 31 tests in `test_exporters.py` pass

## Verification
Run the following to verify the fix:

```bash
cd /vercel/sandbox/tools/onnx-graphsurgeon
python3 -c "import sys; sys.path.insert(0, '.'); import onnx_graphsurgeon; print('✓ Successfully imported onnx_graphsurgeon')"
python3 -m pytest tests/test_exporters.py -v
```

## References
- GitHub Issue: #4635
- ONNX 1.20.0 Release Notes: https://github.com/onnx/onnx/releases
- ONNX Helper Deprecation: https://github.com/onnx/onnx/blob/main/onnx/helper.py#L359
