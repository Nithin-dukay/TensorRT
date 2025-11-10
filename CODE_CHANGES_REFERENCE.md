# Code Changes Reference - Issue #4611

## Overview

This document shows the exact code changes made to fix the `onnx.mapping` deprecation issue.

## File Modified

**Path:** `tools/onnx-graphsurgeon/onnx_graphsurgeon/importers/onnx_importer.py`

**Function:** `get_numpy_type(onnx_type)` (lines 98-117)

## Complete Function - Current (Fixed) Version

```python
def get_numpy_type(onnx_type):
    if not isinstance(onnx_type, int):
        # Already a NumPy type
        return onnx_type

    numpy_unsupported_types = [
        onnx.TensorProto.BFLOAT16,
        onnx.TensorProto.FLOAT8E4M3FN,
        onnx.TensorProto.FLOAT8E4M3FNUZ,
        onnx.TensorProto.FLOAT8E5M2,
        onnx.TensorProto.FLOAT8E5M2FNUZ,
    ]

    # TENSOR_TYPE_TO_NP_TYPE maps types unsupported by NumPy to random other types.
    # This obviously breaks things, so we need to treat this as a special case.
    if (
        onnx_type not in numpy_unsupported_types
        and onnx_type in onnx.helper.get_all_tensor_dtypes()
    ):
        return onnx.helper.tensor_dtype_to_np_dtype(onnx_type)
    return None
```

## Old (Broken) Version

```python
def get_numpy_type(onnx_type):
    if not isinstance(onnx_type, int):
        # Already a NumPy type
        return onnx_type

    # TENSOR_TYPE_TO_NP_TYPE maps types unsupported by NumPy to random other types.
    # This obviously breaks things, so we need to treat this as a special case.
    if onnx_type != onnx.TensorProto.BFLOAT16 and onnx_type in onnx.mapping.TENSOR_TYPE_TO_NP_TYPE:
        return onnx.mapping.TENSOR_TYPE_TO_NP_TYPE[onnx_type]
    return None
```

## Key Differences

### 1. Removed Deprecated API

**Before:**
```python
onnx.mapping.TENSOR_TYPE_TO_NP_TYPE
```

**After:**
```python
onnx.helper.get_all_tensor_dtypes()
onnx.helper.tensor_dtype_to_np_dtype(onnx_type)
```

### 2. Expanded Unsupported Types List

**Before:**
```python
if onnx_type != onnx.TensorProto.BFLOAT16 and ...
```

**After:**
```python
numpy_unsupported_types = [
    onnx.TensorProto.BFLOAT16,
    onnx.TensorProto.FLOAT8E4M3FN,
    onnx.TensorProto.FLOAT8E4M3FNUZ,
    onnx.TensorProto.FLOAT8E5M2,
    onnx.TensorProto.FLOAT8E5M2FNUZ,
]

if onnx_type not in numpy_unsupported_types and ...
```

### 3. Better Type Checking

**Before:**
```python
onnx_type in onnx.mapping.TENSOR_TYPE_TO_NP_TYPE
```

**After:**
```python
onnx_type in onnx.helper.get_all_tensor_dtypes()
```

## API Comparison

### Deprecated API (onnx.mapping)

```python
# This module was removed in ONNX 1.17.0+
import onnx.mapping

# Dictionary mapping ONNX types to NumPy types
type_map = onnx.mapping.TENSOR_TYPE_TO_NP_TYPE

# Check if type exists
if onnx_type in type_map:
    np_type = type_map[onnx_type]
```

### New API (onnx.helper)

```python
# Modern ONNX API (works with all versions >= 1.14.0)
import onnx.helper

# Get all valid tensor data types
all_types = onnx.helper.get_all_tensor_dtypes()

# Check if type is valid
if onnx_type in all_types:
    # Convert ONNX type to NumPy type
    np_type = onnx.helper.tensor_dtype_to_np_dtype(onnx_type)
```

## Related Functions

The `get_numpy_type()` function is used by:

1. **`get_itemsize(dtype)`** (line 81)
   - Gets the size in bytes of a data type
   - Used for memory calculations

2. **`get_onnx_tensor_dtype(onnx_tensor)`** (line 119)
   - Extracts dtype from ONNX tensor
   - Handles various tensor types (TensorProto, ValueInfoProto, etc.)

## Import Statements

The file imports ONNX as follows:

```python
import onnx
import onnx.numpy_helper
```

**Note:** No need to import `onnx.mapping` or `onnx.helper` explicitly - they're accessible via the `onnx` module.

## Type Handling Matrix

| ONNX Type | NumPy Type | Supported | Notes |
|-----------|------------|-----------|-------|
| FLOAT | float32 | ✅ | Standard 32-bit float |
| DOUBLE | float64 | ✅ | Standard 64-bit float |
| FLOAT16 | float16 | ✅ | Half precision |
| BFLOAT16 | None | ❌ | Not supported by NumPy |
| INT8 | int8 | ✅ | 8-bit signed integer |
| INT16 | int16 | ✅ | 16-bit signed integer |
| INT32 | int32 | ✅ | 32-bit signed integer |
| INT64 | int64 | ✅ | 64-bit signed integer |
| UINT8 | uint8 | ✅ | 8-bit unsigned integer |
| UINT16 | uint16 | ✅ | 16-bit unsigned integer |
| UINT32 | uint32 | ✅ | 32-bit unsigned integer |
| UINT64 | uint64 | ✅ | 64-bit unsigned integer |
| BOOL | bool | ✅ | Boolean |
| FLOAT8E4M3FN | None | ❌ | 8-bit float (ML-specific) |
| FLOAT8E4M3FNUZ | None | ❌ | 8-bit float (ML-specific) |
| FLOAT8E5M2 | None | ❌ | 8-bit float (ML-specific) |
| FLOAT8E5M2FNUZ | None | ❌ | 8-bit float (ML-specific) |

## Testing

To verify the fix works correctly:

```python
from onnx_graphsurgeon.importers.onnx_importer import get_numpy_type
import onnx

# Test supported type
result = get_numpy_type(onnx.TensorProto.FLOAT)
print(result)  # Output: <class 'numpy.float32'>

# Test unsupported type
result = get_numpy_type(onnx.TensorProto.BFLOAT16)
print(result)  # Output: None
```

## Compatibility

This fix ensures compatibility with:

- ✅ ONNX >= 1.14.0 (all versions)
- ✅ ONNX <= 1.16.1 (as specified in setup.py)
- ✅ ONNX >= 1.17.0 (where onnx.mapping was removed)
- ✅ Future ONNX versions (uses stable API)

## Version History

- **v0.3.x and earlier:** Used deprecated `onnx.mapping` API
- **v0.4.0 (2023-08-16):** Fixed to use `onnx.helper` API
- **v0.5.8 (current):** Includes the fix and additional improvements

## References

- **ONNX Documentation:** https://onnx.ai/onnx/api/helper.html
- **ONNX GitHub:** https://github.com/onnx/onnx
- **TensorRT OSS:** https://github.com/NVIDIA/TensorRT
- **Issue Tracker:** GitHub Issue #4611
