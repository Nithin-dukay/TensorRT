# Fix for GitHub Issue #4635: ONNX 1.20.0 Compatibility

## Problem
`onnx_graphsurgeon` was incompatible with ONNX 1.20.0 because the deprecated dtype conversion functions (`float32_to_bfloat16` and `float32_to_float8e4m3`) were removed from `onnx.helper`.

## Root Cause
ONNX deprecated these helper functions in version 1.18 and scheduled them for removal in version 1.20. The functions were used in `onnx_graphsurgeon` for converting float32 arrays to bfloat16 and float8_e4m3fn formats.

## Solution
Replaced the deprecated ONNX helper functions with the `ml_dtypes` library, which is the recommended alternative for dtype conversions.

## Changes Made

### 1. `tools/onnx-graphsurgeon/setup.py`
- **Removed** upper bound on ONNX version constraint (was `<=1.16.1`)
- **Added** `ml_dtypes` as a required dependency
- Now supports ONNX 1.14.0 and above, including 1.20.0+

### 2. `tools/onnx-graphsurgeon/onnx_graphsurgeon/exporters/onnx_exporter.py`
- **Added** `import ml_dtypes` at module level
- **Refactored** `NumpyArrayConverter` class to use ml_dtypes conversion
  - Old approach: Used `onnx.helper.float32_to_bfloat16` and `onnx.helper.float32_to_float8e4m3`
  - New approach: Uses `arr.astype(ml_dtypes.bfloat16).view(np.uint16)` and similar for float8
- **Updated** `_NUMPY_ARRAY_CONVERTERS` dictionary to use the new converter

### 3. `tools/onnx-graphsurgeon/tests/test_exporters.py`
- **Updated** `test_export_numpy_unsupported_dtypes_accuracy` test
- **Replaced** deprecated `onnx.numpy_helper.bfloat16_to_float32` and `onnx.numpy_helper.float8e4m3_to_float32` with ml_dtypes-based conversion
- **Added** ml_dtype parameter to test parametrization

## Technical Details

### Conversion Logic
The new conversion approach uses numpy's `.astype()` method with ml_dtypes:

```python
# Old (deprecated):
converter = np.vectorize(onnx.helper.float32_to_bfloat16, otypes=[np.uint16])

# New (using ml_dtypes):
arr.astype(ml_dtypes.bfloat16).view(np.uint16)
```

This approach:
1. Converts float32 array to ml_dtype (e.g., bfloat16)
2. Views the result as the container dtype (e.g., uint16) to get raw bytes
3. Maintains numerical accuracy within expected thresholds

### Backward Compatibility
- The changes are backward compatible with ONNX 1.14.0+
- The `ml_dtypes` library is already used in the test suite
- No API changes for users of `onnx_graphsurgeon`

## Testing

### Tests Passed
- ✅ All 31 exporter tests pass
- ✅ All 27 importer tests pass  
- ✅ All 71 IR tests pass
- ✅ Dtype conversion accuracy tests pass with expected thresholds:
  - BFLOAT16: max error ≤ 0.02
  - FLOAT8E4M3FN: max error ≤ 0.35

### Verification
Created comprehensive test script that verifies:
1. Import of `onnx_graphsurgeon` succeeds
2. BFLOAT16 conversion works correctly
3. FLOAT8E4M3FN conversion works correctly
4. Constant export with dtype conversion works correctly

## Impact
- **Users**: Can now use `onnx_graphsurgeon` with ONNX 1.20.0+
- **Dependencies**: Added `ml_dtypes` as a required dependency
- **Performance**: No performance impact; conversion logic is equivalent
- **Compatibility**: Maintains compatibility with ONNX 1.14.0+

## Files Modified
1. `/vercel/sandbox/tools/onnx-graphsurgeon/setup.py`
2. `/vercel/sandbox/tools/onnx-graphsurgeon/onnx_graphsurgeon/exporters/onnx_exporter.py`
3. `/vercel/sandbox/tools/onnx-graphsurgeon/tests/test_exporters.py`

## References
- ONNX deprecation notice: https://github.com/onnx/onnx/blob/main/onnx/helper.py
- ml_dtypes library: https://github.com/jax-ml/ml_dtypes
- GitHub Issue: #4635
