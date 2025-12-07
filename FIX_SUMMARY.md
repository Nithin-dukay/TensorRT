# Fix for GitHub Issue #2922: Conversion from ONNX hurts accuracy when model is using FP16

## Issue Description
When converting ONNX models with FP16 weights to TensorRT with FP16 precision enabled, the model's accuracy drops significantly and produces all zeros in the output. This issue occurs both when:
1. Converting an FP32 ONNX model to TensorRT with `--fp16` flag
2. Converting an FP16 ONNX model to TensorRT with `--fp16` flag

## Root Cause Analysis

The issue was found in `parsers/onnx/WeightsContext.cpp` in the `convertOnnxWeights` function, specifically in the handling of external weights (weights stored in separate files rather than embedded in the ONNX model).

### Three Critical Bugs Identified:

1. **Bug #1 - Incorrect nbytes calculation (Line 302)**:
   ```cpp
   nbytes = nbytes / (sizeof(double) / sizeof(float));  // nbytes is 0!
   ```
   The variable `nbytes` was initialized to 0 at the start of the function, so this calculation always resulted in 0. It should have used `weightsRef.second` instead.

2. **Bug #2 - Incorrect error message (Line 312)**:
   The error message used the incorrect `nbytes` value instead of `weightsRef.second`.

3. **Bug #3 - Memory-mapped external weights not copied (CRITICAL)**:
   External weights are read via memory mapping (`mmap`). For DOUBLE type weights, the code properly converts and copies them to internal buffers via `convertDouble()`. However, for all other types (including FP16, FLOAT, INT8, etc.), the code directly used the memory-mapped pointer without copying the data.
   
   When the memory mapping is released (either explicitly or when the WeightsContext is destroyed), these pointers become invalid, causing the model to read garbage data or zeros, resulting in accuracy loss.

## Solution

The fix addresses all three bugs:

1. **Initialize nbytes correctly**: Set `nbytes = weightsRef.second` immediately after reading external weights
2. **Fix nbytes calculation for DOUBLE**: Use `weightsRef.second / (sizeof(double) / sizeof(float))` instead of `nbytes / ...`
3. **Copy all external weights to internal buffers**: Add an `else` clause that calls `ownWeights()` for all non-DOUBLE types to ensure the data is copied to internal buffers and remains valid

### Code Changes

**File**: `parsers/onnx/WeightsContext.cpp`
**Function**: `convertOnnxWeights`
**Lines**: ~286-325

```cpp
// BEFORE (Buggy code):
ShapedWeights externalWeights;
dataPtr = weightsRef.first;

if (onnxDtype == ::ONNX_NAMESPACE::TensorProto::DOUBLE)
{
    dataPtr = convertDouble(reinterpret_cast<double const*>(dataPtr), shape);
    nbytes = nbytes / (sizeof(double) / sizeof(float));  // BUG: nbytes is 0!
    onnxDtype = ::ONNX_NAMESPACE::TensorProto::FLOAT;
}

externalWeights = ShapedWeights(onnxDtype, dataPtr, shape);

if (static_cast<int64_t>(externalWeights.size_bytes()) != weightsRef.second)
{
    LOG_ERROR("... Actual size: " << nbytes << " bytes.");  // BUG: wrong value
    return false;
}
```

```cpp
// AFTER (Fixed code):
ShapedWeights externalWeights;
dataPtr = weightsRef.first;
nbytes = weightsRef.second;  // FIX: Initialize nbytes correctly

if (onnxDtype == ::ONNX_NAMESPACE::TensorProto::DOUBLE)
{
    dataPtr = convertDouble(reinterpret_cast<double const*>(dataPtr), shape);
    nbytes = weightsRef.second / (sizeof(double) / sizeof(float));  // FIX: Use weightsRef.second
    onnxDtype = ::ONNX_NAMESPACE::TensorProto::FLOAT;
}
else
{
    // FIX: Copy external weights to internal buffers for all other types
    // to ensure they remain valid after the memory mapping is released.
    dataPtr = ownWeights(dataPtr, onnxDtype, shape, nbytes);
}

externalWeights = ShapedWeights(onnxDtype, dataPtr, shape);

if (static_cast<int64_t>(externalWeights.size_bytes()) != weightsRef.second)
{
    LOG_ERROR("... Actual size: " << weightsRef.second << " bytes.");  // FIX: Use correct value
    return false;
}
```

## Impact

This fix ensures that:
1. FP16 ONNX models can be correctly converted to TensorRT with FP16 precision without accuracy loss
2. All external weights (FP16, FP32, INT8, etc.) are properly copied to internal buffers
3. Memory-mapped external weights remain valid throughout the model's lifetime
4. Error messages display correct size information for debugging

## Testing Recommendations

To verify this fix, test with:
1. ONNX models with external weights in FP16 format
2. ONNX models with external weights in FP32 format converted with `--fp16` flag
3. Large models where weights are stored externally
4. Use polygraphy or similar tools to compare outputs:
   ```bash
   polygraphy run model.onnx --onnxrt --trt --fp16
   ```

## Related Files
- `parsers/onnx/WeightsContext.cpp` - Main fix location
- `parsers/onnx/WeightsContext.hpp` - Interface definition
- `parsers/onnx/ShapedWeights.cpp` - Weight representation

## Version Information
- TensorRT Version: 10.13.3.9 (current codebase)
- Issue reported for: TensorRT 8.5.3.1
- Fix applies to: All versions with the same code pattern
