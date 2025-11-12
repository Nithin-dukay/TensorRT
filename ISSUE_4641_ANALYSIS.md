# Issue #4641 Analysis: Cask Convolution isConsistent Check Failed

## Problem Summary

The user reports a TensorRT engine build failure when using dynamic shapes with a specific ONNX model (bridgedepth). The error occurs during the CaskConvolution layer optimization:

```
Error[2]: [convBaseBuilder.cpp::nvinfer1::builder::CaskConvBaseBuilder<class nvinfer1::rt::task::CaskConvolutionRunner,-2147483639>::createConvolution::259] 
Error Code 2: Internal Error (Assertion isOpConsistent(convolution.get()) failed. Cask convolution isConsistent check failed.)
```

## Key Observations

1. **Static shapes work fine**: The model builds successfully with fixed input shapes:
   - [1,3,320,320] ✓
   - [1,3,256,320] ✓
   - [1,3,128,320] ✓
   - [1,3,32,320] ✓

2. **Dynamic shapes fail**: The model fails when using dynamic shape profiles:
   - Min: [1,3,32,320]
   - Opt: [1,3,320,320]
   - Max: [1,3,480,640]

3. **Problematic layer**: The error occurs at `/bridge_model/depth_head/output_conv1/Conv` which corresponds to:
   ```python
   self.depth_feature_down = nn.Conv2d(depth_feature_dim, dim, kernel_size=4, stride=4, padding=0)
   ```

## Root Cause Analysis

The issue is related to the CaskConvolution tactic selection and validation when dealing with dynamic shapes. The `isOpConsistent` check fails because:

1. **Dynamic dimension calculations**: The error message shows complex dimension formulas involving `CEIL_DIV`, `MUL_ADD`, and `FLOOR` operations that compute output dimensions based on dynamic input heights.

2. **Tactic incompatibility**: The CaskConvolution tactic (0x999e005e3b016ea6) selected during profiling may not properly handle the dynamic dimension ranges, particularly when:
   - Kernel size = 4
   - Stride = 4
   - Padding = 0
   - Input height varies from 32 to 480

3. **Dimension formula validation**: The consistency check validates that the computed output dimensions are valid across the entire dynamic range, and this validation is failing.

## Technical Details

The error occurs in the dimension formula evaluation:
```
E0=(- (MUL_ADD 16 (CEIL_DIV (+ height -15) 16) 16) height)
E1=(CAST_F32_TO_I (FLOOR (MUL_ADD_F 2 (CAST_I_TO_F32 (MUL_ADD 4 (CEIL_DIV (MUL_ADD 7 (CEIL_DIV (+ (+ (MUL_ADD -16 (CEIL_DIV (+ E0 -15) 16) E0) height) -7) 8) -27) 14) 4)) 0)))
```

This complex formula suggests that the CaskConvolution implementation is trying to compute aligned dimensions for optimal memory access patterns, but the formula becomes inconsistent when applied across the dynamic range.

## Proposed Solutions

### Solution 1: Disable CaskConvolution for Dynamic Shapes (Workaround)

Users can work around this issue by:

1. **Using builder flags to disable problematic tactics**:
   ```python
   config.set_tactic_sources(1 << int(trt.TacticSource.CUBLAS) | 
                            1 << int(trt.TacticSource.CUBLAS_LT))
   ```

2. **Building separate engines for different input sizes** instead of using dynamic shapes.

3. **Adjusting the dynamic range** to avoid problematic dimension combinations:
   - Use multiples of 16 for all dimensions
   - Ensure min/max ranges don't span too wide

### Solution 2: Fix CaskConvolution Dimension Validation (Proper Fix)

The TensorRT team needs to fix the `isOpConsistent` check in the CaskConvolution builder to properly handle:

1. **Dynamic dimension formulas**: Ensure the dimension calculation formulas are valid across the entire dynamic range.

2. **Tactic selection**: Improve tactic selection to avoid choosing CaskConvolution tactics that cannot handle the specified dynamic ranges.

3. **Fallback mechanism**: Implement a fallback to CudnnConvolution or other tactics when CaskConvolution consistency checks fail.

## Recommended Actions

### For Users:
1. Use static shapes if possible
2. Limit dynamic range to multiples of 16
3. Try different optimization profiles
4. Use `--tacticSources` flag with trtexec to exclude problematic tactics

### For TensorRT Developers:
1. Fix the `isOpConsistent` validation logic in `convBaseBuilder.cpp`
2. Improve error messages to indicate which dimension ranges are problematic
3. Add better fallback mechanisms when CaskConvolution tactics fail
4. Add regression tests for Conv2d with stride=4, kernel=4, padding=0 with dynamic shapes

## Workaround Example

```python
import tensorrt as trt

# Create builder config
config = builder.create_builder_config()

# Disable CaskConvolution tactics
config.set_tactic_sources(
    trt.TacticSource.CUBLAS | 
    trt.TacticSource.CUBLAS_LT |
    trt.TacticSource.EDGE_MASK_CONVOLUTIONS
)

# Or use multiple static profiles instead of dynamic
profile1 = builder.create_optimization_profile()
profile1.set_shape("input", (1,3,320,320), (1,3,320,320), (1,3,320,320))
config.add_optimization_profile(profile1)

profile2 = builder.create_optimization_profile()
profile2.set_shape("input", (1,3,256,320), (1,3,256,320), (1,3,256,320))
config.add_optimization_profile(profile2)
```

## Related Issues

This issue is similar to other dynamic shape problems with specialized convolution implementations:
- Issues with depthwise convolutions and dynamic shapes
- Problems with large stride values in dynamic contexts
- Dimension alignment issues with certain kernel sizes

## Priority

**HIGH** - This blocks users from deploying models with dynamic shapes, which is a critical TensorRT feature. The issue affects a specific but common convolution configuration (stride=4, kernel=4).
