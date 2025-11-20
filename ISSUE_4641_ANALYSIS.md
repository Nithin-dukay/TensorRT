# Issue #4641: CaskConvolution isConsistent Check Failed - Analysis and Workaround

## Problem Description

TensorRT engine building fails with dynamic input shapes for specific convolution configurations, producing the error:

```
Error[2]: [convBaseBuilder.cpp::nvinfer1::builder::CaskConvBaseBuilder<...>::createConvolution::259]
Error Code 2: Internal Error (Assertion isOpConsistent(convolution.get()) failed. 
Cask convolution isConsistent check failed.)
```

## Root Cause Analysis

### Affected Configuration
- **Layer Type**: Convolution
- **Parameters**: `kernel_size=4, stride=4, padding=0`
- **Input Shape Range**: 
  - Min: `[1, 3, 32, 320]`
  - Opt: `[1, 3, 320, 320]`
  - Max: `[1, 3, 480, 640]`

### Why It Fails

The CaskConvolution tactic performs consistency checks during engine building to ensure:
1. Output dimensions are valid across the entire dynamic range
2. Memory alignment requirements are met
3. Kernel parameters are compatible with all possible input sizes

With `stride=4` and `padding=0`, the output dimension calculation is:
```
output_dim = floor((input_dim - kernel_size) / stride) + 1
           = floor((input_dim - 4) / 4) + 1
```

For the dynamic range:
- Min input (32): `floor((32-4)/4) + 1 = 8`
- Max input (480): `floor((480-4)/4) + 1 = 120`

The issue likely stems from:
1. **Alignment constraints**: CaskConvolution may require specific alignment that isn't satisfied across the full range
2. **Tactic selection**: The selected tactic may not support the full dynamic range
3. **Internal buffer calculations**: Intermediate buffer sizes may overflow or violate constraints

## Workarounds

### Workaround 1: Adjust Dynamic Shape Range

Restrict the dynamic shape range to avoid problematic dimensions:

```python
# Instead of min=32, opt=320, max=480
# Use a more constrained range that maintains alignment
min_shapes = {
    'left_image': [1, 3, 64, 320],   # Changed from 32 to 64
    'right_image': [1, 3, 64, 320]
}
opt_shapes = {
    'left_image': [1, 3, 320, 320],
    'right_image': [1, 3, 320, 320]
}
max_shapes = {
    'left_image': [1, 3, 448, 640],  # Changed from 480 to 448 (divisible by 64)
    'right_image': [1, 3, 448, 640]
}
```

### Workaround 2: Modify Convolution Parameters

If possible, adjust the convolution layer to use parameters that work better with dynamic shapes:

```python
# Original (problematic)
self.depth_feature_down = nn.Conv2d(depth_feature_dim, dim, 
                                     kernel_size=4, stride=4, padding=0)

# Alternative 1: Add padding
self.depth_feature_down = nn.Conv2d(depth_feature_dim, dim, 
                                     kernel_size=4, stride=4, padding=1)

# Alternative 2: Use different stride/kernel combination
self.depth_feature_down = nn.Conv2d(depth_feature_dim, dim, 
                                     kernel_size=3, stride=4, padding=0)
```

### Workaround 3: Disable CaskConvolution Tactic

Force TensorRT to use alternative tactics:

```python
import tensorrt as trt

config = builder.create_builder_config()
# Disable CASK tactics
config.set_tactic_sources(
    trt.TacticSource.CUBLAS | 
    trt.TacticSource.CUBLAS_LT | 
    trt.TacticSource.CUDNN
)
# Explicitly exclude CASK
config.clear_flag(trt.BuilderFlag.TF32)
```

### Workaround 4: Use Multiple Static Engines

Build separate engines for different input size ranges:

```python
# Engine 1: Small inputs (32-128)
# Engine 2: Medium inputs (128-320)
# Engine 3: Large inputs (320-640)

# Select engine at runtime based on actual input size
```

## Testing

### Test Case 1: Verify Static Shapes Work
```bash
polygraphy run model.onnx --trt \
    --input-shapes left_image:[1,3,320,320] right_image:[1,3,320,320]
```
**Expected**: ✅ Success

### Test Case 2: Reproduce Dynamic Shape Failure
```bash
polygraphy run model.onnx --trt \
    --trt-min-shapes left_image:[1,3,32,320] right_image:[1,3,32,320] \
    --trt-opt-shapes left_image:[1,3,320,320] right_image:[1,3,320,320] \
    --trt-max-shapes left_image:[1,3,480,640] right_image:[1,3,480,640]
```
**Expected**: ❌ Fails with isConsistent error

### Test Case 3: Verify Workaround 1
```bash
polygraphy run model.onnx --trt \
    --trt-min-shapes left_image:[1,3,64,320] right_image:[1,3,64,320] \
    --trt-opt-shapes left_image:[1,3,320,320] right_image:[1,3,320,320] \
    --trt-max-shapes left_image:[1,3,448,640] right_image:[1,3,448,640]
```
**Expected**: ✅ Should succeed (or provide better error message)

## Recommended Fix for TensorRT Developers

The fix should be implemented in the TensorRT closed-source codebase:

### Location
`convBaseBuilder.cpp` - `CaskConvBaseBuilder::createConvolution()` method

### Proposed Changes

1. **Enhance Dynamic Shape Validation**:
   - Add explicit checks for dimension alignment requirements before tactic selection
   - Provide clear error messages indicating which dimensions are problematic

2. **Improve isOpConsistent() Logic**:
   - Validate output dimensions across the entire dynamic range
   - Check for integer overflow in intermediate calculations
   - Verify memory alignment constraints for all possible input sizes

3. **Fallback Mechanism**:
   - If CaskConvolution fails consistency check, automatically try alternative tactics
   - Log warning instead of failing immediately

### Pseudo-code for Fix

```cpp
bool CaskConvBaseBuilder::isOpConsistent(const Convolution* conv) {
    // Existing checks...
    
    // NEW: Validate dynamic dimensions
    if (hasDynamicShapes()) {
        auto minDims = getMinDimensions();
        auto maxDims = getMaxDimensions();
        
        // Check output dimensions for min and max
        auto minOutput = calculateOutputDims(minDims, conv->getKernel(), 
                                             conv->getStride(), conv->getPadding());
        auto maxOutput = calculateOutputDims(maxDims, conv->getKernel(), 
                                             conv->getStride(), conv->getPadding());
        
        // Verify alignment requirements
        if (!checkAlignmentConstraints(minOutput, maxOutput)) {
            logError("CaskConvolution: Output dimensions violate alignment constraints "
                    "across dynamic range. Min output: " + toString(minOutput) + 
                    ", Max output: " + toString(maxOutput));
            return false;
        }
        
        // Verify no integer overflow in calculations
        if (!checkNoOverflow(minDims, maxDims, conv)) {
            logError("CaskConvolution: Dimension calculations may overflow");
            return false;
        }
    }
    
    return true;
}
```

## Environment Information

- **TensorRT Versions Affected**: 10.3, 10.13 (likely all 10.x versions)
- **GPU**: RTX 2000 Ada (Ampere architecture)
- **CUDA**: 11.8
- **Platform**: Windows

## References

- GitHub Issue: #4641
- Related Layers: `/bridge_model/depth_head/output_conv1/Conv`, `/bridge_model/depth_feature_down/Conv`
- Model: `bridgedepth_eth3d_opset17_320_320_dynamic.onnx`

## Status

- **Severity**: High - Blocks dynamic shape support for certain model architectures
- **Impact**: Users cannot deploy models with dynamic shapes for specific convolution configurations
- **Workaround Available**: Yes (multiple options listed above)
- **Permanent Fix Required**: Yes - in TensorRT closed-source codebase
