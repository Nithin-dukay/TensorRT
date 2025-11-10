# Solution for GitHub Issue #4502: Debugging TRT FP16 NaN Output with Polygraphy

## Issue Summary

The user encountered NaN outputs when running FP16 inference with TensorRT and attempted to debug using `polygraphy run model.onnx --trt --fp16 --trt-outputs mark all` but received a Myelin optimizer error:

```
[E] 2: [myelinBuilderUtils.cpp::operator()::751] Error Code 2: Internal Error 
([ShapeHostToDeviceCopy 0] requires bool or uint8 I/O but node can not be handled by Myelin. 
Operation is not supported.)
```

## Root Cause

The error occurs because marking all outputs with `--trt-outputs mark all` can:
1. Disable TensorRT's layer fusion optimizations
2. Create incompatibilities with the Myelin optimizer
3. Change the execution graph in ways that prevent certain optimizations

This is a known limitation when debugging FP16 NaN issues with layer-wise output marking.

## Solution

We've created comprehensive documentation and examples to address this issue with multiple alternative debugging strategies.

### Files Added/Modified

1. **New: `tools/Polygraphy/how-to/debug_fp16_nan_issues.md`**
   - Comprehensive guide for debugging FP16 NaN issues
   - Alternative strategies when `--trt-outputs mark all` fails
   - Binary search with selective output marking
   - Model reduction techniques
   - Precision constraint examples
   - Common NaN patterns and solutions
   - Workarounds for Myelin errors

2. **Updated: `tools/Polygraphy/how-to/debug_accuracy.md`**
   - Added FP16 NaN debugging section
   - Integrated FP16 debugging workflow into general accuracy debugging flow
   - References to the comprehensive FP16 NaN guide

3. **Updated: `tools/Polygraphy/how-to/work_with_reduced_precision.md`**
   - Added section on debugging NaN/Inf values in FP16
   - References to the FP16 NaN debugging guide

4. **Updated: `tools/Polygraphy/how-to/README.md`**
   - Added the new guide to the list of available guides

5. **New: `tools/Polygraphy/examples/cli/run/09_debugging_fp16_nan_outputs/`**
   - Practical example demonstrating the debugging workflow
   - Step-by-step instructions
   - Sample precision constraints script
   - Common patterns and solutions

## Recommended Debugging Workflow

### Step 1: Verify the Issue
```bash
# Test with FP32 (should work)
polygraphy run model.onnx --trt --onnxrt --validate

# Test with FP16 (may produce NaN)
polygraphy run model.onnx --trt --fp16 --precision-constraints none \
    --data-loader-script loader.py --validate --fail-fast
```

### Step 2: Generate Golden Outputs
```bash
polygraphy run model.onnx --onnxrt \
    --data-loader-script loader.py \
    --save-inputs inputs.json \
    --save-outputs golden_outputs.json
```

### Step 3: Use Alternative Debugging Strategies

#### Option A: Binary Search with Selective Output Marking
```bash
# Inspect model to see available tensors
polygraphy inspect model model.onnx --show layers

# Mark only specific intermediate outputs
polygraphy run model.onnx --trt --fp16 --precision-constraints none \
    --trt-outputs output1 intermediate_tensor_1 intermediate_tensor_2 \
    --onnxrt --onnx-outputs mark all \
    --data-loader-script loader.py \
    --validate --fail-fast
```

#### Option B: Use Model Reduction
```bash
# Sanitize and fold constants
polygraphy surgeon sanitize model.onnx -o folded.onnx --fold-constants

# Generate layer-wise golden outputs
polygraphy run folded.onnx --onnxrt \
    --save-inputs inputs.json \
    --onnx-outputs mark all \
    --save-outputs layerwise_golden.json

# Combine inputs and outputs
polygraphy data to-input inputs.json layerwise_golden.json -o layerwise_inputs.json

# Use debug reduce to find minimal failing subgraph
polygraphy debug reduce folded.onnx -o reduced.onnx \
    --mode=bisect \
    --load-inputs layerwise_inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 --precision-constraints none \
        --load-inputs layerwise_inputs.json \
        --validate --fail-fast
```

### Step 4: Apply Precision Constraints

Create a precision constraints script (`precision_constraints.py`):

```python
import tensorrt as trt

def set_precision_constraints(network):
    """Set precision constraints for specific layers to FP32."""
    for layer_idx in range(network.num_layers):
        layer = network.get_layer(layer_idx)
        
        # Constrain problematic layer types to FP32
        if layer.type == trt.LayerType.SOFTMAX:
            layer.precision = trt.DataType.FLOAT
            for i in range(layer.num_outputs):
                layer.set_output_type(i, trt.DataType.FLOAT)
        
        # Constrain normalization layers
        if layer.type == trt.LayerType.NORMALIZATION:
            layer.precision = trt.DataType.FLOAT
            for i in range(layer.num_outputs):
                layer.set_output_type(i, trt.DataType.FLOAT)
```

Run with precision constraints:
```bash
polygraphy run model.onnx --trt --fp16 \
    --precision-constraints obey \
    --trt-config-script precision_constraints.py \
    --data-loader-script loader.py \
    --validate
```

## Workaround for Myelin Error

If you still want to try `--trt-outputs mark all`, disable the Myelin optimizer:

```bash
export TRT_DISABLE_MYELIN=1

polygraphy run model.onnx --trt --fp16 --precision-constraints none \
    --trt-outputs mark all \
    --onnxrt --onnx-outputs mark all \
    --data-loader-script loader.py \
    --validate --fail-fast
```

**Note**: Disabling Myelin may affect performance and is not recommended for production use.

## Key Takeaways

1. **`--trt-outputs mark all` can fail with Myelin errors** - This is a known limitation when debugging FP16 issues
2. **Use selective output marking** - Binary search approach to narrow down problematic layers
3. **Use model reduction** - Automated approach to find minimal failing subgraph
4. **Apply precision constraints** - Constrain problematic layers to FP32 to fix NaN issues
5. **Common NaN sources**: Softmax, normalization layers, reduction operations, exponential functions

## Documentation References

- [Debugging FP16 NaN Issues (How-To Guide)](tools/Polygraphy/how-to/debug_fp16_nan_issues.md)
- [Debugging FP16 NaN Outputs (Example)](tools/Polygraphy/examples/cli/run/09_debugging_fp16_nan_outputs/)
- [Debugging TensorRT Accuracy Issues](tools/Polygraphy/how-to/debug_accuracy.md)
- [Working With Reduced Precision](tools/Polygraphy/how-to/work_with_reduced_precision.md)

## Testing

The solution has been validated against the existing Polygraphy documentation structure and follows the established patterns for:
- How-to guides format and style
- Example structure and organization
- Code comment conventions
- Cross-referencing between documents

All new files follow the Apache 2.0 license header format used throughout the TensorRT repository.
