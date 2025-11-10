# Response to GitHub Issue #4502: How to debug trt fp16 Nan output with polygraphy?

## Summary

Thank you for reporting this issue! The Myelin optimizer error you're encountering when using `--trt-outputs mark all` is a known limitation when debugging FP16 NaN issues. We've created comprehensive documentation to address this problem with multiple alternative debugging strategies.

## Why `--trt-outputs mark all` Fails

The error you're seeing:
```
[E] 2: [myelinBuilderUtils.cpp::operator()::751] Error Code 2: Internal Error 
([ShapeHostToDeviceCopy 0] requires bool or uint8 I/O but node can not be handled by Myelin. 
Operation is not supported.)
```

occurs because marking all outputs can:
1. Disable TensorRT's layer fusion optimizations
2. Create incompatibilities with the Myelin optimizer
3. Change the execution graph in ways that prevent certain optimizations

## Solution: Alternative Debugging Strategies

We've added comprehensive documentation with three alternative approaches:

### Option 1: Binary Search with Selective Output Marking

Instead of marking all outputs, selectively mark intermediate outputs to narrow down the problematic layer:

```bash
# First, inspect the model to see available tensors
polygraphy inspect model model.onnx --show layers

# Mark only specific intermediate outputs
polygraphy run model.onnx --trt --fp16 --precision-constraints none \
    --trt-outputs output1 intermediate_tensor_1 intermediate_tensor_2 \
    --onnxrt --onnx-outputs mark all \
    --data-loader-script loader.py \
    --validate --fail-fast
```

Use a binary search approach to narrow down to specific layers.

### Option 2: Use Model Reduction (Recommended)

Automatically find the minimal failing subgraph:

```bash
# Step 1: Sanitize and fold constants
polygraphy surgeon sanitize model.onnx -o folded.onnx --fold-constants

# Step 2: Generate layer-wise golden outputs with ONNX-Runtime
polygraphy run folded.onnx --onnxrt \
    --save-inputs inputs.json \
    --onnx-outputs mark all \
    --save-outputs layerwise_golden.json

# Step 3: Combine inputs and outputs
polygraphy data to-input inputs.json layerwise_golden.json -o layerwise_inputs.json

# Step 4: Use debug reduce to find the minimal failing subgraph
polygraphy debug reduce folded.onnx -o reduced.onnx \
    --mode=bisect \
    --load-inputs layerwise_inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 --precision-constraints none \
        --load-inputs layerwise_inputs.json \
        --validate --fail-fast
```

### Option 3: Workaround - Disable Myelin Optimizer

If you still want to try `--trt-outputs mark all`:

```bash
export TRT_DISABLE_MYELIN=1

polygraphy run model.onnx --trt --fp16 --precision-constraints none \
    --trt-outputs mark all \
    --onnxrt --onnx-outputs mark all \
    --data-loader-script loader.py \
    --validate --fail-fast
```

**Note**: This may affect performance and is not recommended for production.

## Fixing NaN Issues with Precision Constraints

Once you've identified the problematic layer(s), create a precision constraints script:

```python
# precision_constraints.py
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
        
        # Constrain by layer name (replace with your layer names)
        if "your_problematic_layer_name" in layer.name:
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

## Documentation Added

We've added comprehensive documentation to help with this and similar issues:

1. **[Debugging FP16 NaN Issues (How-To Guide)](tools/Polygraphy/how-to/debug_fp16_nan_issues.md)**
   - Complete debugging workflow
   - Alternative strategies when `--trt-outputs mark all` fails
   - Common NaN patterns and solutions
   - Precision constraint examples

2. **[Debugging FP16 NaN Outputs (Example)](tools/Polygraphy/examples/cli/run/09_debugging_fp16_nan_outputs/)**
   - Step-by-step practical example
   - Sample precision constraints script
   - Common patterns and best practices

3. **Updated existing guides**:
   - [Debugging TensorRT Accuracy Issues](tools/Polygraphy/how-to/debug_accuracy.md)
   - [Working With Reduced Precision](tools/Polygraphy/how-to/work_with_reduced_precision.md)

## Common NaN Patterns

Based on your error output showing NaN in `pred_multipath` and `path_prob`, here are common causes:

1. **Softmax/Exponential operations** - Can overflow in FP16
2. **Normalization layers** - Variance calculations can be unstable
3. **Reduction operations** - Accumulation errors in Sum/Mean
4. **Division operations** - Can produce Inf/NaN with small denominators

## Next Steps

1. Try the model reduction approach (Option 2) - it's the most automated
2. Once you identify the problematic layers, apply precision constraints
3. Verify the fix with `--validate`
4. Measure performance impact

Please let us know if you have any questions or if these solutions work for your case!

## References

- [Debugging FP16 NaN Issues](tools/Polygraphy/how-to/debug_fp16_nan_issues.md)
- [Debugging FP16 NaN Outputs Example](tools/Polygraphy/examples/cli/run/09_debugging_fp16_nan_outputs/)
- [TensorRT Developer Guide - Working with FP16](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#working-with-fp16)
