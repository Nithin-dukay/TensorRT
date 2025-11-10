# Debugging FP16 NaN Outputs

## Introduction

This example demonstrates how to debug NaN (Not a Number) outputs that occur when running
models with FP16 precision in TensorRT. It covers the workflow for identifying problematic
layers and applying precision constraints to resolve NaN issues.

## The Problem

When running models with FP16 precision, you may encounter NaN values in the outputs due to:
- Numerical overflow (values exceeding FP16's maximum of ~65,504)
- Numerical underflow (values below FP16's minimum representable value)
- Invalid operations (e.g., division by zero, log of negative numbers)
- Accumulation errors in reduction operations

The standard approach of using `--trt-outputs mark all` to identify problematic layers
may fail with Myelin optimizer errors:

```
[E] Error Code 2: Internal Error ([ShapeHostToDeviceCopy 0] requires bool or uint8 I/O 
    but node can not be handled by Myelin. Operation is not supported.)
```

This example shows alternative debugging strategies.

## Prerequisites

For this example, we'll use a simple ONNX model. You can use your own model or create
a test model with operations prone to FP16 issues.

## Running The Example

### Step 1: Verify the Issue Exists

First, confirm that the issue is specific to FP16 by comparing against FP32:

```bash
# Run with FP32 (should work)
polygraphy run model.onnx --trt --onnxrt --validate

# Run with FP16 (may produce NaN)
polygraphy run model.onnx --trt --fp16 --precision-constraints none \
    --onnxrt --validate --fail-fast
```

If you see output like:
```
[E]         NaN Detected | One or more NaNs were encountered in this output
[E]         Inf Detected | One or more non-finite values were encountered in this output
```

Then you have an FP16 numerical issue.

### Step 2: Generate Golden Outputs

Create reference outputs using ONNX-Runtime (which runs in FP32):

```bash
polygraphy run model.onnx --onnxrt \
    --save-inputs inputs.json \
    --save-outputs golden_outputs.json
```

### Step 3: Attempt Layer-wise Comparison (May Fail)

Try to identify which layer introduces NaN by marking all outputs:

```bash
polygraphy run model.onnx --trt --fp16 --precision-constraints none \
    --trt-outputs mark all \
    --onnxrt --onnx-outputs mark all \
    --load-inputs inputs.json \
    --validate --fail-fast
```

**If this fails with a Myelin error, proceed to Step 4.**

### Step 4: Use Selective Output Marking (Binary Search)

Instead of marking all outputs, use a binary search approach:

```bash
# First, inspect the model to see available tensors
polygraphy inspect model model.onnx --show layers
```

This will show you all the layers and their output tensor names. Pick tensors at different
depths in the network and test them:

```bash
# Test first half of the network (replace with actual tensor names)
polygraphy run model.onnx --trt --fp16 --precision-constraints none \
    --trt-outputs output_name middle_tensor_1 middle_tensor_2 \
    --onnxrt --onnx-outputs mark all \
    --load-inputs inputs.json \
    --validate --fail-fast
```

Based on where NaN first appears, narrow down to specific layers:

```bash
# Test specific section
polygraphy run model.onnx --trt --fp16 --precision-constraints none \
    --trt-outputs suspected_layer_output \
    --onnxrt --onnx-outputs mark all \
    --load-inputs inputs.json \
    --validate --fail-fast
```

### Step 5: Use Model Reduction (Alternative Approach)

If selective marking is too tedious, use `debug reduce` to automatically find the
minimal failing subgraph:

```bash
# Sanitize the model
polygraphy surgeon sanitize model.onnx -o folded.onnx --fold-constants

# Generate layer-wise golden outputs
polygraphy run folded.onnx --onnxrt \
    --save-inputs inputs.json \
    --onnx-outputs mark all \
    --save-outputs layerwise_golden.json

# Combine inputs and outputs
polygraphy data to-input inputs.json layerwise_golden.json -o layerwise_inputs.json

# Reduce the model to find the minimal failing case
polygraphy debug reduce folded.onnx -o reduced.onnx \
    --mode=bisect \
    --load-inputs layerwise_inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 --precision-constraints none \
        --load-inputs layerwise_inputs.json \
        --validate --fail-fast
```

The `reduced.onnx` will contain the minimal subgraph that reproduces the NaN issue.

### Step 6: Apply Precision Constraints

Once you've identified the problematic layer(s), create a precision constraints script:

```python
# precision_constraints.py
import tensorrt as trt

def set_precision_constraints(network):
    """
    Set precision constraints for specific layers to FP32.
    """
    for layer_idx in range(network.num_layers):
        layer = network.get_layer(layer_idx)
        
        # Option 1: Constrain by layer name
        if "problematic_layer_name" in layer.name:
            print(f"Constraining layer {layer.name} to FP32")
            layer.precision = trt.DataType.FLOAT
            for i in range(layer.num_outputs):
                layer.set_output_type(i, trt.DataType.FLOAT)
        
        # Option 2: Constrain by layer type (e.g., all Softmax layers)
        if layer.type == trt.LayerType.SOFTMAX:
            print(f"Constraining Softmax layer {layer.name} to FP32")
            layer.precision = trt.DataType.FLOAT
            for i in range(layer.num_outputs):
                layer.set_output_type(i, trt.DataType.FLOAT)
        
        # Option 3: Constrain normalization layers
        if layer.type == trt.LayerType.NORMALIZATION:
            print(f"Constraining normalization layer {layer.name} to FP32")
            layer.precision = trt.DataType.FLOAT
            for i in range(layer.num_outputs):
                layer.set_output_type(i, trt.DataType.FLOAT)
        
        # Option 4: Constrain reduction operations
        if layer.type == trt.LayerType.REDUCE:
            print(f"Constraining reduce layer {layer.name} to FP32")
            layer.precision = trt.DataType.FLOAT
            for i in range(layer.num_outputs):
                layer.set_output_type(i, trt.DataType.FLOAT)
```

Run with the precision constraints:

```bash
polygraphy run model.onnx --trt --fp16 \
    --precision-constraints obey \
    --trt-config-script precision_constraints.py \
    --onnxrt --validate
```

### Step 7: Verify the Fix

Confirm that the NaN issue is resolved:

```bash
polygraphy run model.onnx --trt --fp16 \
    --precision-constraints obey \
    --trt-config-script precision_constraints.py \
    --onnxrt \
    --load-inputs inputs.json \
    --validate
```

If successful, you should see:
```
[I]         PASSED | Output: <output_name> is valid
```

### Step 8: Measure Performance Impact

Compare the performance of the constrained model against pure FP16:

```bash
# Pure FP16 (with NaN issues)
polygraphy run model.onnx --trt --fp16 --precision-constraints none \
    --warmup 10 --iterations 100

# FP16 with FP32 constraints (fixed)
polygraphy run model.onnx --trt --fp16 \
    --precision-constraints obey \
    --trt-config-script precision_constraints.py \
    --warmup 10 --iterations 100
```

## Workaround: Disable Myelin Optimizer

If you still want to try `--trt-outputs mark all`, you can disable the Myelin optimizer:

```bash
export TRT_DISABLE_MYELIN=1

polygraphy run model.onnx --trt --fp16 --precision-constraints none \
    --trt-outputs mark all \
    --onnxrt --onnx-outputs mark all \
    --validate --fail-fast
```

**Note**: Disabling Myelin may affect performance and is not recommended for production use.

## Common Patterns

### Pattern 1: Softmax/Exponential NaN

If NaN appears in Softmax or exponential operations, constrain them to FP32:

```python
if layer.type == trt.LayerType.SOFTMAX:
    layer.precision = trt.DataType.FLOAT
    layer.set_output_type(0, trt.DataType.FLOAT)
```

### Pattern 2: Normalization NaN

If NaN appears in LayerNorm, BatchNorm, or InstanceNorm:

```python
if layer.type == trt.LayerType.NORMALIZATION or "norm" in layer.name.lower():
    layer.precision = trt.DataType.FLOAT
    for i in range(layer.num_outputs):
        layer.set_output_type(i, trt.DataType.FLOAT)
```

### Pattern 3: Reduction NaN

If NaN appears in Sum, Mean, or other reduction operations:

```python
if layer.type == trt.LayerType.REDUCE:
    layer.precision = trt.DataType.FLOAT
    layer.set_output_type(0, trt.DataType.FLOAT)
```

## Tips and Best Practices

1. **Start with FP32 validation**: Always verify your model works in FP32 before debugging FP16 issues
2. **Use real input data**: Random data may not trigger the same numerical issues
3. **Be selective with constraints**: Only constrain layers that need FP32 to minimize performance impact
4. **Document your findings**: Keep track of which layers cause NaN for future reference
5. **Consider model retraining**: If too many layers need FP32, consider retraining with better numerical stability

## Further Reading

- [Debugging FP16 NaN Issues (How-To Guide)](../../../../how-to/debug_fp16_nan_issues.md)
- [Debugging TensorRT Accuracy Issues](../../../../how-to/debug_accuracy.md)
- [Working With Reduced Precision](../../../../how-to/work_with_reduced_precision.md)
- [Checking for NaN/Inf](../07_checking_nan_inf/)
- [Adding Precision Constraints](../08_adding_precision_constraints/)
- [Reducing Failing ONNX Models](../../debug/02_reducing_failing_onnx_models/)
