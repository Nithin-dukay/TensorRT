# Debugging FP16 NaN Outputs

## Introduction

This example demonstrates how to debug NaN (Not a Number) values that appear when running
models with FP16 precision in TensorRT. This is a common issue when converting FP32 models
to FP16, as FP16 has a more limited dynamic range.

## The Problem

When you run a model with FP16 precision and encounter NaN values:

```bash
polygraphy run model.onnx --trt --fp16 --precision-constraints none \
    --data-loader-script loader.py --validate --fail-fast
```

You might see output like:

<!-- Polygraphy Test: Ignore Start -->
```
[I] Output Validation | Runners: ['trt-runner-N0-06/30/25-19:45:22']
[I]     trt-runner-N0-06/30/25-19:45:22     | Validating output: pred_multipath (check_inf=True, check_nan=True)
[I]         mean=nan, std-dev=nan, var=nan, median=nan, min=nan at (0, 0, 0, 0), max=nan at (0, 0, 0, 0)
[E]         NaN Detected | One or more NaNs were encountered in this output
[E]         FAILED | Errors detected in output: pred_multipath
```
<!-- Polygraphy Test: Ignore End -->

## Debugging Approaches

### Approach 1: Layer-wise Comparison (When It Works)

The most straightforward approach is to compare layer-wise outputs between ONNX-Runtime and TensorRT:

```bash
polygraphy run model.onnx --trt --fp16 --onnxrt \
    --trt-outputs mark all \
    --onnx-outputs mark all \
    --data-loader-script loader.py \
    --validate --fail-fast -v
```

This will show you exactly which layer first produces NaN values.

**However**, this approach may fail with a Myelin optimizer error:

<!-- Polygraphy Test: Ignore Start -->
```
[E] 2: [myelinBuilderUtils.cpp::operator()::751] Error Code 2: Internal Error 
([ShapeHostToDeviceCopy 0] requires bool or uint8 I/O but node can not be handled by Myelin. 
Operation is not supported.)
```
<!-- Polygraphy Test: Ignore End -->

If you encounter this error, proceed to Approach 2.

### Approach 2: Model Reduction (When Layer-wise Fails)

When `--trt-outputs mark all` causes Myelin errors, use model reduction to isolate the problem:

#### Step 1: Sanitize the model

```bash
polygraphy surgeon sanitize model.onnx -o folded.onnx \
    --fold-constants \
    --override-input-shapes input_name:[1,3,224,224]
```

#### Step 2: Generate golden outputs with FP32

```bash
polygraphy run folded.onnx --trt \
    --data-loader-script loader.py \
    --save-inputs inputs.json \
    --save-outputs golden_outputs.json
```

Or use ONNX-Runtime if you prefer:

```bash
polygraphy run folded.onnx --onnxrt \
    --data-loader-script loader.py \
    --save-inputs inputs.json \
    --save-outputs golden_outputs.json
```

#### Step 3: Verify FP16 still produces NaN

```bash
polygraphy run folded.onnx --trt --fp16 --precision-constraints none \
    --load-inputs inputs.json \
    --validate --fail-fast
```

#### Step 4: Use debug reduce to find the problematic subgraph

```bash
polygraphy debug reduce folded.onnx -o reduced.onnx \
    --mode=bisect \
    --load-inputs inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 --precision-constraints none \
        --load-inputs inputs.json \
        --validate --fail-fast
```

This command:
- Iteratively creates smaller subgraphs of your model
- Tests each subgraph with the `--check` command
- Stops when it finds the smallest subgraph that still produces NaN

#### Step 5: Further refine with linear mode

```bash
polygraphy debug reduce reduced.onnx -o minimal.onnx \
    --mode=linear \
    --load-inputs inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 --precision-constraints none \
        --load-inputs inputs.json \
        --validate --fail-fast
```

#### Step 6: Inspect the minimal failing model

```bash
polygraphy inspect model minimal.onnx --show layers
```

This will show you the exact layers causing the NaN issue.

### Approach 3: Incremental Output Marking

Instead of marking all outputs at once, mark them incrementally:

```bash
# First, get a list of all tensors
polygraphy inspect model model.onnx --show layers > layers.txt

# Then mark outputs incrementally
polygraphy run model.onnx --trt --fp16 --onnxrt \
    --trt-outputs tensor1 tensor2 tensor3 \
    --onnx-outputs tensor1 tensor2 tensor3 \
    --data-loader-script loader.py \
    --validate --fail-fast
```

Gradually add more tensor names until you find where NaN first appears.

## Fixing the Issue

Once you've identified the problematic layer(s), you have several options:

### Option 1: Constrain Specific Layers to FP32

Create a precision constraints script `precision_constraints.py`:

```python
from polygraphy.backend.trt import CreateConfig
from polygraphy import func
import tensorrt as trt

@func.extend(CreateConfig())
def set_precision_constraints(config, network):
    # List of layer names that should run in FP32
    fp32_layers = [
        "problematic_layer_name",
    ]
    
    for layer_idx in range(network.num_layers):
        layer = network.get_layer(layer_idx)
        if layer.name in fp32_layers:
            # Force this layer to run in FP32
            layer.precision = trt.DataType.FLOAT
            layer.set_output_type(0, trt.DataType.FLOAT)
            print(f"Constraining {layer.name} to FP32")
    
    return config
```

Then run with the constraints:

```bash
polygraphy run model.onnx --trt --fp16 \
    --trt-config-script precision_constraints.py \
    --data-loader-script loader.py \
    --validate
```

### Option 2: Use Layer Precision Flags

For simpler cases, use the built-in layer precision flags:

```bash
polygraphy run model.onnx --trt --fp16 \
    --precision-constraints obey \
    --layer-precisions problematic_layer:fp32 \
    --data-loader-script loader.py \
    --validate
```

### Option 3: Check if It's an FP16 Limitation

Determine if the issue is TensorRT-specific or inherent to FP16:

```bash
# Convert model to FP16
polygraphy surgeon sanitize model.onnx \
    --fold-constants \
    --convert-to-fp16 \
    -o model_fp16.onnx

# Run with ONNX-Runtime
polygraphy run model_fp16.onnx --onnxrt \
    --data-loader-script loader.py \
    --validate
```

If ONNX-Runtime also produces NaN, the model needs architectural changes or retraining.

## Complete Example Workflow

Here's a complete workflow from problem to solution:

```bash
# 1. Verify the issue
polygraphy run model.onnx --trt --fp16 --precision-constraints none \
    --data-loader-script loader.py --validate --fail-fast

# 2. Try layer-wise comparison (may fail)
polygraphy run model.onnx --trt --fp16 --onnxrt \
    --trt-outputs mark all --onnx-outputs mark all \
    --data-loader-script loader.py --validate --fail-fast -v

# 3. If step 2 fails, prepare for model reduction
polygraphy surgeon sanitize model.onnx -o folded.onnx --fold-constants

# 4. Generate golden outputs
polygraphy run folded.onnx --trt \
    --data-loader-script loader.py \
    --save-inputs inputs.json --save-outputs golden.json

# 5. Reduce the model to find the problem
polygraphy debug reduce folded.onnx -o reduced.onnx --mode=bisect \
    --load-inputs inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --precision-constraints none --load-inputs inputs.json --validate --fail-fast

polygraphy debug reduce reduced.onnx -o minimal.onnx --mode=linear \
    --load-inputs inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --precision-constraints none --load-inputs inputs.json --validate --fail-fast

# 6. Inspect the problematic layers
polygraphy inspect model minimal.onnx --show layers

# 7. Create precision constraints script (precision_constraints.py)
# (See Option 1 above for the script content)

# 8. Run with constraints
polygraphy run model.onnx --trt --fp16 \
    --trt-config-script precision_constraints.py \
    --data-loader-script loader.py \
    --validate

# 9. Verify accuracy against reference
polygraphy run model.onnx --trt --fp16 --onnxrt \
    --trt-config-script precision_constraints.py \
    --data-loader-script loader.py \
    --atol 1e-2 --rtol 1e-2
```

## Understanding the Myelin Error

The Myelin optimizer error occurs because:

1. **Layer Fusion**: TensorRT normally fuses multiple layers together for optimization
2. **Marking All Outputs**: When you mark all tensors as outputs, it prevents layer fusion
3. **Myelin Constraints**: The Myelin optimizer has specific requirements for data types and operations
4. **Conflict**: Preventing fusion can expose operations that Myelin cannot handle

**Solutions**:
- Use model reduction instead of marking all outputs
- Mark outputs incrementally to avoid the problematic fusion patterns
- Use the `debug reduce` approach which doesn't require marking all outputs

## Common Causes of FP16 NaN

1. **Exponential operations**: `exp()` with large inputs exceeds FP16 range (max ~65,504)
2. **Division by small numbers**: Can cause overflow in FP16
3. **Logarithms**: `log()` of very small numbers or negative values
4. **Large activations**: Values exceeding FP16's maximum representable value
5. **Softmax with large logits**: Can overflow during exponentiation

## Tips and Best Practices

1. **Start with FP32 validation**: Always verify your model works in FP32 first
2. **Use real input data**: Random data may trigger edge cases not seen in practice
3. **Check ONNX-Runtime FP16**: Helps determine if it's a TensorRT issue or FP16 limitation
4. **Minimize FP32 layers**: For performance, constrain only the necessary layers to FP32
5. **Consider model modifications**: Sometimes architectural changes are needed for FP16

## Further Reading

- [Debugging FP16 NaN Issues (Comprehensive Guide)](../../../../how-to/debug_fp16_nan_issues.md)
- [Debugging TensorRT Accuracy Issues](../../../../how-to/debug_accuracy.md)
- [Working With Reduced Precision](../../../../how-to/work_with_reduced_precision.md)
- [Reducing Failing ONNX Models](../../debug/02_reducing_failing_onnx_models)
- [Checking for Intermediate NaN or Infinities](../07_checking_nan_inf)
- [TensorRT Developer Guide - FP16](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#working-with-fp16)
