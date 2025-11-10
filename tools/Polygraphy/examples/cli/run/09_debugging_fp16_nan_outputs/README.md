# Debugging FP16 NaN Outputs

## Introduction

This example demonstrates how to debug NaN (Not a Number) outputs that occur when running
models with FP16 precision in TensorRT. This is a common issue because FP16 has a much
smaller dynamic range than FP32 (±65,504 vs ±3.4×10³⁸), which can lead to numerical
overflow or underflow.

## The Problem

When you run a model with FP16 precision and encounter NaN outputs:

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

### Approach 1: Layer-wise Comparison (Try This First)

The most direct way to find which layer produces NaN is to compare layer-wise outputs:

```bash
polygraphy run model.onnx --trt --fp16 --onnxrt \
    --trt-outputs mark all \
    --onnx-outputs mark all \
    --data-loader-script loader.py \
    --validate --fail-fast -v
```

This will show you exactly which layer first produces NaN values.

**However**, you might encounter a Myelin optimizer error:
<!-- Polygraphy Test: Ignore Start -->
```
[E] 2: [myelinBuilderUtils.cpp::operator()::751] Error Code 2: Internal Error 
([ShapeHostToDeviceCopy 0] requires bool or uint8 I/O but node can not be handled by Myelin. 
Operation is not supported.)
[!] Invalid Engine. Please ensure the engine was built correctly
```
<!-- Polygraphy Test: Ignore End -->

This error occurs because marking all outputs as network outputs can disable TensorRT's
layer fusion optimizations, which may cause the Myelin optimizer to fail on certain operations.

If you encounter this error, proceed to Approach 2.

### Approach 2: Model Reduction (When Layer-wise Fails)

When `--trt-outputs mark all` causes Myelin errors, use the `debug reduce` subtool to
iteratively reduce the model and find the problematic subgraph.

#### Step 1: Prepare the model

First, sanitize the model by folding constants and freezing shapes:

```bash
polygraphy surgeon sanitize model.onnx -o folded.onnx --fold-constants \
    --override-input-shapes input0:[1,3,224,224] input1:[1,3,224,224]
```

#### Step 2: Generate golden outputs

Run the model with ONNX-Runtime to generate reference outputs for all layers:

```bash
polygraphy run folded.onnx --onnxrt \
    --data-loader-script loader.py \
    --save-inputs inputs.json \
    --onnx-outputs mark all \
    --save-outputs layerwise_golden.json
```

#### Step 3: Create layerwise inputs

Combine the inputs and golden outputs into a single file:

```bash
polygraphy data to-input inputs.json layerwise_golden.json \
    -o layerwise_inputs.json
```

This is necessary because when `debug reduce` creates subgraphs, it needs to know
what input values to use for intermediate tensors.

#### Step 4: Run debug reduce in bisect mode

Use binary search to quickly narrow down the failing region:

```bash
polygraphy debug reduce folded.onnx -o reduced.onnx \
    --mode=bisect \
    --load-inputs layerwise_inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --load-inputs layerwise_inputs.json \
        --validate --fail-fast
```

This will:
- Create progressively smaller subgraphs
- Test each subgraph with TensorRT FP16
- Stop when it finds the smallest failing subgraph

#### Step 5: Refine with linear mode

Further reduce the model by removing one layer at a time:

```bash
polygraphy debug reduce reduced.onnx -o final_reduced.onnx \
    --mode=linear \
    --load-inputs layerwise_inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --load-inputs layerwise_inputs.json \
        --validate --fail-fast
```

#### Step 6: Inspect the problematic layers

```bash
polygraphy inspect model final_reduced.onnx --show layers
```

This will show you the specific layer(s) causing the NaN issue.

### Approach 3: Incremental Output Marking

If you want to avoid the full model reduction process, you can manually mark outputs
incrementally to narrow down the problem:

```bash
# First, get a list of all tensor names
polygraphy inspect model model.onnx --show layers > layers.txt

# Then mark outputs incrementally
polygraphy run model.onnx --trt --fp16 --onnxrt \
    --trt-outputs tensor1 tensor2 tensor3 tensor4 tensor5 \
    --onnx-outputs tensor1 tensor2 tensor3 tensor4 tensor5 \
    --data-loader-script loader.py \
    --validate --fail-fast
```

Keep adding more tensor names until you find where the NaN first appears.

## Fixing the Issue

Once you've identified the problematic layer(s), you have several options:

### Option 1: Precision Constraints

Force the problematic layer to run in FP32. Create a file `precision_constraints.py`:

```python
from polygraphy.backend.trt import CreateConfig
from polygraphy import func
import tensorrt as trt

@func.extend(CreateConfig())
def set_precision_constraints(config, network):
    # Replace with your actual problematic layer names
    fp32_layers = [
        "problematic_layer_name",
    ]
    
    for layer_idx in range(network.num_layers):
        layer = network.get_layer(layer_idx)
        if layer.name in fp32_layers:
            # Force this layer to run in FP32
            layer.precision = trt.DataType.FLOAT
            for i in range(layer.num_outputs):
                layer.set_output_type(i, trt.DataType.FLOAT)
            print(f"Constraining {layer.name} to FP32")
    
    return config
```

Then run:

```bash
polygraphy run model.onnx --trt --fp16 \
    --trt-config-script precision_constraints.py \
    --data-loader-script loader.py \
    --validate
```

### Option 2: Constrain by Layer Type

If certain layer types consistently cause issues, constrain all of them:

```python
@func.extend(CreateConfig())
def set_precision_constraints(config, network):
    # Common problematic layer types in FP16
    fp32_layer_types = [
        trt.LayerType.SOFTMAX,
        trt.LayerType.REDUCE,
        # Add other types as needed
    ]
    
    for layer_idx in range(network.num_layers):
        layer = network.get_layer(layer_idx)
        if layer.type in fp32_layer_types:
            layer.precision = trt.DataType.FLOAT
            for i in range(layer.num_outputs):
                layer.set_output_type(i, trt.DataType.FLOAT)
    
    return config
```

### Option 3: Verify Against ONNX-Runtime FP16

Check if the issue is TensorRT-specific or inherent to FP16:

```bash
# Convert model to FP16
polygraphy convert model.onnx -o model_fp16.onnx --fp-to-fp16

# Test with ONNX-Runtime
polygraphy run model_fp16.onnx --onnxrt \
    --data-loader-script loader.py \
    --validate
```

If ONNX-Runtime FP16 also produces NaN, the model needs modifications or
quantization-aware training to work properly in FP16.

## Complete Example Workflow

Here's a complete workflow from problem to solution:

```bash
# 1. Verify the issue
polygraphy run model.onnx --trt --fp16 \
    --data-loader-script loader.py --validate --fail-fast

# 2. Try layer-wise comparison
polygraphy run model.onnx --trt --fp16 --onnxrt \
    --trt-outputs mark all --onnx-outputs mark all \
    --data-loader-script loader.py --validate --fail-fast -v

# 3. If Myelin error, use model reduction
polygraphy surgeon sanitize model.onnx -o folded.onnx --fold-constants

polygraphy run folded.onnx --onnxrt \
    --data-loader-script loader.py \
    --save-inputs inputs.json \
    --onnx-outputs mark all \
    --save-outputs layerwise_golden.json

polygraphy data to-input inputs.json layerwise_golden.json \
    -o layerwise_inputs.json

polygraphy debug reduce folded.onnx -o reduced.onnx --mode=bisect \
    --load-inputs layerwise_inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --load-inputs layerwise_inputs.json --validate --fail-fast

polygraphy debug reduce reduced.onnx -o final_reduced.onnx --mode=linear \
    --load-inputs layerwise_inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --load-inputs layerwise_inputs.json --validate --fail-fast

# 4. Inspect the reduced model
polygraphy inspect model final_reduced.onnx --show layers

# 5. Create precision constraints script (precision_constraints.py)
# See examples above

# 6. Test the fix
polygraphy run model.onnx --trt --fp16 \
    --trt-config-script precision_constraints.py \
    --data-loader-script loader.py \
    --validate

# 7. Verify accuracy
polygraphy run model.onnx --trt --fp16 --onnxrt \
    --trt-config-script precision_constraints.py \
    --data-loader-script loader.py
```

## Common Causes of FP16 NaN

1. **Softmax/LogSoftmax**: Large exponentials can overflow in FP16
2. **Normalization layers**: Small epsilon values or large variances
3. **Division operations**: Division by very small numbers
4. **Exponential operations**: exp() of large values
5. **Large activations**: Intermediate values exceeding FP16 range

## Tips

- Always start with `--validate --fail-fast` to catch NaN early
- Use `-v` or `-vv` for more detailed output during debugging
- Save inputs with `--save-inputs` to ensure reproducibility
- Consider using `--precision-constraints obey` instead of `none` for better stability
- Check if the model was trained with FP16 or mixed precision

## Further Reading

- [Debugging FP16 NaN Issues (How-To Guide)](../../../../how-to/debug_fp16_nan_issues.md)
- [Debugging TensorRT Accuracy Issues](../../../../how-to/debug_accuracy.md)
- [Working With Reduced Precision](../../../../how-to/work_with_reduced_precision.md)
- [Reducing Failing ONNX Models](../../../debug/02_reducing_failing_onnx_models)
- [Adding Precision Constraints](../08_adding_precision_constraints)
- [Checking for NaN/Inf](../07_checking_nan_inf)
