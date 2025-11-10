# Debugging FP16 NaN Outputs

## Introduction

This example demonstrates how to debug NaN (Not a Number) issues that can occur when running models
with FP16 precision in TensorRT. We'll walk through the complete debugging workflow, including
what to do when `--trt-outputs mark all` fails with Myelin optimizer errors.

## The Problem

When running models with FP16 precision, you may encounter NaN values in outputs due to:
- Numerical overflow/underflow (FP16 has limited dynamic range)
- Invalid operations (division by zero, etc.)
- Accumulation errors in operations like MatMul or Convolution

Additionally, attempting to debug with `--trt-outputs mark all` may fail with errors like:
```
[E] Error Code 2: Internal Error ([ShapeHostToDeviceCopy 0] requires bool or uint8 I/O 
    but node can not be handled by Myelin. Operation is not supported.)
```

This occurs because marking all outputs can disable layer fusion and create incompatibilities
with TensorRT's Myelin optimizer.

## Running The Example

We'll use a simple model that demonstrates FP16 numerical issues. The model includes
operations that are sensitive to FP16's limited precision.

### Step 1: Initial Validation

First, verify that the model works correctly in FP32:

```bash
polygraphy run model.onnx --trt --onnxrt --validate
```

Then test with FP16 to reproduce the NaN issue:

```bash
polygraphy run model.onnx --trt --fp16 --precision-constraints none \
    --onnxrt --validate --fail-fast -v
```

You should see output indicating NaN values were detected:
<!-- Polygraphy Test: Ignore Start -->
```
[E]         NaN Detected | One or more NaNs were encountered in this output
[I]         Note: Use -vv or set logging verbosity to EXTRA_VERBOSE to display locations of NaNs
```
<!-- Polygraphy Test: Ignore End -->

For more detailed information about where NaNs occur, use `-vv`:

```bash
polygraphy run model.onnx --trt --fp16 --precision-constraints none \
    --onnxrt --validate --fail-fast -vv
```

### Step 2: Generate Golden Outputs

Create reference outputs using ONNX-Runtime (which runs in FP32):

```bash
polygraphy run model.onnx --onnxrt \
    --save-inputs inputs.json \
    --save-outputs golden_outputs.json
```

### Step 3: Attempt Layer-wise Comparison

Try to identify the problematic layer by marking all outputs:

```bash
polygraphy run model.onnx --trt --fp16 --precision-constraints none \
    --trt-outputs mark all \
    --onnxrt --onnx-outputs mark all \
    --load-inputs inputs.json \
    --validate --fail-fast
```

**If this command fails with a Myelin error**, proceed to Step 4 for alternative approaches.

### Step 4: Alternative Debugging - Selective Output Marking

When `mark all` fails, use a binary search approach with selective output marking:

```bash
# First, inspect the model to see available tensors
polygraphy inspect model model.onnx --show layers
```

Then mark specific intermediate outputs to narrow down the problem:

```bash
# Example: Mark outputs at different points in the network
polygraphy run model.onnx --trt --fp16 --precision-constraints none \
    --trt-outputs output middle_tensor_1 middle_tensor_2 \
    --onnxrt --onnx-outputs output middle_tensor_1 middle_tensor_2 \
    --load-inputs inputs.json \
    --validate --fail-fast
```

Use binary search logic:
- If NaN appears in `middle_tensor_1`, the problem is in the first half
- If `middle_tensor_1` is OK but `middle_tensor_2` has NaN, the problem is between them
- Continue narrowing until you identify the specific problematic layer

### Step 5: Alternative Debugging - Model Reduction

Use `debug reduce` to automatically find the minimal failing subgraph:

```bash
# Step 1: Sanitize the model
polygraphy surgeon sanitize model.onnx -o folded.onnx --fold-constants

# Step 2: Generate layer-wise golden outputs
polygraphy run folded.onnx --onnxrt \
    --save-inputs inputs.json \
    --onnx-outputs mark all \
    --save-outputs layerwise_golden.json

# Step 3: Combine inputs and outputs
polygraphy data to-input inputs.json layerwise_golden.json -o layerwise_inputs.json

# Step 4: Reduce the model (bisect mode)
polygraphy debug reduce folded.onnx -o reduced.onnx \
    --mode=bisect \
    --load-inputs layerwise_inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 --precision-constraints none \
        --load-inputs layerwise_inputs.json \
        --load-outputs layerwise_golden.json \
        --validate --atol 1e-3 --rtol 1e-3

# Step 5: Further refine (linear mode)
polygraphy debug reduce reduced.onnx -o final_reduced.onnx \
    --mode=linear \
    --load-inputs layerwise_inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 --precision-constraints none \
        --load-inputs layerwise_inputs.json \
        --load-outputs layerwise_golden.json \
        --validate --atol 1e-3 --rtol 1e-3

# Inspect the final reduced model
polygraphy inspect model final_reduced.onnx --show layers
```

### Step 6: Apply Precision Constraints

Once you've identified the problematic layer(s), create a precision constraints script:

Create `precision_constraints.py`:
```python
from polygraphy.backend.trt import network_from_onnx_path
from polygraphy import func
import tensorrt as trt

@func.extend(network_from_onnx_path("model.onnx"))
def set_precision_constraints(builder, network):
    """
    Set specific layers to FP32 to avoid NaN issues.
    Replace layer names with the actual problematic layers identified.
    """
    problematic_layers = [
        "problematic_layer_name",  # Replace with actual layer name
        # Add more layer names as needed
    ]
    
    for layer in network:
        if layer.name in problematic_layers:
            layer.precision = trt.DataType.FLOAT
            # Also set output type to FP32
            for i in range(layer.num_outputs):
                layer.set_output_type(i, trt.DataType.FLOAT)
            print(f"[INFO] Set {layer.name} to FP32 precision")
    
    return builder, network
```

Then run with precision constraints:

```bash
polygraphy run model.onnx --trt --fp16 \
    --precision-constraints obey \
    --layer-precisions-script precision_constraints.py \
    --onnxrt \
    --validate \
    --atol 1e-3 --rtol 1e-3
```

Alternatively, use the `--layer-precisions` flag directly:

```bash
polygraphy run model.onnx --trt --fp16 \
    --precision-constraints obey \
    --layer-precisions problematic_layer_name:float32 \
    --onnxrt \
    --validate \
    --atol 1e-3 --rtol 1e-3
```

### Step 7: Verify the Fix

Confirm that NaN values are eliminated and accuracy is acceptable:

```bash
# Final validation with precision constraints
polygraphy run model.onnx --trt --fp16 \
    --precision-constraints obey \
    --layer-precisions-script precision_constraints.py \
    --onnxrt \
    --validate \
    --atol 1e-3 --rtol 1e-3

# Save the engine for deployment
polygraphy convert model.onnx -o model_fp16_fixed.engine \
    --fp16 \
    --precision-constraints obey \
    --layer-precisions-script precision_constraints.py
```

## Additional Techniques

### Using TF32 as an Alternative

If constraining too many layers to FP32 impacts performance, try TF32:

```bash
polygraphy run model.onnx --trt --tf32 --onnxrt --validate
```

TF32 provides better numerical stability than FP16 while still offering performance benefits.

### Comparing Against FP16 ONNX Model

To determine if the issue is TensorRT-specific or inherent to FP16:

```bash
# Convert model to FP16
polygraphy convert model.onnx -o model_fp16.onnx --fp-to-fp16

# Test with ONNX-Runtime
polygraphy run model_fp16.onnx --onnxrt --validate
```

If ONNX-Runtime also produces NaNs, the model itself needs modifications.

### Saving Outputs for Offline Analysis

Save intermediate outputs for detailed analysis:

```bash
# Save FP16 outputs
polygraphy run model.onnx --trt --fp16 \
    --trt-outputs output intermediate1 intermediate2 \
    --save-outputs fp16_outputs.json

# Save FP32 reference outputs
polygraphy run model.onnx --trt \
    --trt-outputs output intermediate1 intermediate2 \
    --save-outputs fp32_outputs.json

# Compare offline
polygraphy run --load-outputs fp16_outputs.json fp32_outputs.json
```

## Common Patterns

### Pattern 1: Exponential Operations

Layers with `exp`, `log`, or `pow` operations often cause NaN in FP16.

**Solution**: Constrain these layers to FP32.

### Pattern 2: Normalization Layers

LayerNorm, InstanceNorm, and BatchNorm can produce NaN if epsilon is too small.

**Solution**: 
- Constrain normalization layers to FP32
- Ensure epsilon >= 1e-5 in the model

### Pattern 3: Large Matrix Multiplications

MatMul and Convolution with large accumulations can overflow in FP16.

**Solution**: Constrain accumulation layers to FP32 or use TF32.

### Pattern 4: Division Operations

Division by small numbers can produce Inf, which propagates to NaN.

**Solution**: Constrain division layers to FP32.

## Summary

This example demonstrated:
1. How to validate and identify NaN issues in FP16
2. Why `--trt-outputs mark all` may fail (Myelin errors)
3. Alternative debugging strategies:
   - Binary search with selective output marking
   - Automated model reduction with `debug reduce`
   - Manual subgraph extraction
4. How to apply precision constraints to fix NaN issues
5. Verification and validation of the fix

## See Also

- [Debugging FP16 NaN Issues (How-To Guide)](../../../../how-to/debug_fp16_nan_issues.md) - Comprehensive guide
- [Debugging TensorRT Accuracy Issues](../../../../how-to/debug_accuracy.md) - General debugging workflow
- [Working With Reduced Precision](../../../../how-to/work_with_reduced_precision.md) - FP16/TF32/INT8 best practices
- [Checking for Intermediate NaN or Infinities](../07_checking_nan_inf/) - Using `--validate` flag
- [Reducing Failing ONNX Models](../../../debug/02_reducing_failing_onnx_models/) - Model reduction techniques
- [Adding Precision Constraints](../08_adding_precision_constraints/) - Precision constraint examples
