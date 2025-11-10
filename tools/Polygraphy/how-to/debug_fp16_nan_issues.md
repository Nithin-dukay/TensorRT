# Debugging FP16 NaN Issues in TensorRT

## Introduction

When running models with FP16 precision in TensorRT, you may encounter NaN (Not a Number) values in the outputs. This guide provides a systematic approach to debugging such issues using Polygraphy.

NaN values in FP16 can occur due to:
- **Numerical overflow/underflow**: FP16 has a smaller dynamic range than FP32 (max ~65,504 vs ~3.4×10³⁸)
- **Invalid operations**: Division by zero, square root of negative numbers, etc.
- **Accumulation errors**: Repeated operations on small values can lead to precision loss
- **Layer fusion side effects**: Optimized fused operations may behave differently than separate operations

## Quick Diagnosis

First, verify that the NaN issue is specific to FP16 by comparing against FP32:

```bash
# Run with FP32 (default)
polygraphy run model.onnx --trt --onnxrt --data-loader-script loader.py --validate

# Run with FP16
polygraphy run model.onnx --trt --fp16 --onnxrt --data-loader-script loader.py --validate --fail-fast
```

If FP32 works but FP16 produces NaNs, continue with this guide.

## Debugging Workflow

### Step 1: Validate Outputs and Identify NaN Locations

Use the `--validate` flag to check for NaN/Inf values:

```bash
polygraphy run model.onnx --trt --fp16 --precision-constraints none \
    --data-loader-script loader.py -v --validate --fail-fast
```

The output will show which tensors contain NaN values. Use `-vv` for more detailed information:

```bash
polygraphy run model.onnx --trt --fp16 --precision-constraints none \
    --data-loader-script loader.py -vv --validate --fail-fast
```

This will display the exact locations of NaN values in the output tensors.

### Step 2: Compare Against ONNX-Runtime (FP32 Reference)

Generate golden outputs using ONNX-Runtime (which runs in FP32 by default):

```bash
# Generate golden outputs
polygraphy run model.onnx --onnxrt \
    --data-loader-script loader.py \
    --save-inputs inputs.json \
    --save-outputs golden_outputs.json
```

Then compare TensorRT FP16 outputs against the golden outputs:

```bash
polygraphy run model.onnx --trt --fp16 --precision-constraints none \
    --load-inputs inputs.json \
    --load-outputs golden_outputs.json \
    --validate
```

### Step 3: Attempt Layer-wise Comparison (If Possible)

Try to identify which layer first introduces NaN values by marking all outputs:

```bash
polygraphy run model.onnx --trt --fp16 --precision-constraints none \
    --trt-outputs mark all \
    --onnxrt --onnx-outputs mark all \
    --data-loader-script loader.py \
    --validate --fail-fast
```

**Important**: This approach may fail with errors like:
```
[E] Error Code 2: Internal Error ([ShapeHostToDeviceCopy 0] requires bool or uint8 I/O 
    but node can not be handled by Myelin. Operation is not supported.)
```

This error occurs because marking all outputs can:
- Disable TensorRT's layer fusion optimizations
- Create incompatibilities with the Myelin optimizer
- Change the execution graph in ways that prevent certain optimizations

**If this fails, proceed to Step 4 for alternative approaches.**

### Step 4: Alternative Debugging Strategies

When `--trt-outputs mark all` fails, use these alternative approaches:

#### Option A: Binary Search with Selective Output Marking

Instead of marking all outputs, selectively mark intermediate outputs to narrow down the problematic layer:

```bash
# First, inspect the model to see available tensors
polygraphy inspect model model.onnx --show layers

# Mark only specific intermediate outputs (replace with actual tensor names)
polygraphy run model.onnx --trt --fp16 --precision-constraints none \
    --trt-outputs output1 output2 intermediate_tensor_1 \
    --onnxrt --onnx-outputs output1 output2 intermediate_tensor_1 \
    --data-loader-script loader.py \
    --validate --fail-fast
```

Use a binary search approach:
1. Mark outputs at the middle of the network
2. If NaN appears, the problem is in the first half; otherwise, it's in the second half
3. Repeat until you isolate the problematic layer

#### Option B: Use Model Reduction

Reduce the model to find the minimal failing subgraph:

```bash
# Step 1: Sanitize and fold constants
polygraphy surgeon sanitize model.onnx -o folded.onnx --fold-constants

# Step 2: Generate layer-wise golden outputs with ONNX-Runtime
polygraphy run folded.onnx --onnxrt \
    --save-inputs inputs.json \
    --onnx-outputs mark all \
    --save-outputs layerwise_golden.json

# Step 3: Combine inputs and outputs for reduction
polygraphy data to-input inputs.json layerwise_golden.json -o layerwise_inputs.json

# Step 4: Reduce the model to find the minimal failing case
polygraphy debug reduce folded.onnx -o reduced.onnx \
    --mode=bisect \
    --load-inputs layerwise_inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 --precision-constraints none \
        --load-inputs layerwise_inputs.json \
        --load-outputs layerwise_golden.json \
        --validate --atol 1e-3 --rtol 1e-3

# Step 5: Further refine with linear mode
polygraphy debug reduce reduced.onnx -o final_reduced.onnx \
    --mode=linear \
    --load-inputs layerwise_inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 --precision-constraints none \
        --load-inputs layerwise_inputs.json \
        --load-outputs layerwise_golden.json \
        --validate --atol 1e-3 --rtol 1e-3
```

#### Option C: Extract and Test Subgraphs Manually

Manually extract suspected problematic sections:

```bash
# Inspect model to identify layer boundaries
polygraphy inspect model model.onnx --show layers

# Extract a subgraph (replace tensor names with actual values)
polygraphy surgeon extract model.onnx -o subgraph.onnx \
    --inputs input_tensor_name \
    --outputs suspected_output_tensor

# Test the subgraph
polygraphy run subgraph.onnx --trt --fp16 --onnxrt \
    --data-loader-script loader.py \
    --validate
```

### Step 5: Apply Precision Constraints

Once you've identified the problematic layer(s), constrain them to FP32:

```bash
# Create a precision constraints script (precision_constraints.py)
# See example below

polygraphy run model.onnx --trt --fp16 \
    --precision-constraints obey \
    --layer-precisions-script precision_constraints.py \
    --onnxrt \
    --data-loader-script loader.py \
    --validate
```

**Example precision_constraints.py**:
```python
from polygraphy.backend.trt import network_from_onnx_path
from polygraphy import func
import tensorrt as trt

@func.extend(network_from_onnx_path("model.onnx"))
def set_precision_constraints(builder, network):
    # Set specific layers to FP32
    for layer in network:
        # Replace with actual layer names from inspection
        if layer.name in ["problematic_layer_1", "problematic_layer_2"]:
            layer.precision = trt.DataType.FLOAT
            layer.set_output_type(0, trt.DataType.FLOAT)
            print(f"Set {layer.name} to FP32")
    
    return builder, network
```

Alternatively, use the `--layer-precisions` flag directly:

```bash
polygraphy run model.onnx --trt --fp16 \
    --precision-constraints obey \
    --layer-precisions layer_name:float32 another_layer:float32 \
    --onnxrt \
    --data-loader-script loader.py \
    --validate
```

### Step 6: Verify the Fix

After applying precision constraints, verify that:
1. NaN values are eliminated
2. Accuracy is acceptable
3. Performance is still within requirements

```bash
# Final validation
polygraphy run model.onnx --trt --fp16 \
    --precision-constraints obey \
    --layer-precisions-script precision_constraints.py \
    --onnxrt \
    --data-loader-script loader.py \
    --validate \
    --atol 1e-3 --rtol 1e-3
```

## Common Patterns and Solutions

### Pattern 1: Exponential/Logarithm Operations

**Symptom**: NaN in layers with exp, log, pow operations

**Solution**: Constrain these layers to FP32 or add input clamping in the model

### Pattern 2: Normalization Layers

**Symptom**: NaN in LayerNorm, InstanceNorm, or BatchNorm layers

**Solution**: 
- Constrain normalization layers to FP32
- Ensure epsilon values are appropriate for FP16 (typically >= 1e-5)

### Pattern 3: Large Accumulations

**Symptom**: NaN in MatMul, Convolution, or Reduce operations with large input dimensions

**Solution**:
- Constrain accumulation layers to FP32
- Consider using TF32 instead of FP16 for better numeric stability

### Pattern 4: Division Operations

**Symptom**: NaN in Div layers or layers with reciprocal operations

**Solution**:
- Constrain division layers to FP32
- Add small epsilon to denominators in the model

## Advanced Techniques

### Using TF32 as a Middle Ground

TF32 provides better numeric stability than FP16 while still offering performance benefits:

```bash
polygraphy run model.onnx --trt --tf32 \
    --onnxrt \
    --data-loader-script loader.py \
    --validate
```

### Comparing FP16 ONNX Model

Convert the model to FP16 and test with ONNX-Runtime to determine if the issue is TensorRT-specific:

```bash
# Convert model to FP16
polygraphy convert model.onnx -o model_fp16.onnx --fp-to-fp16

# Test with ONNX-Runtime
polygraphy run model_fp16.onnx --onnxrt \
    --data-loader-script loader.py \
    --validate
```

If ONNX-Runtime also produces NaNs, the model itself may need modifications.

### Saving Intermediate Results for Analysis

Save outputs at each debugging step for offline analysis:

```bash
polygraphy run model.onnx --trt --fp16 \
    --trt-outputs output1 intermediate1 intermediate2 \
    --data-loader-script loader.py \
    --save-outputs fp16_outputs.json

# Analyze with Python
python -c "
import json
import numpy as np

with open('fp16_outputs.json', 'r') as f:
    outputs = json.load(f)
    
for name, data in outputs.items():
    arr = np.array(data)
    print(f'{name}: has_nan={np.any(np.isnan(arr))}, has_inf={np.any(np.isinf(arr))}')
    print(f'  min={np.nanmin(arr)}, max={np.nanmax(arr)}, mean={np.nanmean(arr)}')
"
```

## Troubleshooting

### "Operation is not supported" or Myelin Errors

**Cause**: Marking certain tensors as outputs prevents Myelin optimization

**Solutions**:
1. Use selective output marking instead of `mark all`
2. Use the model reduction approach (Option B in Step 4)
3. Disable Myelin with `--trt-config-script` (may impact performance)

### Engine Build Fails with FP16

**Cause**: Some operations may not support FP16

**Solutions**:
1. Use `--precision-constraints none` to allow TensorRT to choose precisions
2. Identify unsupported layers and constrain them to FP32
3. Check TensorRT documentation for layer support matrix

### Intermittent NaN Issues

**Cause**: Non-deterministic tactic selection

**Solutions**:
1. Use `polygraphy debug build` to identify flaky tactics
2. Disable problematic tactics with `--trt-config-script`
3. See [Debugging Flaky TRT Tactics](../examples/cli/debug/01_debugging_flaky_trt_tactics/)

## Summary Checklist

- [ ] Verify NaN issue is specific to FP16 (test with FP32)
- [ ] Use `--validate` to identify which outputs contain NaN
- [ ] Generate golden outputs with ONNX-Runtime
- [ ] Attempt layer-wise comparison (if possible)
- [ ] If layer-wise fails, use alternative debugging strategies:
  - [ ] Binary search with selective output marking
  - [ ] Model reduction with `debug reduce`
  - [ ] Manual subgraph extraction
- [ ] Identify problematic layer(s)
- [ ] Apply precision constraints to problematic layers
- [ ] Verify fix with validation and accuracy checks
- [ ] Document the layers requiring FP32 for future reference

## See Also

- [Debugging TensorRT Accuracy Issues](./debug_accuracy.md)
- [Working With Reduced Precision](./work_with_reduced_precision.md)
- [Checking for Intermediate NaN or Infinities](../examples/cli/run/07_checking_nan_inf/)
- [Reducing Failing ONNX Models](../examples/cli/debug/02_reducing_failing_onnx_models/)
- [Adding Precision Constraints](../examples/cli/run/08_adding_precision_constraints/)
- [TensorRT Developer Guide - Working with FP16](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#working-with-fp16)
