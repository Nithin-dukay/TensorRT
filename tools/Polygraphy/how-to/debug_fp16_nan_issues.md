# Debugging FP16 NaN Issues in TensorRT

## Introduction

When running models with FP16 precision in TensorRT, you may encounter NaN (Not a Number) values in the outputs. This guide provides a systematic approach to debugging such issues using Polygraphy.

## Table of Contents

- [Understanding the Problem](#understanding-the-problem)
- [Initial Validation](#initial-validation)
- [Debugging Strategies](#debugging-strategies)
  - [Strategy 1: Layer-wise Comparison (Preferred)](#strategy-1-layer-wise-comparison-preferred)
  - [Strategy 2: Binary Search with Model Reduction](#strategy-2-binary-search-with-model-reduction)
  - [Strategy 3: Precision Constraints](#strategy-3-precision-constraints)
  - [Strategy 4: Comparing with ONNX-Runtime FP16](#strategy-4-comparing-with-onnx-runtime-fp16)
- [Handling Myelin Optimizer Errors](#handling-myelin-optimizer-errors)
- [Common Causes and Solutions](#common-causes-and-solutions)

## Understanding the Problem

NaN values in FP16 inference typically occur due to:

1. **Numerical overflow/underflow**: FP16 has a smaller dynamic range than FP32 (±65,504 vs ±3.4×10³⁸)
2. **Invalid operations**: Division by zero, log of negative numbers, etc.
3. **Accumulation errors**: Repeated operations on small values
4. **Layer fusion side effects**: Optimized fused operations may behave differently

## Initial Validation

First, verify that the NaN issue is reproducible and specific to FP16:

```bash
# Run with FP32 (baseline)
polygraphy run model.onnx --trt --data-loader-script loader.py --validate

# Run with FP16 (should show NaN)
polygraphy run model.onnx --trt --fp16 --precision-constraints none \
    --data-loader-script loader.py --validate --fail-fast
```

If FP32 works but FP16 produces NaN, proceed with the debugging strategies below.

## Debugging Strategies

### Strategy 1: Layer-wise Comparison (Preferred)

This is the most direct approach when it works. It compares outputs of each layer between a reference implementation (ONNX-Runtime) and TensorRT FP16.

#### Step 1: Try layer-wise comparison

```bash
polygraphy run model.onnx --trt --fp16 --onnxrt \
    --trt-outputs mark all \
    --onnx-outputs mark all \
    --data-loader-script loader.py \
    --validate --fail-fast -v
```

**If this works**: The output will show which layer first produces NaN values. Proceed to [Strategy 3: Precision Constraints](#strategy-3-precision-constraints) to fix the problematic layer.

**If you get a Myelin error** like:
```
[E] 2: [myelinBuilderUtils.cpp::operator()::751] Error Code 2: Internal Error 
([ShapeHostToDeviceCopy 0] requires bool or uint8 I/O but node can not be handled by Myelin. 
Operation is not supported.)
```

This means marking all outputs has disabled layer fusion and caused optimization issues. Proceed to Strategy 2.

### Strategy 2: Binary Search with Model Reduction

When layer-wise comparison fails due to Myelin errors, use model reduction to isolate the problematic layers.

#### Step 1: Prepare the model

Sanitize and fold constants to simplify the model:

```bash
polygraphy surgeon sanitize model.onnx -o folded.onnx \
    --fold-constants \
    --override-input-shapes input_name:[1,3,224,224]
```

#### Step 2: Generate golden outputs with FP32

```bash
# Generate golden outputs using FP32 TensorRT or ONNX-Runtime
polygraphy run folded.onnx --trt \
    --data-loader-script loader.py \
    --save-inputs inputs.json \
    --save-outputs golden_outputs.json
```

#### Step 3: Verify FP16 still fails

```bash
polygraphy run folded.onnx --trt --fp16 --precision-constraints none \
    --load-inputs inputs.json \
    --load-outputs golden_outputs.json \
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

This will iteratively reduce the model to the smallest subgraph that still produces NaN values.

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

### Strategy 3: Precision Constraints

Once you've identified the problematic layer(s), constrain them to run in FP32:

#### Step 1: Create a precision constraints script

Create a file `precision_constraints.py`:

```python
from polygraphy.backend.trt import CreateConfig
from polygraphy import func
import tensorrt as trt

@func.extend(CreateConfig())
def set_precision_constraints(config, network):
    # List of layer names that should run in FP32
    fp32_layers = [
        "problematic_layer_name_1",
        "problematic_layer_name_2",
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

#### Step 2: Run with precision constraints

```bash
polygraphy run model.onnx --trt --fp16 \
    --trt-config-script precision_constraints.py \
    --data-loader-script loader.py \
    --validate
```

#### Alternative: Use layer-wise precision constraints

For more fine-grained control, you can use the `--precision-constraints` flag:

```bash
# Constrain specific layers to FP32
polygraphy run model.onnx --trt --fp16 \
    --precision-constraints obey \
    --layer-precisions layer_name:fp32 another_layer:fp32 \
    --data-loader-script loader.py \
    --validate
```

### Strategy 4: Comparing with ONNX-Runtime FP16

Determine if the NaN issue is TensorRT-specific or inherent to FP16:

#### Step 1: Convert model to FP16

```bash
polygraphy surgeon sanitize model.onnx \
    --fold-constants \
    --convert-to-fp16 \
    -o model_fp16.onnx
```

#### Step 2: Run with ONNX-Runtime

```bash
polygraphy run model_fp16.onnx --onnxrt \
    --data-loader-script loader.py \
    --validate
```

If ONNX-Runtime also produces NaN with FP16, the issue is likely inherent to running the model in reduced precision, and you'll need to:
- Modify the model architecture
- Use mixed precision (some layers in FP32)
- Retrain with better numerical stability

## Handling Myelin Optimizer Errors

When you encounter Myelin optimizer errors with `--trt-outputs mark all`, here are alternative approaches:

### Approach 1: Mark specific outputs incrementally

Instead of marking all outputs, mark outputs incrementally to narrow down the problematic region:

```bash
# Get list of all tensors
polygraphy inspect model model.onnx --show layers > layers.txt

# Mark outputs up to a certain layer
polygraphy run model.onnx --trt --fp16 \
    --trt-outputs tensor1 tensor2 tensor3 \
    --onnxrt --onnx-outputs tensor1 tensor2 tensor3 \
    --data-loader-script loader.py \
    --validate --fail-fast
```

Gradually add more outputs until you find where NaN first appears.

### Approach 2: Use ONNX-Runtime for layer-wise comparison

Since ONNX-Runtime doesn't have the same fusion constraints:

```bash
# Compare ONNX-Runtime FP32 vs TensorRT FP16
polygraphy run model.onnx --onnxrt --trt --fp16 \
    --onnx-outputs mark all \
    --data-loader-script loader.py \
    --validate --fail-fast -v
```

This won't give you TensorRT layer-wise outputs, but it will help identify which model outputs are problematic.

### Approach 3: Disable specific TensorRT optimizations

Try disabling tactics or builder optimizations that might be causing issues:

```bash
# Disable timing cache
polygraphy run model.onnx --trt --fp16 \
    --no-timing-cache \
    --data-loader-script loader.py \
    --validate

# Use different builder optimization level
polygraphy run model.onnx --trt --fp16 \
    --builder-optimization-level 3 \
    --data-loader-script loader.py \
    --validate
```

## Common Causes and Solutions

### 1. Exponential/Logarithmic Operations

**Symptom**: NaN in layers with exp, log, pow operations

**Solution**: Clip inputs to safe ranges or constrain these layers to FP32

```python
# In precision_constraints.py
for layer_idx in range(network.num_layers):
    layer = network.get_layer(layer_idx)
    if layer.type in [trt.LayerType.UNARY]:
        # Check if it's exp, log, etc.
        layer.precision = trt.DataType.FLOAT
```

### 2. Large Activations

**Symptom**: NaN after layers that produce large values (>65,504)

**Solution**: 
- Add normalization layers
- Constrain preceding layers to FP32
- Use mixed precision training

### 3. Division Operations

**Symptom**: NaN in division or reciprocal operations

**Solution**: Add epsilon to denominators or constrain to FP32

### 4. Softmax with Large Logits

**Symptom**: NaN in softmax layers

**Solution**: Constrain softmax and preceding layers to FP32

```bash
polygraphy run model.onnx --trt --fp16 \
    --layer-precisions softmax_layer:fp32 logits_layer:fp32 \
    --data-loader-script loader.py \
    --validate
```

### 5. Batch Normalization

**Symptom**: NaN in or after batch normalization

**Solution**: Ensure BN parameters are properly scaled, or constrain to FP32

## Complete Example Workflow

Here's a complete workflow for debugging FP16 NaN issues:

```bash
# 1. Verify the issue exists
polygraphy run model.onnx --trt --fp16 --precision-constraints none \
    --data-loader-script loader.py --validate --fail-fast

# 2. Try layer-wise comparison (may fail with Myelin error)
polygraphy run model.onnx --trt --fp16 --onnxrt \
    --trt-outputs mark all --onnx-outputs mark all \
    --data-loader-script loader.py --validate --fail-fast -v

# 3. If step 2 fails, use model reduction
polygraphy surgeon sanitize model.onnx -o folded.onnx --fold-constants

polygraphy run folded.onnx --trt \
    --data-loader-script loader.py \
    --save-inputs inputs.json --save-outputs golden.json

polygraphy debug reduce folded.onnx -o reduced.onnx --mode=bisect \
    --load-inputs inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --precision-constraints none --load-inputs inputs.json --validate --fail-fast

# 4. Inspect the reduced model
polygraphy inspect model reduced.onnx --show layers

# 5. Apply precision constraints
# Create precision_constraints.py with problematic layers
polygraphy run model.onnx --trt --fp16 \
    --trt-config-script precision_constraints.py \
    --data-loader-script loader.py --validate

# 6. Verify accuracy
polygraphy run model.onnx --trt --fp16 --onnxrt \
    --trt-config-script precision_constraints.py \
    --data-loader-script loader.py \
    --atol 1e-2 --rtol 1e-2
```

## Additional Resources

- [Debugging TensorRT Accuracy Issues](./debug_accuracy.md)
- [Working With Reduced Precision](./work_with_reduced_precision.md)
- [Checking for Intermediate NaN or Infinities](../examples/cli/run/07_checking_nan_inf)
- [Reducing Failing ONNX Models](../examples/cli/debug/02_reducing_failing_onnx_models)
- [TensorRT Developer Guide - Working with FP16](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#working-with-fp16)

## Summary

When debugging FP16 NaN issues:

1. **First**, try layer-wise comparison with `--trt-outputs mark all`
2. **If that fails** with Myelin errors, use `debug reduce` to isolate the problem
3. **Once identified**, apply precision constraints to problematic layers
4. **Verify** that the constrained model produces correct outputs
5. **Optimize** by minimizing the number of FP32 layers for best performance

Remember that some models may not be suitable for full FP16 inference and require mixed precision to maintain accuracy.
