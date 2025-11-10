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

When layer-wise comparison fails due to Myelin errors, use model reduction to isolate the problematic subgraph.

#### Step 1: Prepare the model

Freeze input shapes and fold constants:

```bash
polygraphy surgeon sanitize model.onnx -o folded.onnx --fold-constants \
    --override-input-shapes input_name:[1,3,224,224]
```

#### Step 2: Generate golden outputs with ONNX-Runtime

```bash
# Generate and save inputs
polygraphy run folded.onnx --onnxrt \
    --data-loader-script loader.py \
    --save-inputs inputs.json \
    --onnx-outputs mark all \
    --save-outputs layerwise_golden.json
```

#### Step 3: Create layerwise inputs file

```bash
polygraphy data to-input inputs.json layerwise_golden.json \
    -o layerwise_inputs.json
```

#### Step 4: Use debug reduce to find the failing subgraph

```bash
polygraphy debug reduce folded.onnx -o reduced.onnx \
    --mode=bisect \
    --load-inputs layerwise_inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --load-inputs layerwise_inputs.json \
        --validate --fail-fast
```

This will iteratively reduce the model until it finds the smallest subgraph that still produces NaN.

#### Step 5: Further refine with linear mode

```bash
polygraphy debug reduce reduced.onnx -o final_reduced.onnx \
    --mode=linear \
    --load-inputs layerwise_inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --load-inputs layerwise_inputs.json \
        --validate --fail-fast
```

#### Step 6: Inspect the reduced model

```bash
polygraphy inspect model final_reduced.onnx --show layers
```

This will show you the specific layer(s) causing the NaN issue.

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

#### Alternative: Use layer-level precision constraints

If you know the layer index or type:

```python
@func.extend(CreateConfig())
def set_precision_constraints(config, network):
    for layer_idx in range(network.num_layers):
        layer = network.get_layer(layer_idx)
        
        # Constrain specific layer types to FP32
        if layer.type in [trt.LayerType.SOFTMAX, trt.LayerType.REDUCE]:
            layer.precision = trt.DataType.FLOAT
            for i in range(layer.num_outputs):
                layer.set_output_type(i, trt.DataType.FLOAT)
    
    return config
```

### Strategy 4: Comparing with ONNX-Runtime FP16

Determine if the issue is TensorRT-specific or inherent to FP16:

#### Step 1: Convert model to FP16

```bash
polygraphy convert model.onnx -o model_fp16.onnx --fp-to-fp16
```

#### Step 2: Compare ONNX-Runtime FP16 with FP32

```bash
polygraphy run model_fp16.onnx --onnxrt \
    --data-loader-script loader.py \
    --validate
```

If ONNX-Runtime FP16 also produces NaN, the issue is inherent to running the model in FP16, and you'll need to:
- Modify the model architecture
- Use precision constraints for sensitive layers
- Consider quantization-aware training

## Handling Myelin Optimizer Errors

When you encounter Myelin optimizer errors with `--trt-outputs mark all`, here are alternative approaches:

### Approach 1: Mark specific outputs incrementally

Instead of marking all outputs, mark outputs incrementally to narrow down the problematic region:

```bash
# Get list of all tensor names
polygraphy inspect model model.onnx --show layers > layers.txt

# Mark outputs up to a certain layer
polygraphy run model.onnx --trt --fp16 --onnxrt \
    --trt-outputs tensor1 tensor2 tensor3 \
    --onnx-outputs tensor1 tensor2 tensor3 \
    --data-loader-script loader.py \
    --validate --fail-fast
```

Gradually add more outputs until you find where the NaN first appears.

### Approach 2: Use --save-outputs without marking all

Run TensorRT and ONNX-Runtime separately, saving only the final outputs:

```bash
# Run ONNX-Runtime (reference)
polygraphy run model.onnx --onnxrt \
    --data-loader-script loader.py \
    --save-inputs inputs.json \
    --save-outputs onnxrt_outputs.json

# Run TensorRT FP16
polygraphy run model.onnx --trt --fp16 \
    --load-inputs inputs.json \
    --save-outputs trt_fp16_outputs.json

# Compare outputs
polygraphy run model.onnx --trt --fp16 --onnxrt \
    --load-inputs inputs.json \
    --load-outputs onnxrt_outputs.json
```

### Approach 3: Disable specific TensorRT optimizations

Try disabling optimizations that might cause issues:

```bash
polygraphy run model.onnx --trt --fp16 \
    --trt-config-script disable_optimizations.py \
    --data-loader-script loader.py \
    --validate
```

Where `disable_optimizations.py` contains:

```python
from polygraphy.backend.trt import CreateConfig
from polygraphy import func
import tensorrt as trt

@func.extend(CreateConfig())
def disable_optimizations(config):
    # Disable specific builder optimization levels
    config.builder_optimization_level = 2  # Try values 0-5
    
    # Disable specific tactics
    # config.set_tactic_sources(tactic_sources=0)
    
    return config
```

## Common Causes and Solutions

### 1. Softmax/LogSoftmax Operations

**Symptom**: NaN in classification heads or attention mechanisms.

**Solution**: Constrain softmax layers to FP32:

```python
if layer.type == trt.LayerType.SOFTMAX:
    layer.precision = trt.DataType.FLOAT
```

### 2. Normalization Layers

**Symptom**: NaN in batch normalization, layer normalization, or instance normalization.

**Solution**: Ensure epsilon values are appropriate for FP16, or constrain to FP32.

### 3. Large Activations

**Symptom**: NaN after operations that produce large intermediate values.

**Solution**: 
- Add clipping operations in the model
- Use precision constraints for layers producing large values
- Normalize activations during training

### 4. Division Operations

**Symptom**: NaN from division by very small numbers.

**Solution**:
- Add epsilon to denominators in the model
- Constrain division operations to FP32

### 5. Exponential Operations

**Symptom**: Overflow in exp() operations.

**Solution**:
- Clip inputs to exp() operations
- Use log-space computations where possible
- Constrain to FP32

## Example Workflow

Here's a complete example workflow for debugging a model with FP16 NaN issues:

```bash
# 1. Verify the issue exists
polygraphy run model.onnx --trt --fp16 --data-loader-script loader.py --validate --fail-fast

# 2. Try layer-wise comparison (may fail with Myelin error)
polygraphy run model.onnx --trt --fp16 --onnxrt \
    --trt-outputs mark all --onnx-outputs mark all \
    --data-loader-script loader.py --validate --fail-fast -v

# 3. If Myelin error occurs, use model reduction
polygraphy surgeon sanitize model.onnx -o folded.onnx --fold-constants

polygraphy run folded.onnx --onnxrt \
    --data-loader-script loader.py \
    --save-inputs inputs.json \
    --onnx-outputs mark all \
    --save-outputs layerwise_golden.json

polygraphy data to-input inputs.json layerwise_golden.json -o layerwise_inputs.json

polygraphy debug reduce folded.onnx -o reduced.onnx --mode=bisect \
    --load-inputs layerwise_inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --load-inputs layerwise_inputs.json --validate --fail-fast

# 4. Inspect the reduced model
polygraphy inspect model reduced.onnx --show layers

# 5. Apply precision constraints
# Create precision_constraints.py based on problematic layers

polygraphy run model.onnx --trt --fp16 \
    --trt-config-script precision_constraints.py \
    --data-loader-script loader.py \
    --validate

# 6. Verify the fix
polygraphy run model.onnx --trt --fp16 --onnxrt \
    --trt-config-script precision_constraints.py \
    --data-loader-script loader.py
```

## Additional Resources

- [Debugging TensorRT Accuracy Issues](./debug_accuracy.md)
- [Working With Reduced Precision](./work_with_reduced_precision.md)
- [Reducing Failing ONNX Models](../examples/cli/debug/02_reducing_failing_onnx_models)
- [Adding Precision Constraints](../examples/cli/run/08_adding_precision_constraints)
- [Checking for NaN/Inf](../examples/cli/run/07_checking_nan_inf)
- [TensorRT Developer Guide - Working with FP16](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#working-with-fp16)

## Summary

When debugging FP16 NaN issues:

1. **First**, try layer-wise comparison with `--trt-outputs mark all`
2. **If Myelin errors occur**, use `debug reduce` to isolate the problematic subgraph
3. **Once identified**, apply precision constraints to force problematic layers to FP32
4. **Verify** the fix doesn't significantly impact performance
5. **Consider** model modifications if precision constraints aren't sufficient

Remember that some models may not be suitable for FP16 inference without modifications or quantization-aware training.
