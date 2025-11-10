# Debugging TensorRT FP16 NaN Outputs with Polygraphy

## Issue Summary

When running TensorRT models with FP16 precision (`--fp16`), you may encounter NaN (Not a Number) outputs. This document provides a comprehensive guide on how to debug such issues using Polygraphy.

## Problem Description

The user reported encountering NaN outputs when running:
```bash
polygraphy run model.onnx --trt --fp16 --precision-constraints none \
    --data-loader-script loader.py -v --validate --fail-fast
```

When attempting to get layer-wise outputs using:
```bash
polygraphy run model.onnx --trt --fp16 --precision-constraints none \
    --data-loader-script loader.py -v --validate --fail-fast \
    --trt-outputs mark all --save-outputs outputs.json
```

They encountered a Myelin optimizer error:
```
[E] 2: [myelinBuilderUtils.cpp::operator()::751] Error Code 2: Internal Error 
([ShapeHostToDeviceCopy 0] requires bool or uint8 I/O but node can not be handled by Myelin. 
Operation is not supported.)
```

## Root Cause

1. **NaN in FP16**: FP16 has a limited dynamic range compared to FP32. Some operations may produce values outside the representable range, resulting in NaN or Inf values.

2. **Myelin Optimizer Error with `--trt-outputs mark all`**: Marking all tensors as outputs can disable certain TensorRT optimizations (including layer fusion and Myelin optimizations), which may cause build errors or change the behavior of the network.

## Solution Approaches

### Approach 1: Debug Without Layer-wise Outputs (Recommended First Step)

Since `--trt-outputs mark all` causes build errors, use the `debug precision` subtool to identify problematic layers without marking all outputs:

```bash
polygraphy debug precision model.onnx \
    --fp16 \
    --precision-constraints none \
    --data-loader-script loader.py \
    --check polygraphy run polygraphy_debug.engine \
        --trt \
        --data-loader-script loader.py \
        --validate \
        --fail-fast
```

**How it works:**
- The `debug precision` tool iteratively marks layers to run in FP32 (higher precision)
- It uses binary search (bisect mode) to find the minimum set of layers that need FP32 to avoid NaN
- This approach doesn't require marking all outputs, avoiding the Myelin error

**Options:**
- `--mode bisect`: Uses binary search (faster, default)
- `--mode linear`: Tests layers one by one (slower but more thorough)
- `--dir forward`: Starts from input layers (default)
- `--dir reverse`: Starts from output layers
- `--precision float32`: Mark layers to run in FP32 (default)

### Approach 2: Compare with ONNX Runtime in FP16

First, verify if the issue is TensorRT-specific or a general FP16 limitation:

```bash
# Convert ONNX model to FP16
polygraphy surgeon sanitize model.onnx \
    --fold-constants \
    --override-input-shapes input_name:[1,3,224,224] \
    -o model_folded.onnx

polygraphy convert model_folded.onnx \
    --convert-to onnx \
    --fp-to-fp16 \
    -o model_fp16.onnx

# Test FP16 model with ONNX Runtime
polygraphy run model_fp16.onnx \
    --onnxrt \
    --data-loader-script loader.py \
    --validate \
    --fail-fast
```

If ONNX Runtime also produces NaN with FP16, the issue is likely a model limitation, not TensorRT-specific.

### Approach 3: Selective Layer-wise Debugging

Instead of marking all outputs, mark specific suspicious layers:

```bash
# First, inspect the model to identify layer names
polygraphy inspect model model.onnx --mode=basic

# Then mark specific outputs for debugging
polygraphy run model.onnx \
    --trt --fp16 \
    --precision-constraints none \
    --data-loader-script loader.py \
    --trt-outputs output1 output2 intermediate_tensor_name \
    --validate \
    --fail-fast \
    -v
```

### Approach 4: Use ONNX Runtime for Layer-wise Comparison

Since TensorRT has issues with `--trt-outputs mark all`, use ONNX Runtime for layer-wise debugging:

```bash
# Get layer-wise outputs from ONNX Runtime (FP32 baseline)
polygraphy run model.onnx \
    --onnxrt \
    --onnx-outputs mark all \
    --data-loader-script loader.py \
    --save-outputs onnxrt_outputs.json

# Run TensorRT with FP16 (without marking all outputs)
polygraphy run model.onnx \
    --trt --fp16 \
    --precision-constraints none \
    --data-loader-script loader.py \
    --save-outputs trt_fp16_outputs.json

# Compare the final outputs
polygraphy run model.onnx \
    --trt --fp16 \
    --onnxrt \
    --data-loader-script loader.py \
    --atol 1e-2 --rtol 1e-2
```

### Approach 5: Reduce the Failing Model

If you can identify which outputs are producing NaN, use `debug reduce` to create a minimal failing subgraph:

```bash
# First, generate inputs and expected outputs
polygraphy run model.onnx \
    --onnxrt \
    --data-loader-script loader.py \
    --save-inputs inputs.json \
    --save-outputs expected_outputs.json

# Reduce the model to minimal failing case
polygraphy debug reduce model.onnx \
    -o reduced_model.onnx \
    --mode bisect \
    --check polygraphy run polygraphy_debug.onnx \
        --trt --fp16 \
        --precision-constraints none \
        --load-inputs inputs.json \
        --load-outputs expected_outputs.json \
        --validate \
        --fail-fast \
        --atol 1e-2 --rtol 1e-2
```

### Approach 6: Add Precision Constraints Programmatically

Create a Python script to add precision constraints to specific layers:

```python
# add_precision_constraints.py
import tensorrt as trt
from polygraphy.backend.trt import CreateNetwork, NetworkFromOnnxPath, engine_from_network
from polygraphy import func
import numpy as np

@func.extend(CreateNetwork())
def add_constraints(builder, network):
    # Identify layers that need FP32
    # This list should be populated based on debug precision results
    fp32_layer_names = [
        "layer_name_1",
        "layer_name_2",
        # Add more layer names as needed
    ]
    
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        if layer.name in fp32_layer_names:
            layer.precision = trt.float32
            layer.set_output_type(0, trt.float32)
            print(f"Set layer {layer.name} to FP32")
    
    return builder, network

# Build engine with constraints
build_engine = engine_from_network(
    NetworkFromOnnxPath("model.onnx"),
    CreateNetwork(strongly_typed=True),
)

with build_engine() as engine:
    with open("constrained_engine.trt", "wb") as f:
        f.write(engine.serialize())
```

Then run:
```bash
python add_precision_constraints.py

polygraphy run constrained_engine.trt \
    --trt \
    --data-loader-script loader.py \
    --validate \
    --fail-fast
```

## Recommended Workflow

1. **Start with `debug precision`** (Approach 1) to identify which layers need FP32
2. **Verify with ONNX Runtime** (Approach 2) to confirm if it's a TensorRT-specific issue
3. **Use selective layer marking** (Approach 3) to debug specific problematic layers
4. **Apply precision constraints** (Approach 6) based on findings from step 1
5. **If needed, reduce the model** (Approach 5) to create a minimal reproducible case for bug reports

## Additional Tips

### Increase Verbosity for More Details

```bash
polygraphy run model.onnx --trt --fp16 \
    --data-loader-script loader.py \
    --validate \
    -vv  # Extra verbose to see NaN locations
```

### Adjust Tolerances for FP16

FP16 has lower precision, so you may need to relax tolerances:

```bash
polygraphy run model.onnx --trt --fp16 --onnxrt \
    --data-loader-script loader.py \
    --atol 1e-2 --rtol 1e-2  # More relaxed than default
```

### Use Different Precision Constraint Modes

```bash
# Try different precision constraint modes
polygraphy run model.onnx --trt --fp16 \
    --precision-constraints prefer  # Prefer but don't require FP16
    --data-loader-script loader.py \
    --validate
```

### Check for Specific Operations

Some operations are more prone to FP16 issues:
- Exponential operations (exp, softmax)
- Large matrix multiplications
- Operations with large dynamic ranges
- Normalization layers (LayerNorm, BatchNorm)

## Workarounds for Myelin Errors

If you absolutely need layer-wise outputs and encounter Myelin errors:

1. **Disable Myelin**: Not directly supported, but you can try:
   ```bash
   # Set environment variable (may not work in all TensorRT versions)
   export TRT_DISABLE_MYELIN=1
   polygraphy run model.onnx --trt --fp16 --trt-outputs mark all ...
   ```

2. **Use older TensorRT version**: Myelin was introduced in recent versions

3. **Extract subgraphs manually**: Instead of marking all outputs, extract and test subgraphs one by one

## References

- [Polygraphy Debug Precision Tool](https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy/polygraphy/tools/debug)
- [Working with Reduced Precision](https://github.com/NVIDIA/TensorRT/blob/main/tools/Polygraphy/how-to/work_with_reduced_precision.md)
- [Debugging Accuracy Issues](https://github.com/NVIDIA/TensorRT/blob/main/tools/Polygraphy/how-to/debug_accuracy.md)
- [TensorRT Developer Guide - Working with FP16](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#reduced-precision)

## Conclusion

The key insight is that `--trt-outputs mark all` is not always reliable due to optimization conflicts. Instead, use the `debug precision` subtool which provides a systematic way to identify problematic layers without requiring all outputs to be marked. This approach avoids Myelin optimizer errors while still helping you debug FP16 NaN issues effectively.
