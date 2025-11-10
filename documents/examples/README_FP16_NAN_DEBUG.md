# Debugging FP16 NaN Outputs - Examples and Solutions

This directory contains examples and solutions for GitHub Issue #4502: "How to debug trt fp16 Nan output with polygraphy?"

## Problem Overview

When running TensorRT models with FP16 precision, you may encounter:
1. **NaN (Not a Number) outputs** in some layers
2. **Myelin optimizer errors** when using `--trt-outputs mark all` to get layer-wise outputs

## Files in This Directory

1. **`debug_fp16_nan_example.sh`** - Complete bash script demonstrating the debugging workflow
2. **`add_precision_constraints.py`** - Python script to programmatically add precision constraints
3. **`../debugging_fp16_nan_outputs.md`** - Comprehensive documentation

## Quick Start

### Option 1: Use the Automated Script

```bash
# Make the script executable
chmod +x debug_fp16_nan_example.sh

# Run the complete debugging workflow
./debug_fp16_nan_example.sh
```

This script will:
- Verify the FP16 NaN issue
- Test with ONNX Runtime to determine if it's TensorRT-specific
- Use `debug precision` to identify problematic layers
- Generate layer-wise outputs (workaround for Myelin error)
- Compare TensorRT vs ONNX Runtime
- Optionally reduce the model to a minimal failing case

### Option 2: Use the Python Script for Precision Constraints

```bash
# Basic usage - build engine with FP16
python add_precision_constraints.py model.onnx -o engine.trt

# Mark specific layers to run in FP32
python add_precision_constraints.py model.onnx \
    --fp32-layers layer1 layer2 layer3 \
    -o engine.trt

# Build and compare with ONNX Runtime
python add_precision_constraints.py model.onnx \
    --fp32-layers problematic_layer \
    --compare \
    -v
```

## Recommended Workflow

### Step 1: Identify the Problem

```bash
# Confirm NaN outputs with FP16
polygraphy run model.onnx \
    --trt --fp16 \
    --precision-constraints none \
    --data-loader-script loader.py \
    --validate --fail-fast
```

### Step 2: Use Debug Precision Tool (Recommended)

This is the **key solution** that avoids the Myelin optimizer error:

```bash
polygraphy debug precision model.onnx \
    --fp16 \
    --precision-constraints none \
    --data-loader-script loader.py \
    --mode bisect \
    --check polygraphy run polygraphy_debug.engine \
        --trt \
        --data-loader-script loader.py \
        --validate --fail-fast
```

**Why this works:**
- Uses binary search to find layers that need FP32
- Doesn't require `--trt-outputs mark all` (avoids Myelin error)
- Automatically tests different layer combinations
- Provides clear output on which layers need higher precision

### Step 3: Apply Precision Constraints

Based on the output from Step 2, apply constraints:

**Method A: Using Python API**
```python
python add_precision_constraints.py model.onnx \
    --fp32-layers layer_name_1 layer_name_2 \
    -o constrained_engine.trt
```

**Method B: Using Polygraphy Network Script**
```python
# create_network.py
from polygraphy.backend.trt import CreateNetwork
from polygraphy import func
import tensorrt as trt

@func.extend(CreateNetwork())
def mark_fp32_layers(builder, network):
    fp32_layers = ["layer1", "layer2"]  # From debug precision output
    
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        if layer.name in fp32_layers:
            layer.precision = trt.float32
            for j in range(layer.num_outputs):
                layer.set_output_type(j, trt.float32)
    
    return builder, network
```

Then build:
```bash
polygraphy run model.onnx \
    --trt --fp16 \
    --trt-network-func-script create_network.py \
    --data-loader-script loader.py \
    --validate
```

### Step 4: Verify the Fix

```bash
# Test the constrained engine
polygraphy run constrained_engine.trt \
    --trt \
    --data-loader-script loader.py \
    --validate --fail-fast

# Compare with ONNX Runtime
polygraphy run model.onnx \
    --trt --fp16 \
    --onnxrt \
    --trt-network-func-script create_network.py \
    --data-loader-script loader.py \
    --atol 1e-2 --rtol 1e-2
```

## Understanding the Myelin Error

The error message:
```
[E] 2: [myelinBuilderUtils.cpp::operator()::751] Error Code 2: Internal Error 
([ShapeHostToDeviceCopy 0] requires bool or uint8 I/O but node can not be handled by Myelin. 
Operation is not supported.)
```

**Cause:** Using `--trt-outputs mark all` disables layer fusion and certain optimizations, which can cause conflicts with TensorRT's Myelin optimizer.

**Solution:** Don't use `--trt-outputs mark all`. Instead:
1. Use `polygraphy debug precision` (doesn't need all outputs marked)
2. Use ONNX Runtime with `--onnx-outputs mark all` for layer-wise debugging
3. Mark only specific suspicious outputs, not all

## Alternative Approaches

### Approach 1: Test with ONNX Runtime FP16

```bash
# Convert model to FP16
polygraphy convert model.onnx \
    --convert-to onnx \
    --fp-to-fp16 \
    -o model_fp16.onnx

# Test with ONNX Runtime
polygraphy run model_fp16.onnx \
    --onnxrt \
    --validate
```

If ONNX Runtime also fails, it's a model limitation, not TensorRT-specific.

### Approach 2: Use Different Precision Constraint Modes

```bash
# Try "prefer" mode (less strict)
polygraphy run model.onnx \
    --trt --fp16 \
    --precision-constraints prefer \
    --data-loader-script loader.py \
    --validate

# Try "obey" mode (strict)
polygraphy run model.onnx \
    --trt --fp16 \
    --precision-constraints obey \
    --data-loader-script loader.py \
    --validate
```

### Approach 3: Reduce Model to Minimal Failing Case

```bash
# Generate baseline outputs
polygraphy run model.onnx \
    --onnxrt \
    --save-inputs inputs.json \
    --save-outputs outputs.json

# Reduce model
polygraphy debug reduce model.onnx \
    -o reduced.onnx \
    --mode bisect \
    --check polygraphy run polygraphy_debug.onnx \
        --trt --fp16 \
        --load-inputs inputs.json \
        --load-outputs outputs.json \
        --validate --fail-fast
```

## Common Layer Types That Need FP32

Based on experience, these layer types often need FP32 in mixed precision:

1. **Softmax layers** - Can produce NaN with large input values
2. **Exponential operations** - Limited FP16 range
3. **Normalization layers** (LayerNorm, BatchNorm) - Sensitive to precision
4. **Reduce operations** (ReduceSum, ReduceMean) - Accumulation errors
5. **Large matrix multiplications** - Accumulation of rounding errors

## Debugging Tips

### Increase Verbosity

```bash
polygraphy run model.onnx --trt --fp16 --validate -vv
```

This shows:
- Exact locations of NaN values
- Layer-by-layer execution details
- Detailed comparison statistics

### Check Specific Outputs

Instead of marking all outputs, mark suspicious ones:

```bash
polygraphy inspect model model.onnx --mode=basic  # List all tensors

polygraphy run model.onnx \
    --trt --fp16 \
    --trt-outputs output1 suspicious_tensor1 suspicious_tensor2 \
    --validate
```

### Use Relaxed Tolerances

FP16 has lower precision, so adjust tolerances:

```bash
polygraphy run model.onnx \
    --trt --fp16 --onnxrt \
    --atol 1e-2 --rtol 1e-2  # More relaxed
```

## Performance Considerations

Marking layers as FP32 will impact performance:

- **Minimal impact**: Marking 1-5% of layers
- **Moderate impact**: Marking 5-20% of layers  
- **Significant impact**: Marking >20% of layers

Use `--mode bisect` in `debug precision` to find the minimum set of layers.

## Troubleshooting

### Issue: Debug precision doesn't find a solution

**Solution:** Try different modes and directions:
```bash
# Try linear mode
polygraphy debug precision model.onnx --mode linear ...

# Try reverse direction
polygraphy debug precision model.onnx --dir reverse ...
```

### Issue: Model still produces NaN after marking layers

**Possible causes:**
1. Input data has NaN/Inf values - check your data loader
2. Model architecture issue - consider retraining
3. Need to mark more layers - use `--mode linear` for thorough search

### Issue: Can't install required packages

```bash
# Install TensorRT
pip install tensorrt

# Install Polygraphy
pip install polygraphy --extra-index-url https://pypi.ngc.nvidia.com

# Install ONNX Runtime
pip install onnxruntime-gpu  # or onnxruntime for CPU
```

## Additional Resources

- [Polygraphy Documentation](https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy)
- [TensorRT Developer Guide - FP16](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#reduced-precision)
- [Working with Reduced Precision](../work_with_reduced_precision.md)
- [Debugging Accuracy Issues](../debug_accuracy.md)

## Summary

**Key Takeaway:** Don't use `--trt-outputs mark all` when debugging FP16 NaN issues. Instead, use `polygraphy debug precision` which provides a systematic, automated way to identify problematic layers without triggering Myelin optimizer errors.

The `debug precision` tool is specifically designed for this use case and is the recommended solution for issue #4502.
