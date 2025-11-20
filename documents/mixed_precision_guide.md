# TensorRT Mixed Precision Guide

## Table of Contents
1. [Introduction](#introduction)
2. [Understanding Precision in TensorRT](#understanding-precision-in-tensorrt)
3. [Common Misconceptions](#common-misconceptions)
4. [The Problem with trtexec](#the-problem-with-trtexec)
5. [Solutions](#solutions)
6. [Best Practices](#best-practices)
7. [Troubleshooting](#troubleshooting)

## Introduction

This guide addresses a common issue when building mixed precision TensorRT engines: achieving FP32-default behavior with selective FP16 acceleration. This is particularly important for precision-sensitive applications like image restoration, medical imaging, and scientific computing.

### The Core Issue

When using `trtexec` with:
```bash
trtexec --onnx=model.onnx --fp16 --precisionConstraints=obey --layerPrecisions="*:fp32"
```

Users expect this to behave identically to a pure FP32 engine, but it doesn't. This guide explains why and provides solutions.

## Understanding Precision in TensorRT

### Precision Flags

TensorRT supports multiple precision modes:

- **FP32**: 32-bit floating point (default)
- **FP16**: 16-bit floating point (faster, less precise)
- **TF32**: TensorFloat-32 (Ampere+ GPUs, automatic)
- **INT8**: 8-bit integer (requires calibration)
- **FP8**: 8-bit floating point (Hopper+ GPUs)

### How Precision Flags Work

1. **`--fp16` flag**: 
   - Enables FP16 kernels globally
   - Allows builder to select FP16 tactics
   - Enables FP16 data types throughout the engine
   - **Does NOT just enable FP16 for specific layers**

2. **`--layerPrecisions` flag**:
   - Sets precision hints for **explicit network layers**
   - Does NOT control internal/implicit layers
   - Requires `--precisionConstraints` to be effective

3. **`--precisionConstraints` flag**:
   - `obey`: Strictly enforce layer precisions
   - `prefer`: Prefer specified precisions but allow deviations
   - `none`: Ignore precision specifications (default)

### What Happens Internally

When you enable `--fp16`:

```
ONNX Model → TensorRT Builder
                ↓
    [FP16 Flag Enabled]
                ↓
    ┌─────────────────────────┐
    │ Builder Optimizations:  │
    │ - FP16 tactics enabled  │
    │ - FP16 kernels available│
    │ - Reformat layers added │
    │ - Fusion opportunities  │
    └─────────────────────────┘
                ↓
         TensorRT Engine
```

Even with `--layerPrecisions="*:fp32"`, the builder:
- Inserts FP16↔FP32 reformat layers
- May use different tactics/algorithms
- Can fuse operations differently
- Uses FP16 for internal computations

## Common Misconceptions

### Misconception 1: `--fp16 + --layerPrecisions="*:fp32"` = Pure FP32

**Reality**: This combination enables FP16 globally and then tries to constrain layers to FP32, but:
- Reformat layers are still FP16
- Internal layers may use FP16
- Tactic selection is different
- Numerical behavior differs from pure FP32

### Misconception 2: `--layerPrecisions` Controls All Layers

**Reality**: `--layerPrecisions` only affects:
- Explicit ONNX layers visible in the network
- Does NOT affect:
  - Reformat layers (FP32↔FP16 conversions)
  - Shuffle layers
  - Concatenation layers
  - Internal optimization layers

### Misconception 3: Precision Constraints Guarantee Exact Behavior

**Reality**: Even with `--precisionConstraints=obey`:
- Builder may insert implicit conversions
- Accumulation precision may vary
- Different code paths are used
- Numerical results can differ

## The Problem with trtexec

### Limitation

`trtexec` is designed for:
- Quick benchmarking
- Simple engine building
- Standard use cases

It is **NOT** designed for:
- Fine-grained precision control
- FP32-default with selective FP16
- Complex mixed precision scenarios

### Why trtexec Can't Solve This

The command-line interface cannot:
1. Build without `--fp16` and selectively enable FP16 layers
2. Control internal layer precision
3. Prevent implicit reformat layers
4. Guarantee pure FP32 behavior with FP16 available

## Solutions

### Solution 1: Python API (Recommended)

Use the TensorRT Python API for full control:

```python
import tensorrt as trt

def build_mixed_precision_engine(onnx_path, engine_path, fp16_layers):
    """
    Build engine with FP32 default and selective FP16 layers.
    
    Args:
        onnx_path: Path to ONNX model
        engine_path: Path to save engine
        fp16_layers: Set of layer names to run in FP16
    """
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, logger)
    
    # Parse ONNX
    with open(onnx_path, 'rb') as f:
        if not parser.parse(f.read()):
            for error in range(parser.num_errors):
                print(parser.get_error(error))
            return False
    
    # Configure builder
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    
    # Enable FP16 support (required for FP16 layers)
    config.set_flag(trt.BuilderFlag.FP16)
    
    # Use OBEY constraints for strict precision control
    config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
    
    # Disable TF32 for consistency
    config.clear_flag(trt.BuilderFlag.TF32)
    
    # Set all layers to FP32 by default
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        layer.precision = trt.DataType.FLOAT
        for j in range(layer.num_outputs):
            layer.set_output_type(j, trt.DataType.FLOAT)
    
    # Selectively enable FP16 for specific layers
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        if layer.name in fp16_layers:
            layer.precision = trt.DataType.HALF
            for j in range(layer.num_outputs):
                layer.set_output_type(j, trt.DataType.HALF)
    
    # Build engine
    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        return False
    
    with open(engine_path, 'wb') as f:
        f.write(serialized_engine)
    
    return True

# Usage
fp16_safe_layers = {
    "/reconstruction/main/main.2/main.2.0/conv1/Conv",
    "/reconstruction/main/main.2/main.2.1/conv1/Conv",
    # Add more layers...
}

build_mixed_precision_engine(
    "model.onnx",
    "model_mixed.trt",
    fp16_safe_layers
)
```

### Solution 2: Use the Provided Utility Script

We provide a utility script that simplifies mixed precision engine building:

```bash
# Step 1: List all layers in your model
python tools/mixed_precision_builder.py --onnx model.onnx --list-layers

# Step 2: Create a config file (see mixed_precision_config_example.yaml)
# Edit the config to specify which layers should be FP16

# Step 3: Build the engine
python tools/mixed_precision_builder.py \
    --onnx model.onnx \
    --output model_mixed.trt \
    --config config.yaml \
    --verbose
```

### Solution 3: Iterative Approach with trtexec

If you must use trtexec, use this workflow:

```bash
# Step 1: Build pure FP32 baseline
trtexec --onnx=model.onnx \
    --saveEngine=model_fp32.trt \
    --noTF32 \
    --profilingVerbosity=detailed

# Step 2: Build pure FP16 for comparison
trtexec --onnx=model.onnx \
    --saveEngine=model_fp16.trt \
    --fp16 \
    --noTF32 \
    --profilingVerbosity=detailed

# Step 3: Identify sensitive layers through testing
# (Compare outputs, identify layers causing differences)

# Step 4: Build mixed precision (FP16 default, FP32 for sensitive layers)
trtexec --onnx=model.onnx \
    --saveEngine=model_mixed.trt \
    --fp16 \
    --precisionConstraints=obey \
    --layerPrecisions="/sensitive_layer1:fp32,/sensitive_layer2:fp32" \
    --noTF32
```

**Note**: This approach uses FP16 as default, which is opposite to what you want but is the only way trtexec can work.

## Best Practices

### 1. Identify Precision-Sensitive Layers

Use this methodology:

```python
def identify_sensitive_layers(model_path, test_inputs):
    """
    Identify layers sensitive to FP16 precision.
    
    Returns:
        Set of layer names that must stay in FP32
    """
    # Build FP32 baseline
    fp32_outputs = run_inference(model_path, test_inputs, precision="fp32")
    
    # Test each layer in FP16
    sensitive_layers = set()
    
    for layer_name in get_all_layers(model_path):
        # Build engine with this layer in FP16, rest in FP32
        mixed_outputs = run_inference(
            model_path, 
            test_inputs, 
            fp16_layers={layer_name}
        )
        
        # Compare outputs
        diff = compute_difference(fp32_outputs, mixed_outputs)
        
        if diff > threshold:
            sensitive_layers.add(layer_name)
            print(f"Layer {layer_name} is sensitive (diff: {diff})")
    
    return sensitive_layers
```

### 2. Validate Mixed Precision Engines

Always validate your mixed precision engine:

```python
def validate_engine(fp32_engine, mixed_engine, test_data):
    """
    Validate mixed precision engine against FP32 baseline.
    """
    fp32_outputs = run_engine(fp32_engine, test_data)
    mixed_outputs = run_engine(mixed_engine, test_data)
    
    # Compute metrics
    mse = np.mean((fp32_outputs - mixed_outputs) ** 2)
    max_diff = np.max(np.abs(fp32_outputs - mixed_outputs))
    psnr = compute_psnr(fp32_outputs, mixed_outputs)
    
    print(f"MSE: {mse}")
    print(f"Max Diff: {max_diff}")
    print(f"PSNR: {psnr} dB")
    
    # For image restoration, visualize differences
    if is_image_task:
        visualize_difference(fp32_outputs, mixed_outputs)
    
    return mse < threshold
```

### 3. Layer Selection Strategy

For image restoration models:

**Keep in FP32**:
- Output layers (final reconstruction)
- Attention mechanisms
- Normalization layers (if sensitive)
- Upsampling layers
- Residual connections (if sensitive)

**Safe for FP16**:
- Early convolution layers
- Downsampling layers
- Most activation functions
- Pooling layers

### 4. Performance vs. Accuracy Trade-off

```
┌─────────────────────────────────────────────────────┐
│                                                     │
│  Pure FP32        Mixed Precision      Pure FP16   │
│     ↓                   ↓                  ↓        │
│  Slowest            Balanced            Fastest     │
│  Best Quality    Good Quality      Acceptable      │
│                                                     │
└─────────────────────────────────────────────────────┘
```

Target: 80-90% of layers in FP16 for good speedup while maintaining quality.

## Troubleshooting

### Issue 1: Mixed Precision Engine Differs from FP32

**Symptoms**:
- Visual artifacts in output
- Numerical differences > expected
- Quality degradation

**Solutions**:
1. Verify you're using the Python API approach (not trtexec with `--fp16`)
2. Check that sensitive layers are marked as FP32
3. Disable TF32: `config.clear_flag(trt.BuilderFlag.TF32)`
4. Use `OBEY_PRECISION_CONSTRAINTS`
5. Validate layer-by-layer

### Issue 2: No Performance Improvement

**Symptoms**:
- Mixed precision engine is as slow as FP32
- No speedup observed

**Solutions**:
1. Ensure enough layers are in FP16 (target: 80%+)
2. Check that FP16 layers are compute-intensive (convolutions, matmuls)
3. Verify GPU supports FP16 (Tensor Cores)
4. Profile the engine to see actual layer precisions

### Issue 3: Build Failures

**Symptoms**:
- Engine build fails
- "No implementation found" errors

**Solutions**:
1. Check layer compatibility with specified precision
2. Some layers may not support FP16 on your GPU
3. Use `PREFER` instead of `OBEY` constraints
4. Check TensorRT version compatibility

### Issue 4: Inconsistent Results

**Symptoms**:
- Results vary between runs
- Non-deterministic behavior

**Solutions**:
1. Disable TF32: `config.clear_flag(trt.BuilderFlag.TF32)`
2. Use `--noTF32` flag in trtexec
3. Set `CUDA_FORCE_PTX_JIT=0`
4. Use consistent input data types

## Example: Image Restoration Model

Here's a complete example for an image restoration model:

```python
#!/usr/bin/env python3
"""
Example: Building mixed precision engine for image restoration.
"""

import tensorrt as trt
import numpy as np
from PIL import Image

# Layers identified as sensitive through testing
SENSITIVE_LAYERS = {
    "/reconstruction/output/Conv",
    "/reconstruction/attention/MatMul",
    "/reconstruction/attention/Softmax",
    "/reconstruction/residual_add",
}

def build_image_restoration_engine(onnx_path, engine_path):
    """Build optimized mixed precision engine for image restoration."""
    
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, logger)
    
    # Parse model
    print("Parsing ONNX model...")
    with open(onnx_path, 'rb') as f:
        if not parser.parse(f.read()):
            for error in range(parser.num_errors):
                print(parser.get_error(error))
            return False
    
    # Configure builder
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    config.set_flag(trt.BuilderFlag.FP16)
    config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
    config.clear_flag(trt.BuilderFlag.TF32)
    
    # Set layer precisions
    print("Configuring layer precisions...")
    fp16_count = 0
    fp32_count = 0
    
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        
        # Default to FP32
        layer.precision = trt.DataType.FLOAT
        for j in range(layer.num_outputs):
            layer.set_output_type(j, trt.DataType.FLOAT)
        fp32_count += 1
        
        # Enable FP16 for non-sensitive layers
        if layer.name not in SENSITIVE_LAYERS:
            # Check if layer is suitable for FP16
            if layer.type in [
                trt.LayerType.CONVOLUTION,
                trt.LayerType.FULLY_CONNECTED,
                trt.LayerType.ACTIVATION,
                trt.LayerType.POOLING,
            ]:
                layer.precision = trt.DataType.HALF
                for j in range(layer.num_outputs):
                    layer.set_output_type(j, trt.DataType.HALF)
                fp16_count += 1
                fp32_count -= 1
    
    print(f"FP32 layers: {fp32_count}")
    print(f"FP16 layers: {fp16_count}")
    print(f"FP16 ratio: {fp16_count / (fp16_count + fp32_count) * 100:.1f}%")
    
    # Build engine
    print("Building engine...")
    serialized_engine = builder.build_serialized_network(network, config)
    
    if serialized_engine is None:
        print("Failed to build engine")
        return False
    
    # Save engine
    with open(engine_path, 'wb') as f:
        f.write(serialized_engine)
    
    print(f"Engine saved to {engine_path}")
    print(f"Engine size: {len(serialized_engine) / (1024*1024):.2f} MB")
    
    return True

def validate_engine(engine_path, test_image_path):
    """Validate the mixed precision engine."""
    
    # Load test image
    image = Image.open(test_image_path)
    input_data = np.array(image).astype(np.float32) / 255.0
    
    # Run inference
    # (Implementation depends on your inference code)
    
    print("Validation complete")

if __name__ == "__main__":
    build_image_restoration_engine(
        "image_restoration.onnx",
        "image_restoration_mixed.trt"
    )
```

## Conclusion

Building mixed precision TensorRT engines with FP32 as the default requires using the Python API. The `trtexec` command-line tool is limited to FP16-default scenarios. Use the provided utility script or implement your own builder using the examples in this guide.

For precision-sensitive applications like image restoration:
1. Start with pure FP32 as baseline
2. Identify non-sensitive layers through testing
3. Build mixed precision engine using Python API
4. Validate outputs thoroughly
5. Iterate until you achieve the desired performance/quality balance

## Additional Resources

- [TensorRT Developer Guide - Mixed Precision](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#mixed-precision)
- [TensorRT Python API Documentation](https://docs.nvidia.com/deeplearning/tensorrt/api/python_api/)
- [TensorRT Best Practices Guide](https://docs.nvidia.com/deeplearning/tensorrt/best-practices/)
- [Mixed Precision Builder Utility](../tools/mixed_precision_builder.py)
