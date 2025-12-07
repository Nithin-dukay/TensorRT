# FP16 Conversion Guide for TensorRT 10.12+

## Overview

This guide addresses the deprecation of `BuilderFlag.FP16` in TensorRT 10.12+ and provides recommended approaches for converting models from FP32 to FP16 precision, including mixed-precision scenarios where certain layers (e.g., embeddings, classifiers) need to remain in FP32.

## Background

Starting with TensorRT 10.12, the `BuilderFlag.FP16` flag has been deprecated in favor of **strong typing**, which provides more explicit and fine-grained control over layer precision. While the deprecated flag still works in TensorRT 10.13, it's recommended to migrate to the new approach for future compatibility.

### Why Strong Typing?

Strong typing provides:
- **Explicit precision control**: Each layer's precision is explicitly defined
- **Better debugging**: Easier to identify precision-related issues
- **Mixed precision support**: Fine-grained control over which layers use which precision
- **Future-proof**: Aligns with TensorRT's evolution toward more explicit type management

## Recommended Approaches

### Method 1: Strong Typing with Polygraphy (Recommended for TensorRT 10.12+)

This is the **recommended approach** for new projects and when using ONNX models.

```python
import subprocess

def build_engine_with_strong_typing(onnx_path, engine_path, fp16=True):
    """
    Build TensorRT engine using strong typing (recommended for TensorRT 10.12+)
    """
    cmd = [
        "polygraphy", "convert", onnx_path,
        "--convert-to", "trt",
        "--output", engine_path,
        "--strongly-typed",  # Enable strong typing
    ]
    
    if fp16:
        cmd.append("--fp16")
    
    # Optional: Add precision constraints
    cmd.extend(["--precision-constraints", "obey"])  # or "prefer" or "none"
    
    subprocess.run(cmd, check=True)
    print(f"Engine built successfully: {engine_path}")
```

**Pros:**
- Future-proof and recommended by NVIDIA
- Works seamlessly with Polygraphy tooling
- Explicit precision management
- Better error messages

**Cons:**
- Requires understanding of strong typing concepts
- May need more configuration for complex mixed-precision scenarios

### Method 2: Layer-Level Precision Control (For Mixed Precision)

Use this approach when you need **fine-grained control** over individual layer precision, such as keeping embeddings and classifiers in FP32 while running the rest of the model in FP16.

```python
import tensorrt as trt

def build_engine_with_layer_precision(network, config):
    """
    Build engine with layer-level precision control for mixed precision.
    This is ideal for keeping specific layers (embeddings, classifiers) in FP32.
    """
    # Enable FP16 mode globally
    config.set_flag(trt.BuilderFlag.FP16)
    
    # Enable precision constraints to enforce layer-specific precision
    config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
    
    # Iterate through layers and set precision for specific layers
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        layer_name = layer.name
        
        # Keep embedding and classifier layers in FP32
        if any(keyword in layer_name.lower() for keyword in 
               ['embedding', 'classifier', 'head', 'output_dense']):
            layer.precision = trt.DataType.FLOAT
            print(f"Layer {layer_name} set to FP32")
        else:
            # Let other layers use FP16
            layer.precision = trt.DataType.HALF
    
    # Optionally set output types for specific layers
    # This is useful when you need to ensure specific output precision
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        if 'embedding' in layer.name.lower():
            layer.set_output_type(0, trt.DataType.FLOAT)
```

**Pros:**
- Maximum control over individual layer precision
- Perfect for mixed-precision scenarios
- Can target specific layers by name pattern

**Cons:**
- Requires manual iteration through layers
- More verbose code
- Need to know layer names in advance

### Method 3: Legacy BuilderFlag.FP16 (Deprecated but Functional)

This approach still works in TensorRT 10.13 but is **deprecated** and should only be used for maintaining legacy code.

```python
import tensorrt as trt

def build_engine_legacy_fp16(network, config):
    """
    Legacy approach using BuilderFlag.FP16 (deprecated in TensorRT 10.12+)
    Still functional but not recommended for new projects.
    """
    # Enable FP16 mode (deprecated but still works)
    config.set_flag(trt.BuilderFlag.FP16)
    
    # Optional: Enable strict precision mode
    config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
    config.set_flag(trt.BuilderFlag.DIRECT_IO)
    config.set_flag(trt.BuilderFlag.REJECT_EMPTY_ALGORITHMS)
```

**Pros:**
- Simple and straightforward
- Minimal code changes from older TensorRT versions

**Cons:**
- Deprecated and may be removed in future versions
- Less control over mixed precision
- Not recommended for new projects

## Complete Example: ModernBERT with Mixed Precision

Here's a complete example for converting a ModernBERT model to FP16 while keeping embeddings and classifier in FP32:

```python
import tensorrt as trt
import numpy as np

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

def build_modernbert_mixed_precision(onnx_path, engine_path):
    """
    Build ModernBERT engine with FP16 for most layers,
    but keep embeddings and classifier in FP32 for better accuracy.
    """
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, TRT_LOGGER)
    
    # Parse ONNX model
    with open(onnx_path, 'rb') as model:
        if not parser.parse(model.read()):
            print('ERROR: Failed to parse the ONNX file.')
            for error in range(parser.num_errors):
                print(parser.get_error(error))
            return None
    
    # Configure builder
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)  # 4GB
    
    # Enable FP16 mode
    config.set_flag(trt.BuilderFlag.FP16)
    config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
    
    # Set layer-specific precision
    layers_to_keep_fp32 = [
        'embedding',      # Word embeddings
        'embeddings',     # Token embeddings
        'position',       # Position embeddings
        'classifier',     # Classification head
        'pooler',         # Pooling layer
        'output_dense',   # Final output layer
    ]
    
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        layer_name = layer.name.lower()
        
        # Check if this layer should stay in FP32
        should_be_fp32 = any(keyword in layer_name for keyword in layers_to_keep_fp32)
        
        if should_be_fp32:
            layer.precision = trt.DataType.FLOAT
            # Also set output type to ensure downstream layers receive FP32
            for j in range(layer.num_outputs):
                layer.set_output_type(j, trt.DataType.FLOAT)
            print(f"[FP32] {layer.name}")
        else:
            layer.precision = trt.DataType.HALF
            print(f"[FP16] {layer.name}")
    
    # Build engine
    serialized_engine = builder.build_serialized_network(network, config)
    
    if serialized_engine is None:
        print('ERROR: Failed to build the engine.')
        return None
    
    # Save engine
    with open(engine_path, 'wb') as f:
        f.write(serialized_engine)
    
    print(f"Engine saved to {engine_path}")
    return serialized_engine
```

## Using Polygraphy for Strong Typing (Recommended)

For ONNX models, using Polygraphy with strong typing is the simplest approach:

```bash
# Basic FP16 conversion with strong typing
polygraphy convert model.onnx \
    --convert-to trt \
    --output model.engine \
    --strongly-typed \
    --fp16 \
    --precision-constraints obey

# With optimization level and workspace size
polygraphy convert model.onnx \
    --convert-to trt \
    --output model.engine \
    --strongly-typed \
    --fp16 \
    --builder-optimization-level 5 \
    --workspace 4G \
    --precision-constraints prefer
```

### Precision Constraints Options:
- **`none`**: No constraints, TensorRT can choose any precision
- **`prefer`**: Prefer specified precision but allow fallback
- **`obey`**: Strictly enforce specified precision (may fail if not supported)

## Best Practices

### 1. **Identify Precision-Sensitive Layers**

Certain layers benefit from higher precision:
- **Embeddings**: Word, token, and position embeddings
- **Normalization layers**: LayerNorm, BatchNorm (sometimes)
- **Classifier/Output layers**: Final prediction layers
- **Loss-sensitive operations**: Softmax, attention scores

### 2. **Test Accuracy After Conversion**

Always validate model accuracy after FP16 conversion:

```python
def validate_accuracy(engine_path, test_data):
    """
    Validate model accuracy after FP16 conversion
    """
    # Load engine and run inference
    # Compare outputs with FP32 baseline
    # Check if accuracy degradation is acceptable
    pass
```

### 3. **Use Profiling to Identify Issues**

Enable verbose profiling to debug precision issues:

```python
config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
```

### 4. **Consider Calibration for INT8**

If FP16 doesn't provide enough speedup, consider INT8 with calibration:

```python
config.set_flag(trt.BuilderFlag.INT8)
config.int8_calibrator = MyCalibrator(...)
```

## Migration Checklist

If you're migrating from `BuilderFlag.FP16` to strong typing:

- [ ] Replace `BuilderFlag.FP16` with `--strongly-typed` flag in Polygraphy
- [ ] Add `--fp16` flag to enable FP16 precision
- [ ] Set `--precision-constraints` appropriately
- [ ] Test model accuracy with new approach
- [ ] Update documentation and scripts
- [ ] Consider layer-level precision for mixed precision needs

## Common Issues and Solutions

### Issue 1: Accuracy Degradation

**Solution**: Keep precision-sensitive layers in FP32 using Method 2 (layer-level control).

### Issue 2: Build Failures with Strong Typing

**Solution**: Use `--precision-constraints prefer` instead of `obey` to allow fallback.

### Issue 3: Performance Not Improved

**Solution**: 
- Ensure GPU supports FP16 (Compute Capability >= 6.0)
- Check if model is memory-bound rather than compute-bound
- Profile to identify bottlenecks

## References

- [TensorRT Developer Guide - Reduced Precision](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#reduced-precision)
- [TensorRT Python API - BuilderConfig](https://docs.nvidia.com/deeplearning/tensorrt/api/python_api/infer/Core/BuilderConfig.html)
- [Polygraphy Documentation](https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy)
- TensorRT OSS Examples:
  - `demo/BERT/builder.py` - Layer-level precision control
  - `demo/Diffusion/demo_diffusion/engine.py` - Strong typing example
  - `samples/python/efficientdet/build_engine.py` - Mixed precision example

## Conclusion

For **TensorRT 10.12+**, the recommended approach is:

1. **Use strong typing with Polygraphy** for simple FP16 conversion
2. **Use layer-level precision control** for mixed precision scenarios (keeping embeddings/classifiers in FP32)
3. **Avoid `BuilderFlag.FP16`** for new projects (deprecated)

The strong typing approach provides better control, clearer semantics, and is the future direction of TensorRT precision management.
