# FP16 Conversion Examples for TensorRT 10.12+

This directory contains examples and documentation for converting FP32 models to FP16 with selective layer precision in TensorRT 10.12 and later.

## Files

- **`fp16_conversion_example.py`** - Comprehensive example showing three approaches:
  1. Legacy method (deprecated but still works)
  2. Strongly-typed networks (recommended)
  3. Polygraphy command-line tool

- **`test_fp16_conversion.py`** - Test suite to verify the examples work correctly

- **`../documents/FP16_CONVERSION_GUIDE.md`** - Complete documentation and migration guide

## Quick Start

### Prerequisites

```bash
# Install TensorRT (if not already installed)
pip install tensorrt

# Install NumPy
pip install numpy
```

### Running the Examples

```bash
# Run the comprehensive example
python fp16_conversion_example.py

# Run the test suite
python test_fp16_conversion.py
```

## What's New in TensorRT 10.12+

### Deprecated APIs (Still work in 10.13 but will be removed)
- ❌ `BuilderFlag.FP16`
- ❌ `BuilderFlag.INT8`
- ❌ `BuilderFlag.FP8`
- ❌ `BuilderFlag.BF16`
- ❌ `ILayer.setPrecision()`
- ❌ `ILayer.setOutputType()`

### Removed APIs
- ❌ `layerOutputTypes` function

### New Recommended Approach
- ✅ Strongly-typed networks with `NetworkDefinitionCreationFlag.STRONGLY_TYPED`
- ✅ Explicit precision control using `ICastLayer` (`network.add_cast()`)
- ✅ Type inference based on input types and operations

## Key Concepts

### 1. Creating a Strongly-Typed Network

```python
import tensorrt as trt

builder = trt.Builder(logger)
network_flags = (
    1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH) |
    1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
)
network = builder.create_network(network_flags)
```

### 2. Controlling Precision with Casting

```python
# Cast to FP16 for computation
cast_to_fp16 = network.add_cast(input_tensor, trt.DataType.HALF)
fp16_tensor = cast_to_fp16.get_output(0)

# Cast back to FP32 for specific layers
cast_to_fp32 = network.add_cast(fp16_tensor, trt.DataType.FLOAT)
fp32_tensor = cast_to_fp32.get_output(0)
```

### 3. Setting Weight Precision

```python
import numpy as np

# FP32 weights for embedding
embedding_weights = np.random.randn(vocab_size, hidden_size).astype(np.float32)

# FP16 weights for hidden layers
hidden_weights = np.random.randn(hidden_size, hidden_size).astype(np.float16)
```

## Example: ModernBERT with Mixed Precision

```python
# 1. Create strongly-typed network
network_flags = (
    1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH) |
    1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
)
network = builder.create_network(network_flags)

# 2. Embedding layer in FP32
embedding_weights = np.random.randn(vocab_size, hidden_size).astype(np.float32)
embedding_table = network.add_constant(
    shape=(vocab_size, hidden_size),
    weights=trt.Weights(embedding_weights)
)
embeddings = network.add_gather(embedding_table.get_output(0), input_ids, axis=0)

# 3. Cast to FP16 for transformer layers
embeddings_fp16 = network.add_cast(embeddings.get_output(0), trt.DataType.HALF)

# 4. Transformer layers with FP16 weights
hidden_weights = np.random.randn(hidden_size, hidden_size).astype(np.float16)
# ... build transformer layers ...

# 5. Cast back to FP32 for classifier
hidden_fp32 = network.add_cast(hidden_output, trt.DataType.FLOAT)

# 6. Classifier layer in FP32
classifier_weights = np.random.randn(hidden_size, num_classes).astype(np.float32)
# ... build classifier ...
```

## Best Practices

### Keep in FP32
- ✅ Embedding layers (vocabulary lookups)
- ✅ Layer normalization (variance calculations)
- ✅ Classifier/output layers (final predictions)
- ✅ Loss-sensitive operations (softmax, log)

### Use FP16
- ✅ Matrix multiplications (large matmuls)
- ✅ Convolutions (Tensor Core acceleration)
- ✅ Activation functions (ReLU, GELU)
- ✅ Attention mechanisms (QKV projections)

## Using Polygraphy (For ONNX Models)

```bash
# Basic FP16 conversion with strongly-typed network
polygraphy convert model.onnx \
    --convert-to trt \
    --output model.trt \
    --strongly-typed \
    --fp16

# For selective layer precision, modify ONNX graph first:
# 1. Use ONNX GraphSurgeon to insert Cast nodes
# 2. Cast to FP16 after embedding
# 3. Cast to FP32 before classifier
# See FP16_CONVERSION_GUIDE.md for detailed examples
```

## Migration from Legacy Code

### Before (TensorRT 10.11 and earlier)
```python
# Old way - DEPRECATED
config.set_flag(trt.BuilderFlag.FP16)
layer.setPrecision(trt.DataType.FLOAT)
layer.setOutputType(0, trt.DataType.FLOAT)
```

### After (TensorRT 10.12+)
```python
# New way - RECOMMENDED
network_flags = (
    1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH) |
    1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
)
network = builder.create_network(network_flags)

# Use explicit casting
cast_layer = network.add_cast(input_tensor, trt.DataType.HALF)
```

## Troubleshooting

### Error: "setPrecision() not allowed in strongly-typed network"
**Solution**: Remove `setPrecision()` calls and use `add_cast()` instead.

### Error: "Type mismatch in operation"
**Solution**: Insert cast layers to match tensor types before operations.

### Error: "BuilderFlag.FP16 has no effect"
**Solution**: Remove the flag in strongly-typed mode; use explicit casting.

## Performance Tips

1. **Minimize casts**: Group operations of the same precision together
2. **Use FP16 for large matmuls**: Maximum Tensor Core utilization
3. **Profile your model**: Use `trtexec` or Nsight Systems to identify bottlenecks
4. **Memory bandwidth**: FP16 reduces memory traffic by 2x

## Additional Resources

- **Full Documentation**: `../documents/FP16_CONVERSION_GUIDE.md`
- **TensorRT Developer Guide**: https://docs.nvidia.com/deeplearning/tensorrt/
- **TensorRT Python API**: https://docs.nvidia.com/deeplearning/tensorrt/api/python_api/
- **Polygraphy**: https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy
- **ONNX GraphSurgeon**: https://github.com/NVIDIA/TensorRT/tree/main/tools/onnx-graphsurgeon

## GitHub Issue Reference

This example addresses **GitHub Issue #4656**: "What is recommended way to convert into fp16 from fp32"

Key points from the issue:
- ✅ `BuilderFlag.FP16` is deprecated in TensorRT 10.12
- ✅ `layerOutputTypes` function was removed in TensorRT 10.12
- ✅ Strong typing supersedes the old precision control APIs
- ✅ The deprecated APIs still work in 10.13 but will be removed

## License

Copyright (c) 2025 NVIDIA Corporation. All rights reserved.

Licensed under the Apache License, Version 2.0.
See LICENSE file in the repository root for full license text.
