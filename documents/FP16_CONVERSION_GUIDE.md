# TensorRT FP16 Conversion Guide (TensorRT 10.12+)

## Overview

This guide addresses GitHub Issue #4656 and provides comprehensive solutions for converting FP32 models to FP16 while maintaining selective layers (like embeddings and classifiers) in FP32 precision.

## Important Changes in TensorRT 10.12+

### Deprecated APIs
- `BuilderFlag.FP16` - **DEPRECATED** in TensorRT 10.12
- `BuilderFlag.INT8` - **DEPRECATED** in TensorRT 10.12
- `BuilderFlag.FP8` - **DEPRECATED** in TensorRT 10.12
- `BuilderFlag.BF16` - **DEPRECATED** in TensorRT 10.12
- `BuilderFlag.OBEY_PRECISION_CONSTRAINTS` - **DEPRECATED** in TensorRT 10.12
- `BuilderFlag.PREFER_PRECISION_CONSTRAINTS` - **DEPRECATED** in TensorRT 10.12
- `ILayer.setPrecision()` - **DEPRECATED** in TensorRT 10.12
- `ILayer.setOutputType()` - **DEPRECATED** in TensorRT 10.12 (for most layers)
- `layerOutputTypes` function - **REMOVED** in TensorRT 10.12

### Replacement: Strong Typing

All deprecated precision control APIs have been superseded by **strong typing**. In strongly-typed networks:

1. Tensor data types are inferred from network input types and operator specifications
2. Precision is controlled explicitly using `ICastLayer` (via `add_cast()` in Python)
3. No global precision flags are needed
4. Type inference follows strict rules based on input types and operations

## Recommended Approaches

### Approach 1: Strongly-Typed Networks (Recommended for TensorRT 10.12+)

This is the **recommended approach** for all new development.

#### Key Concepts

1. **Create a strongly-typed network:**
   ```python
   import tensorrt as trt
   
   builder = trt.Builder(logger)
   network_flags = (
       1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH) |
       1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
   )
   network = builder.create_network(network_flags)
   ```

2. **Control precision with explicit casting:**
   ```python
   # Cast to FP16 for computation
   cast_to_fp16 = network.add_cast(input_tensor, trt.DataType.HALF)
   fp16_tensor = cast_to_fp16.get_output(0)
   
   # Cast back to FP32 for specific layers
   cast_to_fp32 = network.add_cast(fp16_tensor, trt.DataType.FLOAT)
   fp32_tensor = cast_to_fp32.get_output(0)
   ```

3. **Set weight precision via numpy dtype:**
   ```python
   # FP32 weights
   embedding_weights = np.random.randn(vocab_size, hidden_size).astype(np.float32)
   
   # FP16 weights
   hidden_weights = np.random.randn(hidden_size, hidden_size).astype(np.float16)
   ```

#### Complete Example: ModernBERT with Mixed Precision

```python
import tensorrt as trt
import numpy as np

def build_modernbert_fp16_engine():
    """
    Build ModernBERT engine with:
    - Embedding layer in FP32
    - Transformer layers in FP16
    - Classifier layer in FP32
    """
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    
    # Create strongly-typed network
    network_flags = (
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH) |
        1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    )
    network = builder.create_network(network_flags)
    config = builder.create_builder_config()
    
    # Network parameters
    batch_size = 1
    seq_length = 512
    vocab_size = 30522
    hidden_size = 768
    num_classes = 2
    
    # ========================================================================
    # 1. Input Layer
    # ========================================================================
    input_ids = network.add_input(
        name="input_ids",
        dtype=trt.int32,
        shape=(batch_size, seq_length)
    )
    
    # ========================================================================
    # 2. Embedding Layer (FP32 for numerical stability)
    # ========================================================================
    embedding_weights = np.random.randn(vocab_size, hidden_size).astype(np.float32)
    embedding_table = network.add_constant(
        shape=(vocab_size, hidden_size),
        weights=trt.Weights(embedding_weights)
    )
    
    # Cast input_ids to int64 for gather
    input_ids_int64 = network.add_cast(input_ids, trt.DataType.INT64)
    
    # Embedding lookup (output is FP32)
    embeddings = network.add_gather(
        embedding_table.get_output(0),
        input_ids_int64.get_output(0),
        axis=0
    )
    
    print("✓ Embedding layer: FP32")
    
    # ========================================================================
    # 3. Cast to FP16 for Transformer Computation
    # ========================================================================
    embeddings_fp16 = network.add_cast(
        embeddings.get_output(0),
        trt.DataType.HALF
    )
    
    current_tensor = embeddings_fp16.get_output(0)
    print("✓ Cast embeddings to FP16")
    
    # ========================================================================
    # 4. Transformer Layers (FP16)
    # ========================================================================
    num_layers = 12
    
    for layer_idx in range(num_layers):
        # Self-attention weights (FP16)
        qkv_weights = np.random.randn(hidden_size, 3 * hidden_size).astype(np.float16)
        qkv_bias = np.random.randn(3 * hidden_size).astype(np.float16)
        
        qkv_w = network.add_constant(
            shape=(hidden_size, 3 * hidden_size),
            weights=trt.Weights(qkv_weights)
        )
        qkv_b = network.add_constant(
            shape=(3 * hidden_size,),
            weights=trt.Weights(qkv_bias)
        )
        
        # QKV projection
        qkv = network.add_matrix_multiply(
            current_tensor,
            trt.MatrixOperation.NONE,
            qkv_w.get_output(0),
            trt.MatrixOperation.TRANSPOSE
        )
        
        qkv_biased = network.add_elementwise(
            qkv.get_output(0),
            qkv_b.get_output(0),
            trt.ElementWiseOperation.SUM
        )
        
        # Simplified: Skip actual attention mechanism for brevity
        # In real implementation, add multi-head attention here
        
        # Feed-forward network (FP16)
        ffn_weights = np.random.randn(hidden_size, hidden_size).astype(np.float16)
        ffn_bias = np.random.randn(hidden_size).astype(np.float16)
        
        ffn_w = network.add_constant(
            shape=(hidden_size, hidden_size),
            weights=trt.Weights(ffn_weights)
        )
        ffn_b = network.add_constant(
            shape=(hidden_size,),
            weights=trt.Weights(ffn_bias)
        )
        
        ffn = network.add_matrix_multiply(
            qkv_biased.get_output(0),
            trt.MatrixOperation.NONE,
            ffn_w.get_output(0),
            trt.MatrixOperation.TRANSPOSE
        )
        
        ffn_biased = network.add_elementwise(
            ffn.get_output(0),
            ffn_b.get_output(0),
            trt.ElementWiseOperation.SUM
        )
        
        # Activation
        activated = network.add_activation(
            ffn_biased.get_output(0),
            trt.ActivationType.GELU
        )
        
        current_tensor = activated.get_output(0)
    
    print(f"✓ {num_layers} Transformer layers: FP16")
    
    # ========================================================================
    # 5. Pooling (take first token - [CLS])
    # ========================================================================
    # Slice to get [CLS] token (first token)
    slice_layer = network.add_slice(
        current_tensor,
        start=(0, 0, 0),
        shape=(batch_size, 1, hidden_size),
        stride=(1, 1, 1)
    )
    
    # Squeeze sequence dimension
    squeeze_layer = network.add_shuffle(slice_layer.get_output(0))
    squeeze_layer.reshape_dims = (batch_size, hidden_size)
    
    # ========================================================================
    # 6. Cast back to FP32 for Classifier
    # ========================================================================
    pooled_fp32 = network.add_cast(
        squeeze_layer.get_output(0),
        trt.DataType.FLOAT
    )
    
    print("✓ Cast back to FP32 for classifier")
    
    # ========================================================================
    # 7. Classifier Layer (FP32 for output stability)
    # ========================================================================
    classifier_weights = np.random.randn(hidden_size, num_classes).astype(np.float32)
    classifier_bias = np.random.randn(num_classes).astype(np.float32)
    
    classifier_w = network.add_constant(
        shape=(hidden_size, num_classes),
        weights=trt.Weights(classifier_weights)
    )
    classifier_b = network.add_constant(
        shape=(num_classes,),
        weights=trt.Weights(classifier_bias)
    )
    
    logits = network.add_matrix_multiply(
        pooled_fp32.get_output(0),
        trt.MatrixOperation.NONE,
        classifier_w.get_output(0),
        trt.MatrixOperation.NONE
    )
    
    logits_biased = network.add_elementwise(
        logits.get_output(0),
        classifier_b.get_output(0),
        trt.ElementWiseOperation.SUM
    )
    
    print("✓ Classifier layer: FP32")
    
    # ========================================================================
    # 8. Mark Output
    # ========================================================================
    output = logits_biased.get_output(0)
    output.name = "logits"
    output.dtype = trt.DataType.FLOAT
    network.mark_output(output)
    
    # ========================================================================
    # 9. Build Engine
    # ========================================================================
    print("\n⏳ Building engine...")
    serialized_engine = builder.build_serialized_network(network, config)
    
    if serialized_engine is None:
        raise RuntimeError("Failed to build engine")
    
    print("✅ Engine built successfully!")
    print(f"   - Embedding: FP32")
    print(f"   - Transformers: FP16")
    print(f"   - Classifier: FP32")
    
    return serialized_engine

# Build the engine
engine = build_modernbert_fp16_engine()

# Save to file
with open("modernbert_mixed_precision.trt", "wb") as f:
    f.write(engine)
```

### Approach 2: Using Polygraphy (For ONNX Models)

Polygraphy is a high-level tool that simplifies TensorRT engine building.

#### Basic Usage

```bash
# Convert ONNX to TensorRT with strongly-typed FP16
polygraphy convert model.onnx \
    --convert-to trt \
    --output model.trt \
    --strongly-typed \
    --fp16
```

#### Selective Layer Precision with ONNX GraphSurgeon

For keeping specific layers in FP32, modify the ONNX graph:

```python
import onnx
import onnx_graphsurgeon as gs
import numpy as np

# Load ONNX model
graph = gs.import_onnx(onnx.load("modernbert.onnx"))

# Find the embedding output tensor
embedding_output = None
for node in graph.nodes:
    if node.name == "embedding":
        embedding_output = node.outputs[0]
        break

# Insert Cast to FP16 after embedding
cast_to_fp16 = gs.Node(
    op="Cast",
    name="cast_embedding_to_fp16",
    attrs={"to": onnx.TensorProto.FLOAT16}
)
cast_to_fp16.inputs = [embedding_output]
cast_fp16_output = gs.Variable(
    name="embedding_fp16",
    dtype=np.float16
)
cast_to_fp16.outputs = [cast_fp16_output]

# Update downstream nodes to use FP16 tensor
for node in graph.nodes:
    for i, inp in enumerate(node.inputs):
        if inp == embedding_output:
            node.inputs[i] = cast_fp16_output

# Find the classifier input tensor
classifier_input = None
for node in graph.nodes:
    if node.name == "classifier":
        classifier_input = node.inputs[0]
        break

# Insert Cast to FP32 before classifier
cast_to_fp32 = gs.Node(
    op="Cast",
    name="cast_to_fp32_for_classifier",
    attrs={"to": onnx.TensorProto.FLOAT}
)
cast_fp32_input = gs.Variable(
    name="pre_classifier_fp16",
    dtype=np.float16
)
cast_to_fp32.inputs = [cast_fp32_input]
cast_to_fp32.outputs = [classifier_input]

# Update the node that feeds into classifier
for node in graph.nodes:
    for i, out in enumerate(node.outputs):
        if out == classifier_input:
            node.outputs[i] = cast_fp32_input

# Add new nodes to graph
graph.nodes.extend([cast_to_fp16, cast_to_fp32])

# Cleanup and export
graph.cleanup().toposort()
onnx.save(gs.export_onnx(graph), "modernbert_mixed_precision.onnx")

print("✓ Modified ONNX model saved")
print("  - Embedding output: FP32 → Cast to FP16")
print("  - Transformer layers: FP16")
print("  - Classifier input: FP16 → Cast to FP32")
```

Then build with Polygraphy:

```bash
polygraphy convert modernbert_mixed_precision.onnx \
    --convert-to trt \
    --output modernbert.trt \
    --strongly-typed
```

### Approach 3: Legacy Method (Deprecated, but still works in TensorRT 10.13)

⚠️ **WARNING**: This approach is deprecated and will be removed in future versions. Use only for backward compatibility.

```python
import tensorrt as trt

builder = trt.Builder(logger)
network = builder.create_network(
    1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
)
config = builder.create_builder_config()

# Enable FP16 globally (DEPRECATED)
config.set_flag(trt.BuilderFlag.FP16)

# Build network...
# (network construction code here)

# Override specific layers to FP32 (DEPRECATED)
embedding_layer.precision = trt.DataType.FLOAT
embedding_layer.set_output_type(0, trt.DataType.FLOAT)

classifier_layer.precision = trt.DataType.FLOAT
classifier_layer.set_output_type(0, trt.DataType.FLOAT)

# Build engine
engine = builder.build_serialized_network(network, config)
```

## Migration Guide: From Legacy to Strong Typing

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

## Best Practices

### 1. When to Keep Layers in FP32

Keep these layers in FP32 for numerical stability:
- **Embedding layers**: Vocabulary lookups benefit from FP32 precision
- **Layer normalization**: Variance calculations are sensitive to precision
- **Classifier/output layers**: Final predictions benefit from FP32 accuracy
- **Loss-sensitive operations**: Softmax, log operations

### 2. When to Use FP16

Use FP16 for these layers to maximize performance:
- **Matrix multiplications**: Large matmuls benefit most from FP16
- **Convolutions**: Significant speedup on Tensor Cores
- **Activation functions**: ReLU, GELU, etc. work well in FP16
- **Attention mechanisms**: QKV projections and attention scores

### 3. Memory Considerations

```python
# Store weights in target precision to save memory
fp16_weights = np.random.randn(1024, 1024).astype(np.float16)  # 2MB
fp32_weights = np.random.randn(1024, 1024).astype(np.float32)  # 4MB
```

### 4. Debugging Mixed Precision

```python
# Enable verbose logging
logger = trt.Logger(trt.Logger.VERBOSE)

# Check tensor types during network construction
print(f"Tensor dtype: {tensor.dtype}")

# Use polygraphy inspect to verify engine
# polygraphy inspect model model.trt --show layers
```

## Common Issues and Solutions

### Issue 1: "setPrecision() not allowed in strongly-typed network"

**Problem**: Using deprecated APIs in strongly-typed network.

**Solution**: Remove `setPrecision()` calls and use `add_cast()` instead.

```python
# Wrong
layer.setPrecision(trt.DataType.HALF)

# Correct
cast_layer = network.add_cast(input_tensor, trt.DataType.HALF)
```

### Issue 2: "Type mismatch in operation"

**Problem**: Trying to perform operations on tensors with incompatible types.

**Solution**: Insert cast layers to match types.

```python
# If tensor_a is FP32 and tensor_b is FP16
cast_a = network.add_cast(tensor_a, trt.DataType.HALF)
result = network.add_elementwise(
    cast_a.get_output(0),
    tensor_b,
    trt.ElementWiseOperation.SUM
)
```

### Issue 3: "BuilderFlag.FP16 has no effect"

**Problem**: Using deprecated flag in strongly-typed network.

**Solution**: Remove the flag and use explicit casting.

```python
# Wrong
config.set_flag(trt.BuilderFlag.FP16)  # Ignored in strongly-typed mode

# Correct
# Don't set any flags, use add_cast() for precision control
```

## Performance Comparison

| Approach | Build Time | Inference Speed | Memory Usage | Flexibility |
|----------|-----------|-----------------|--------------|-------------|
| Legacy FP16 (deprecated) | Fast | Good | Medium | Limited |
| Strongly-Typed | Medium | Excellent | Low | High |
| Polygraphy | Fast | Excellent | Low | Medium |

## Frequently Asked Questions

### Q1: Does BuilderFlag.FP16 still work in TensorRT 10.13?

**A**: Yes, it still works in 10.13 but is deprecated. It will be removed in future versions. Migrate to strongly-typed networks for new projects.

### Q2: What happened to layerOutputTypes?

**A**: The `layerOutputTypes` function was removed in TensorRT 10.12. Use strongly-typed networks with explicit casting instead.

### Q3: Can I mix strongly-typed and legacy approaches?

**A**: No. Once you create a strongly-typed network, you cannot use legacy precision APIs like `setPrecision()`.

### Q4: How do I convert an existing engine to use strong typing?

**A**: You need to rebuild the engine from scratch using strongly-typed network creation. There's no automatic conversion.

### Q5: Does strong typing affect inference performance?

**A**: No. Strong typing only affects engine building. Inference performance is the same or better due to more explicit type information.

## Additional Resources

### Official Documentation
- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [TensorRT API Reference](https://docs.nvidia.com/deeplearning/tensorrt/api/)
- [TensorRT Python API](https://docs.nvidia.com/deeplearning/tensorrt/api/python_api/)

### Tools
- [Polygraphy](https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy)
- [ONNX GraphSurgeon](https://github.com/NVIDIA/TensorRT/tree/main/tools/onnx-graphsurgeon)
- [trtexec](https://github.com/NVIDIA/TensorRT/tree/main/samples/trtexec)

### Examples
- [TensorRT Samples](https://github.com/NVIDIA/TensorRT/tree/main/samples)
- [TensorRT Demos](https://github.com/NVIDIA/TensorRT/tree/main/demo)

## Summary

For TensorRT 10.12 and later:

1. ✅ **DO**: Use strongly-typed networks with `NetworkDefinitionCreationFlag.STRONGLY_TYPED`
2. ✅ **DO**: Control precision with `network.add_cast()`
3. ✅ **DO**: Set weight precision via numpy dtype
4. ❌ **DON'T**: Use `BuilderFlag.FP16` (deprecated)
5. ❌ **DON'T**: Use `layer.setPrecision()` (deprecated)
6. ❌ **DON'T**: Use `layerOutputTypes` (removed)

The strongly-typed approach provides better type safety, more explicit control, and is the future of TensorRT precision management.
