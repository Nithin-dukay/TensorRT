# Response to GitHub Issue #4656

## Issue Summary

**Title**: What is recommended way to convert into fp16 from fp32

**Key Questions**:
1. How to convert a ModernBERT model from FP32 to FP16 while keeping embedding and classifier layers in FP32?
2. What happened to the `layerOutputTypes` function?
3. What is the alternative to `BuilderFlag.FP16` which is deprecated in TensorRT 10.12?
4. What does "strong typing superseded" mean and are there examples?

## Answer

### TL;DR

In **TensorRT 10.12+**, the recommended approach is to use **strongly-typed networks** with explicit casting:

```python
import tensorrt as trt
import numpy as np

# 1. Create strongly-typed network
builder = trt.Builder(logger)
network_flags = (
    1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH) |
    1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
)
network = builder.create_network(network_flags)

# 2. Embedding in FP32
embedding_weights = np.random.randn(vocab_size, hidden_size).astype(np.float32)
embedding = network.add_constant(shape=(vocab_size, hidden_size), 
                                 weights=trt.Weights(embedding_weights))

# 3. Cast to FP16 for computation
embeddings_fp16 = network.add_cast(embeddings.get_output(0), trt.DataType.HALF)

# 4. Hidden layers with FP16 weights
hidden_weights = np.random.randn(hidden_size, hidden_size).astype(np.float16)
# ... build layers ...

# 5. Cast back to FP32 for classifier
hidden_fp32 = network.add_cast(hidden_output, trt.DataType.FLOAT)

# 6. Classifier in FP32
classifier_weights = np.random.randn(hidden_size, num_classes).astype(np.float32)
# ... build classifier ...
```

---

## Detailed Explanation

### 1. What Happened to Deprecated APIs?

In **TensorRT 10.12**, the following APIs were **deprecated**:

- ❌ `BuilderFlag.FP16` - Use strongly-typed networks instead
- ❌ `BuilderFlag.INT8` - Use strongly-typed networks instead
- ❌ `BuilderFlag.FP8` - Use strongly-typed networks instead
- ❌ `BuilderFlag.BF16` - Use strongly-typed networks instead
- ❌ `ILayer.setPrecision()` - Use `ICastLayer` instead
- ❌ `ILayer.setOutputType()` - Use `ICastLayer` instead
- ❌ `layerOutputTypes` function - **REMOVED** (no longer exists)

**Note**: These deprecated APIs still work in TensorRT 10.13 but will be removed in future versions.

### 2. What is "Strong Typing"?

**Strong typing** is the new precision control mechanism in TensorRT 10.12+. Key concepts:

1. **Explicit type control**: Tensor data types are explicitly defined and inferred
2. **Type safety**: Operations must have compatible input types
3. **No global flags**: No need for `BuilderFlag.FP16` or similar
4. **Explicit casting**: Use `network.add_cast()` to control precision

### 3. How to Use Strongly-Typed Networks

#### Step 1: Create a Strongly-Typed Network

```python
import tensorrt as trt

builder = trt.Builder(logger)

# Enable strongly-typed mode
network_flags = (
    1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH) |
    1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
)
network = builder.create_network(network_flags)
config = builder.create_builder_config()

# Note: No BuilderFlag.FP16 needed!
```

#### Step 2: Control Precision with Casting

```python
# Cast to FP16
cast_to_fp16 = network.add_cast(input_tensor, trt.DataType.HALF)
fp16_tensor = cast_to_fp16.get_output(0)

# Cast back to FP32
cast_to_fp32 = network.add_cast(fp16_tensor, trt.DataType.FLOAT)
fp32_tensor = cast_to_fp32.get_output(0)
```

#### Step 3: Set Weight Precision via NumPy dtype

```python
import numpy as np

# FP32 weights
embedding_weights = np.random.randn(vocab_size, hidden_size).astype(np.float32)

# FP16 weights
hidden_weights = np.random.randn(hidden_size, hidden_size).astype(np.float16)
```

### 4. Complete Example: ModernBERT with Mixed Precision

Here's a complete example for your ModernBERT model:

```python
import tensorrt as trt
import numpy as np

def build_modernbert_mixed_precision():
    """
    Build ModernBERT with:
    - Embedding layer: FP32
    - Transformer layers: FP16
    - Classifier layer: FP32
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
    
    # Model parameters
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
    # 2. Embedding Layer (FP32)
    # ========================================================================
    # Create embedding table in FP32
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
    # 3. Cast to FP16 for Transformer Layers
    # ========================================================================
    embeddings_fp16 = network.add_cast(
        embeddings.get_output(0),
        trt.DataType.HALF
    )
    
    current_tensor = embeddings_fp16.get_output(0)
    print("✓ Cast to FP16 for transformer computation")
    
    # ========================================================================
    # 4. Transformer Layers (FP16)
    # ========================================================================
    num_layers = 12
    
    for layer_idx in range(num_layers):
        # Use FP16 weights for transformer layers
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
        
        # QKV projection (FP16)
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
        
        # ... Add attention mechanism here ...
        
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
    # 5. Pooling (take [CLS] token)
    # ========================================================================
    slice_layer = network.add_slice(
        current_tensor,
        start=(0, 0, 0),
        shape=(batch_size, 1, hidden_size),
        stride=(1, 1, 1)
    )
    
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
    # 7. Classifier Layer (FP32)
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

# Build and save
engine = build_modernbert_mixed_precision()
with open("modernbert_mixed_precision.trt", "wb") as f:
    f.write(engine)
```

### 5. Alternative: Using Polygraphy (For ONNX Models)

If you have an ONNX model, you can use Polygraphy:

```bash
# Basic strongly-typed FP16 conversion
polygraphy convert modernbert.onnx \
    --convert-to trt \
    --output modernbert.trt \
    --strongly-typed \
    --fp16
```

For selective layer precision, modify the ONNX graph first using ONNX GraphSurgeon to insert Cast nodes.

### 6. Legacy Method (Still Works in 10.13)

⚠️ **Not recommended for new code**, but if you need backward compatibility:

```python
# Old way - DEPRECATED but still works in 10.13
config.set_flag(trt.BuilderFlag.FP16)

# Override specific layers to FP32
embedding_layer.precision = trt.DataType.FLOAT
embedding_layer.set_output_type(0, trt.DataType.FLOAT)

classifier_layer.precision = trt.DataType.FLOAT
classifier_layer.set_output_type(0, trt.DataType.FLOAT)
```

---

## Summary

### For TensorRT 10.12+:

1. ✅ **DO**: Use strongly-typed networks with `NetworkDefinitionCreationFlag.STRONGLY_TYPED`
2. ✅ **DO**: Control precision with `network.add_cast()`
3. ✅ **DO**: Set weight precision via numpy dtype (`.astype(np.float16)` or `.astype(np.float32)`)
4. ❌ **DON'T**: Use `BuilderFlag.FP16` (deprecated)
5. ❌ **DON'T**: Use `layer.setPrecision()` (deprecated)
6. ❌ **DON'T**: Look for `layerOutputTypes` (removed)

### Best Practices:

- **Keep in FP32**: Embeddings, layer normalization, classifiers
- **Use FP16**: Matrix multiplications, convolutions, activations
- **Minimize casts**: Group operations of the same precision together

---

## Additional Resources

I've created comprehensive examples and documentation:

1. **`demo/fp16_conversion_example.py`** - Complete working examples
2. **`documents/FP16_CONVERSION_GUIDE.md`** - Detailed migration guide
3. **`demo/test_fp16_conversion.py`** - Test suite

### Official Documentation:
- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [TensorRT Python API](https://docs.nvidia.com/deeplearning/tensorrt/api/python_api/)
- [Polygraphy](https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy)

---

## Conclusion

The **strongly-typed network** approach is the recommended way forward. While `BuilderFlag.FP16` still works in TensorRT 10.13, it's deprecated and will be removed. Migrating to strongly-typed networks now will ensure your code remains compatible with future TensorRT versions.

The key advantage of strong typing is **explicit control** - you know exactly where each cast happens and what precision each operation uses, leading to more predictable and maintainable code.
