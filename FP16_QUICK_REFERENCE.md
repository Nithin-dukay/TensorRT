# TensorRT FP16 Conversion Quick Reference

## TL;DR - What Changed in TensorRT 10.12+

| Old Way (Deprecated) | New Way (Recommended) |
|---------------------|----------------------|
| `config.set_flag(trt.BuilderFlag.FP16)` | Use strongly-typed networks |
| `layer.setPrecision(trt.DataType.FLOAT)` | `network.add_cast(tensor, trt.DataType.FLOAT)` |
| `layer.setOutputType(0, trt.DataType.HALF)` | `network.add_cast(tensor, trt.DataType.HALF)` |
| `layerOutputTypes` function | **REMOVED** - Use strong typing |

## Quick Start: Strongly-Typed Network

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
emb_weights = np.random.randn(vocab_size, hidden_size).astype(np.float32)
embedding = network.add_constant(shape=(vocab_size, hidden_size), 
                                 weights=trt.Weights(emb_weights))

# 3. Cast to FP16
tensor_fp16 = network.add_cast(embedding.get_output(0), trt.DataType.HALF)

# 4. Hidden layers with FP16 weights
hidden_weights = np.random.randn(hidden_size, hidden_size).astype(np.float16)

# 5. Cast back to FP32
tensor_fp32 = network.add_cast(hidden_output, trt.DataType.FLOAT)

# 6. Classifier in FP32
classifier_weights = np.random.randn(hidden_size, num_classes).astype(np.float32)
```

## Common Patterns

### Pattern 1: FP32 Embedding → FP16 Computation → FP32 Output

```python
# Embedding (FP32)
emb_weights = np.random.randn(vocab_size, hidden_size).astype(np.float32)
embeddings = network.add_gather(embedding_table, input_ids, axis=0)

# Cast to FP16
embeddings_fp16 = network.add_cast(embeddings.get_output(0), trt.DataType.HALF)

# Computation (FP16)
hidden_weights = np.random.randn(hidden_size, hidden_size).astype(np.float16)
hidden = network.add_matrix_multiply(embeddings_fp16.get_output(0), ...)

# Cast to FP32
hidden_fp32 = network.add_cast(hidden.get_output(0), trt.DataType.FLOAT)

# Output (FP32)
output_weights = np.random.randn(hidden_size, num_classes).astype(np.float32)
```

### Pattern 2: All FP16 (Maximum Performance)

```python
# Input in FP16
input_fp16 = network.add_input("input", trt.float16, shape)

# All weights in FP16
weights = np.random.randn(m, n).astype(np.float16)

# No casting needed - everything stays FP16
```

### Pattern 3: Selective Layer Precision

```python
# Layer 1: FP32
layer1_weights = np.random.randn(m, n).astype(np.float32)
layer1_out = network.add_matrix_multiply(input_fp32, ...)

# Cast to FP16 for layers 2-10
current = network.add_cast(layer1_out.get_output(0), trt.DataType.HALF)

# Layers 2-10: FP16
for i in range(2, 11):
    weights = np.random.randn(m, n).astype(np.float16)
    current = network.add_matrix_multiply(current, ...)

# Cast back to FP32 for final layer
current = network.add_cast(current, trt.DataType.FLOAT)

# Final layer: FP32
final_weights = np.random.randn(m, n).astype(np.float32)
```

## Data Type Reference

| Python | TensorRT | NumPy dtype |
|--------|----------|-------------|
| FP32 | `trt.DataType.FLOAT` or `trt.float32` | `np.float32` |
| FP16 | `trt.DataType.HALF` or `trt.float16` | `np.float16` |
| INT32 | `trt.DataType.INT32` or `trt.int32` | `np.int32` |
| INT64 | `trt.DataType.INT64` or `trt.int64` | `np.int64` |
| INT8 | `trt.DataType.INT8` or `trt.int8` | `np.int8` |
| BOOL | `trt.DataType.BOOL` or `trt.bool` | `np.bool_` |

## Best Practices Checklist

### ✅ Keep in FP32:
- [ ] Embedding layers
- [ ] Layer normalization
- [ ] Classifier/output layers
- [ ] Softmax operations
- [ ] Loss calculations

### ✅ Use FP16:
- [ ] Matrix multiplications
- [ ] Convolutions
- [ ] Activation functions
- [ ] Attention mechanisms
- [ ] Most hidden layers

### ✅ Optimization Tips:
- [ ] Minimize number of casts
- [ ] Group operations by precision
- [ ] Use FP16 for large matmuls
- [ ] Profile to find bottlenecks

## Common Errors & Fixes

### Error: "setPrecision() not allowed in strongly-typed network"
```python
# ❌ Wrong
layer.setPrecision(trt.DataType.HALF)

# ✅ Correct
cast_layer = network.add_cast(input_tensor, trt.DataType.HALF)
```

### Error: "Type mismatch in operation"
```python
# ❌ Wrong - mixing FP32 and FP16
result = network.add_elementwise(tensor_fp32, tensor_fp16, ...)

# ✅ Correct - cast to same type first
tensor_fp16_casted = network.add_cast(tensor_fp32, trt.DataType.HALF)
result = network.add_elementwise(tensor_fp16_casted.get_output(0), tensor_fp16, ...)
```

### Error: "BuilderFlag.FP16 has no effect"
```python
# ❌ Wrong - flag ignored in strongly-typed mode
config.set_flag(trt.BuilderFlag.FP16)

# ✅ Correct - don't use flags, use casting
# (no flag needed in strongly-typed networks)
```

## Polygraphy Commands

### Basic FP16 Conversion
```bash
polygraphy convert model.onnx \
    --convert-to trt \
    --output model.trt \
    --strongly-typed \
    --fp16
```

### With Optimization Profiles
```bash
polygraphy convert model.onnx \
    --convert-to trt \
    --output model.trt \
    --strongly-typed \
    --fp16 \
    --trt-min-shapes input:[1,128] \
    --trt-opt-shapes input:[8,128] \
    --trt-max-shapes input:[32,128]
```

### Inspect Engine
```bash
polygraphy inspect model model.trt --show layers
```

## Migration Checklist

### From Legacy to Strong Typing:

- [ ] Remove `config.set_flag(trt.BuilderFlag.FP16)`
- [ ] Add `NetworkDefinitionCreationFlag.STRONGLY_TYPED` to network creation
- [ ] Replace `layer.setPrecision()` with `network.add_cast()`
- [ ] Replace `layer.setOutputType()` with `network.add_cast()`
- [ ] Set weight precision via numpy dtype
- [ ] Test and verify precision behavior
- [ ] Profile performance

## Performance Comparison

| Approach | Build Time | Inference | Memory | Control |
|----------|-----------|-----------|---------|---------|
| Legacy FP16 | Fast | Good | Medium | Limited |
| Strongly-Typed | Medium | Excellent | Low | High |

## Version Compatibility

| TensorRT Version | BuilderFlag.FP16 | Strong Typing | Recommendation |
|-----------------|------------------|---------------|----------------|
| ≤ 10.11 | ✅ Works | ❌ Not available | Use legacy |
| 10.12 | ⚠️ Deprecated | ✅ Available | Use strong typing |
| 10.13 | ⚠️ Deprecated | ✅ Available | Use strong typing |
| ≥ 10.14 | ❌ Removed (likely) | ✅ Available | Use strong typing |

## Resources

- **Examples**: `demo/fp16_conversion_example.py`
- **Full Guide**: `documents/FP16_CONVERSION_GUIDE.md`
- **Tests**: `demo/test_fp16_conversion.py`
- **Issue Response**: `ISSUE_4656_RESPONSE.md`

## Quick Test

```python
# Verify strongly-typed network works
import tensorrt as trt

logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)

network_flags = (
    1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH) |
    1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
)
network = builder.create_network(network_flags)

# Check if strongly-typed
is_strongly_typed = network.get_flag(
    trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED
)
print(f"Strongly-typed: {is_strongly_typed}")  # Should print True
```

## Summary

| Question | Answer |
|----------|--------|
| How to convert FP32 to FP16? | Use strongly-typed networks with `add_cast()` |
| What happened to `layerOutputTypes`? | **REMOVED** - use strong typing |
| Alternative to `BuilderFlag.FP16`? | Strongly-typed networks (no flag needed) |
| What is strong typing? | Explicit type control via casting |

---

**Remember**: In TensorRT 10.12+, precision is controlled **explicitly** through casting, not **implicitly** through global flags.
