# Response to GitHub Issue #4656

## Summary

Thank you for raising this important question about FP16 conversion in TensorRT 10.12+. You're correct that `BuilderFlag.FP16` has been deprecated in favor of **strong typing**, which provides more explicit and fine-grained control over layer precision.

## Quick Answer

### For your ModernBERT use case (FP16 with FP32 embeddings/classifier):

**Recommended Approach: Layer-Level Precision Control**

```python
import tensorrt as trt

# Enable FP16 mode globally
config.set_flag(trt.BuilderFlag.FP16)
config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)

# Set layer-specific precision
for i in range(network.num_layers):
    layer = network.get_layer(i)
    
    # Keep embeddings and classifiers in FP32
    if any(keyword in layer.name.lower() for keyword in 
           ['embedding', 'classifier', 'head', 'pooler', 'output']):
        layer.precision = trt.DataType.FLOAT
        layer.set_output_type(0, trt.DataType.FLOAT)
    else:
        layer.precision = trt.DataType.HALF
```

## Answering Your Specific Questions

### Q1: "What is the recommended way to convert to FP16?"

For TensorRT 10.12+, the recommended approach is **strong typing**:

```bash
polygraphy convert model.onnx \
    --convert-to trt \
    --output model.engine \
    --strongly-typed \
    --fp16 \
    --precision-constraints prefer
```

### Q2: "What about layerOutputTypes? It's gone in 10.12?"

The `layerOutputTypes` function has been replaced by:
- `layer.set_output_type(index, dtype)` - Set output type for specific layer output
- `layer.precision` - Set layer computation precision
- Strong typing approach - More explicit type management

### Q3: "BuilderFlag.FP16 is deprecated. What's the alternative?"

While `BuilderFlag.FP16` still works in TensorRT 10.13, the recommended alternatives are:

1. **Strong typing** (for simple FP16 conversion)
2. **Layer-level precision control** (for mixed precision like your use case)

## Complete Resources

We've created comprehensive documentation and examples to help with this:

### Documentation
- **[FP16 Conversion Guide](quickstart/FP16_CONVERSION_GUIDE.md)** - Complete guide with all methods
- **[Quick Reference](quickstart/FP16_QUICK_REFERENCE.md)** - Quick command templates
- **[FP16 README](quickstart/FP16_README.md)** - Overview and learning path

### Example Scripts
- **[fp16_mixed_precision_example.py](quickstart/fp16_mixed_precision_example.py)** - Production-ready script
- **[fp16_conversion_demo.py](quickstart/fp16_conversion_demo.py)** - Educational demo (no TensorRT required)

## Usage for Your ModernBERT Model

```bash
# Using the provided example script
python quickstart/fp16_mixed_precision_example.py \
    --onnx modernbert.onnx \
    --output modernbert_fp16.engine \
    --method layer_control \
    --fp32-keywords embedding embeddings classifier head pooler output
```

This will:
1. Parse your ModernBERT ONNX model
2. Set most layers to FP16 for performance
3. Keep embedding, classifier, and output layers in FP32 for accuracy
4. Build and save the optimized TensorRT engine

## Three Methods Comparison

| Method | Use Case | Recommendation |
|--------|----------|----------------|
| **Strong Typing** | Simple FP16 conversion | ✅ Recommended for new projects |
| **Layer Control** | Mixed precision (your case) | ✅ Recommended for keeping specific layers in FP32 |
| **BuilderFlag.FP16** | Legacy code | ⚠️ Deprecated, avoid for new code |

## Migration Path

1. **Short-term**: `BuilderFlag.FP16` still works in 10.13
2. **Medium-term**: Migrate to strong typing for simple cases
3. **Long-term**: Use layer-level precision control for fine-grained control

## Additional Notes

- The Python API for layer precision control (`layer.precision` and `layer.set_output_type()`) is available and recommended
- Strong typing provides better debugging and more explicit type management
- For your L40S GPU, FP16 should provide significant performance improvements (1.5-3x typical)

## References

- [TensorRT Developer Guide - Reduced Precision](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#reduced-precision)
- [TensorRT Python API - BuilderConfig](https://docs.nvidia.com/deeplearning/tensorrt/api/python_api/infer/Core/BuilderConfig.html)
- Existing TensorRT OSS examples:
  - `demo/BERT/builder.py` - Layer-level precision control
  - `demo/Diffusion/demo_diffusion/engine.py` - Strong typing examples

## Try It Out

You can try the educational demo without installing TensorRT:

```bash
python quickstart/fp16_conversion_demo.py
```

This will show you the concepts and patterns used in FP16 conversion.

---

Hope this helps! Let us know if you have any questions about the implementation.
