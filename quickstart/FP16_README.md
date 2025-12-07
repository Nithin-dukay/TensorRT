# FP16 Conversion Resources for TensorRT 10.12+

This directory contains comprehensive resources for converting models to FP16 precision in TensorRT 10.12+, addressing the deprecation of `BuilderFlag.FP16` and providing modern alternatives.

## 📚 Documentation

### [FP16_CONVERSION_GUIDE.md](FP16_CONVERSION_GUIDE.md)
**Comprehensive guide covering all aspects of FP16 conversion**

- Background on `BuilderFlag.FP16` deprecation
- Three conversion methods with detailed explanations
- Complete ModernBERT mixed precision example
- Best practices for identifying precision-sensitive layers
- Migration checklist from deprecated API
- Common issues and troubleshooting
- References to official documentation

**Read this first** for a complete understanding of FP16 conversion in TensorRT 10.12+.

### [FP16_QUICK_REFERENCE.md](FP16_QUICK_REFERENCE.md)
**Quick reference card for common use cases**

- TL;DR solutions
- Command-line examples
- Method comparison table
- Common layer keywords for FP32
- Precision constraints explained

**Use this** when you need a quick reminder or command template.

## 🛠️ Tools and Examples

### [fp16_mixed_precision_example.py](fp16_mixed_precision_example.py)
**Production-ready Python script for FP16 conversion**

Implements all three conversion methods:
1. Strong typing with Polygraphy (recommended)
2. Layer-level precision control (for mixed precision)
3. Legacy BuilderFlag.FP16 (deprecated but functional)

**Features:**
- Command-line interface with multiple options
- Automatic layer identification for mixed precision
- Customizable FP32 layer keywords
- Engine inspection utility
- Comprehensive error handling and logging

**Requirements:** TensorRT 10.12+, Python 3.8+

**Usage:**
```bash
# Method 1: Strong typing (recommended)
python fp16_mixed_precision_example.py \
    --onnx model.onnx \
    --output model.engine \
    --method strong_typing

# Method 2: Mixed precision (keep embeddings/classifiers in FP32)
python fp16_mixed_precision_example.py \
    --onnx model.onnx \
    --output model.engine \
    --method layer_control \
    --fp32-keywords embedding classifier head output

# Inspect an engine
python fp16_mixed_precision_example.py --inspect model.engine
```

### [fp16_conversion_demo.py](fp16_conversion_demo.py)
**Educational demo showing concepts without TensorRT**

Demonstrates the logic and patterns used in FP16 conversion without requiring TensorRT installation.

**Features:**
- Conceptual demonstration of all three methods
- Sample ModernBERT network structure
- Mixed precision strategy explanation
- No dependencies required (runs with standard Python)

**Usage:**
```bash
python fp16_conversion_demo.py
```

**Use this** to understand the concepts before working with actual models.

## 🎯 Quick Start

### For Simple FP16 Conversion

```bash
polygraphy convert model.onnx \
    --convert-to trt \
    --output model.engine \
    --strongly-typed \
    --fp16 \
    --precision-constraints prefer
```

### For Mixed Precision (Keep Some Layers in FP32)

```python
import tensorrt as trt

# Enable FP16 + precision constraints
config.set_flag(trt.BuilderFlag.FP16)
config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)

# Set layer precision
for i in range(network.num_layers):
    layer = network.get_layer(i)
    
    if 'embedding' in layer.name.lower() or 'classifier' in layer.name.lower():
        layer.precision = trt.DataType.FLOAT  # Keep in FP32
        layer.set_output_type(0, trt.DataType.FLOAT)
    else:
        layer.precision = trt.DataType.HALF  # Use FP16
```

## 📊 Method Comparison

| Method | Use Case | Pros | Cons | Recommendation |
|--------|----------|------|------|----------------|
| **Strong Typing** | Simple FP16 conversion | Future-proof, recommended by NVIDIA | Less control over individual layers | ✅ Use for new projects |
| **Layer Control** | Mixed precision | Fine-grained control | More verbose | ✅ Use when specific layers need FP32 |
| **BuilderFlag.FP16** | Legacy code | Simple | Deprecated | ⚠️ Avoid for new code |

## 🎓 Learning Path

1. **Understand the Concepts**
   - Run `fp16_conversion_demo.py` to see how it works
   - Read the "Background" section in `FP16_CONVERSION_GUIDE.md`

2. **Choose Your Method**
   - Simple FP16: Use strong typing (Method 1)
   - Mixed precision: Use layer control (Method 2)
   - Check `FP16_QUICK_REFERENCE.md` for quick examples

3. **Convert Your Model**
   - Use `fp16_mixed_precision_example.py` with your ONNX model
   - Start with `--method strong_typing` for simplicity
   - Use `--method layer_control` if you need mixed precision

4. **Validate and Optimize**
   - Test accuracy against FP32 baseline
   - Measure performance improvement
   - Adjust layer precision if needed

## 🔍 Common Use Cases

### Use Case 1: ModernBERT with Mixed Precision

**Goal:** Convert ModernBERT to FP16 but keep embeddings and classifier in FP32

```bash
python fp16_mixed_precision_example.py \
    --onnx modernbert.onnx \
    --output modernbert_fp16.engine \
    --method layer_control \
    --fp32-keywords embedding embeddings classifier head pooler output
```

### Use Case 2: ResNet50 Full FP16

**Goal:** Convert entire ResNet50 to FP16 for maximum performance

```bash
python fp16_mixed_precision_example.py \
    --onnx resnet50.onnx \
    --output resnet50_fp16.engine \
    --method strong_typing
```

### Use Case 3: Custom Layer Selection

**Goal:** Keep only specific layers in FP32

```bash
python fp16_mixed_precision_example.py \
    --onnx model.onnx \
    --output model_fp16.engine \
    --method layer_control \
    --fp32-keywords my_custom_layer another_layer
```

## 🐛 Troubleshooting

### Issue: Accuracy Degradation

**Solution:** Keep precision-sensitive layers in FP32
```bash
--fp32-keywords embedding classifier layernorm softmax
```

### Issue: Build Failures with Strong Typing

**Solution:** Use `prefer` instead of `obey` for precision constraints
```bash
--precision-constraints prefer
```

### Issue: No Performance Improvement

**Possible Causes:**
- GPU doesn't support FP16 (need Compute Capability >= 6.0)
- Model is memory-bound rather than compute-bound
- Batch size too small to benefit from FP16

**Solution:** Profile the model and check GPU specifications

## 📖 Additional Resources

### Official TensorRT Documentation
- [Reduced Precision](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#reduced-precision)
- [Python API - BuilderConfig](https://docs.nvidia.com/deeplearning/tensorrt/api/python_api/infer/Core/BuilderConfig.html)
- [Polygraphy Documentation](https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy)

### TensorRT OSS Examples
- `demo/BERT/builder.py` - Layer-level precision control
- `demo/Diffusion/demo_diffusion/engine.py` - Strong typing examples
- `samples/python/efficientdet/build_engine.py` - Mixed precision patterns

## 🤝 Contributing

Found an issue or have a suggestion? Please contribute to the TensorRT OSS repository.

## 📝 License

These resources are part of the TensorRT Open Source Software project and are licensed under Apache 2.0.

---

**Last Updated:** December 2025  
**TensorRT Version:** 10.13.3.9  
**Compatibility:** TensorRT 10.12+
