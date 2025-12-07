# FP16 Conversion Quick Reference

## TL;DR

**`BuilderFlag.FP16` is deprecated in TensorRT 10.12+. Use strong typing instead.**

## Quick Solutions

### Simple FP16 Conversion (Recommended)

```bash
polygraphy convert model.onnx \
    --convert-to trt \
    --output model.engine \
    --strongly-typed \
    --fp16 \
    --precision-constraints prefer
```

### Mixed Precision (Keep Some Layers in FP32)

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

## Command-Line Examples

```bash
# Using the provided example script
python quickstart/fp16_mixed_precision_example.py \
    --onnx model.onnx \
    --output model.engine \
    --method strong_typing

# With custom FP32 layers
python quickstart/fp16_mixed_precision_example.py \
    --onnx model.onnx \
    --output model.engine \
    --method layer_control \
    --fp32-keywords embedding classifier head output
```

## Three Methods Comparison

| Method | Use Case | Pros | Cons |
|--------|----------|------|------|
| **Strong Typing** | Simple FP16 conversion | Future-proof, recommended | Less control over individual layers |
| **Layer Control** | Mixed precision | Fine-grained control | More verbose |
| **BuilderFlag.FP16** | Legacy code | Simple | Deprecated, avoid for new code |

## Common Layer Keywords for FP32

Keep these layers in FP32 for better accuracy:
- `embedding`, `embeddings` - Token/word embeddings
- `position` - Position embeddings
- `classifier` - Classification head
- `head` - Model head
- `pooler` - Pooling layers
- `output` - Output layers
- `dense_output` - Final dense layers

## Precision Constraints

- `none` - No constraints, TensorRT chooses
- `prefer` - Prefer specified precision, allow fallback (recommended)
- `obey` - Strictly enforce precision (may fail)

## Full Documentation

See [FP16_CONVERSION_GUIDE.md](FP16_CONVERSION_GUIDE.md) for complete documentation.

## Example Script

See [fp16_mixed_precision_example.py](fp16_mixed_precision_example.py) for working code.
