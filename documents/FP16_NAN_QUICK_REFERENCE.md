# FP16 NaN Debugging - Quick Reference Card

## The Problem
- ❌ NaN outputs when using `--trt --fp16`
- ❌ Myelin error when using `--trt-outputs mark all`

## The Solution
✅ Use `polygraphy debug precision` instead of `--trt-outputs mark all`

## Quick Commands

### 1. Identify Problematic Layers (Recommended)
```bash
polygraphy debug precision model.onnx \
    --fp16 \
    --data-loader-script loader.py \
    --check polygraphy run polygraphy_debug.engine \
        --trt --data-loader-script loader.py --validate --fail-fast
```

### 2. Get Layer-wise Outputs (Workaround)
```bash
# Use ONNX Runtime instead of TensorRT
polygraphy run model.onnx \
    --onnxrt \
    --onnx-outputs mark all \
    --data-loader-script loader.py \
    --save-outputs layerwise.json
```

### 3. Compare TensorRT vs ONNX Runtime
```bash
polygraphy run model.onnx \
    --trt --fp16 \
    --onnxrt \
    --data-loader-script loader.py \
    --atol 1e-2 --rtol 1e-2
```

### 4. Test Specific Outputs Only
```bash
polygraphy run model.onnx \
    --trt --fp16 \
    --trt-outputs output1 tensor2 tensor3 \
    --validate
```

### 5. Try Different Precision Modes
```bash
# Prefer mode (less strict)
polygraphy run model.onnx --trt --fp16 --precision-constraints prefer --validate

# Obey mode (strict)
polygraphy run model.onnx --trt --fp16 --precision-constraints obey --validate
```

## Debug Precision Options

| Option | Description |
|--------|-------------|
| `--mode bisect` | Binary search (fast, default) |
| `--mode linear` | Test each layer (thorough) |
| `--dir forward` | Start from inputs (default) |
| `--dir reverse` | Start from outputs |
| `--precision float32` | Mark layers as FP32 (default) |

## Common Problematic Layer Types

- Softmax
- Exponential (exp, log)
- Normalization (LayerNorm, BatchNorm)
- Reduce operations (sum, mean)
- Large matrix multiplications

## Workflow

```
1. Verify issue exists
   ↓
2. Run debug precision
   ↓
3. Note which layers need FP32
   ↓
4. Apply constraints
   ↓
5. Build and test engine
```

## Why Not `--trt-outputs mark all`?

❌ Disables layer fusion
❌ Causes Myelin optimizer errors
❌ Changes optimization behavior
❌ May hide the actual issue

✅ Use `debug precision` instead!

## Apply Constraints (Python)

```python
from polygraphy.backend.trt import CreateNetwork
from polygraphy import func
import tensorrt as trt

@func.extend(CreateNetwork())
def add_constraints(builder, network):
    fp32_layers = [0, 1, 2, 5, 10]  # From debug precision
    
    for i in fp32_layers:
        layer = network.get_layer(i)
        layer.precision = trt.float32
        for j in range(layer.num_outputs):
            layer.set_output_type(j, trt.float32)
    
    return builder, network
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| Still getting NaN | Try `--mode linear` or mark more layers |
| Myelin error | Don't use `--trt-outputs mark all` |
| Slow debugging | Use `--mode bisect` instead of `linear` |
| Can't find solution | Check if ONNX Runtime also fails with FP16 |

## Performance Impact

- 1-5% layers in FP32: ~5% slower
- 5-20% layers in FP32: ~10-20% slower
- >20% layers in FP32: >20% slower

## Files Created

- `documents/debugging_fp16_nan_outputs.md` - Full guide
- `documents/examples/debug_fp16_nan_example.sh` - Automated script
- `documents/examples/add_precision_constraints.py` - Python tool
- `documents/examples/README_FP16_NAN_DEBUG.md` - Examples
- `ISSUE_4502_SOLUTION.md` - Complete solution

## Key Takeaway

🎯 **Use `polygraphy debug precision` - it's designed for exactly this problem!**

Don't try to work around it with `--trt-outputs mark all` - that causes more problems than it solves.
