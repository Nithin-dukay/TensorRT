# Quick Reference: Debugging FP16 NaN Issues

## Problem

When debugging FP16 NaN outputs with:
```bash
polygraphy run model.onnx --trt --fp16 --trt-outputs mark all
```

You may encounter Myelin optimizer errors:
```
[E] 2: Internal Error ([ShapeHostToDeviceCopy 0] requires bool or uint8 I/O 
but node can not be handled by Myelin. Operation is not supported.)
```

## Solution

**Don't use `--trt-outputs mark all`**. Instead, use `debug reduce`:

### Quick Workflow

```bash
# 1. Prepare model
polygraphy surgeon sanitize model.onnx -o folded.onnx --fold-constants

# 2. Generate reference outputs
polygraphy run folded.onnx --onnxrt \
    --save-inputs inputs.json \
    --save-outputs golden_outputs.json

# 3. Find failing subgraph
polygraphy debug reduce folded.onnx -o reduced.onnx \
    --mode=bisect \
    --load-inputs inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --load-inputs inputs.json \
        --load-outputs golden_outputs.json \
        --atol 1e-2 --rtol 1e-2

# 4. Inspect problematic layers
polygraphy inspect model reduced.onnx --show layers

# 5. Apply precision constraints
polygraphy run model.onnx --trt --fp16 \
    --precision-constraints obey \
    --layer-precisions problematic_layer:fp32
```

## Why This Works

- ✅ Avoids Myelin optimizer conflicts
- ✅ Preserves TensorRT's normal optimization behavior
- ✅ Automatically finds minimal failing case
- ✅ Works with custom data loaders

## Documentation

- **Comprehensive Guide**: [how-to/debug_fp16_nan_issues.md](how-to/debug_fp16_nan_issues.md)
- **Example**: [examples/cli/run/09_debugging_fp16_nan_issues/](examples/cli/run/09_debugging_fp16_nan_issues/)
- **Related**: [how-to/debug_accuracy.md](how-to/debug_accuracy.md)

## Alternative: Automated Precision Tuning

Use `debug precision` to automatically find layers needing FP32:

```bash
polygraphy debug precision model.onnx \
    --int-min 16 --int-max 32 \
    --check polygraphy run polygraphy_debug.engine --trt \
        --load-inputs inputs.json \
        --load-outputs golden_outputs.json
```

## Common FP16 Issues

| Issue | Cause | Solution |
|-------|-------|----------|
| Exponential overflow | `Exp`, `Pow`, `Softmax` | Constrain to FP32 |
| Division by zero | `Div`, `Reciprocal` | Normalize inputs or constrain to FP32 |
| Large values | FP16 max = ±65504 | Normalize inputs or use mixed precision |
| Accumulation errors | Long operation chains | Constrain accumulation ops to FP32 |

## Tips

1. **Test with real data**: Synthetic data may not expose FP16 issues
2. **Verify FP16 viability**: Test with ONNX Runtime first
3. **Use appropriate tolerances**: `--atol 1e-2 --rtol 1e-2` for FP16
4. **Apply constraints selectively**: Only constrain layers that need it
