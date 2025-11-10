# Quick Start: Debugging FP16 NaN Issues

## TL;DR - Fast Solution

If you're getting NaN outputs with FP16 and `--trt-outputs mark all` fails with Myelin errors, use this workflow:

```bash
# 1. Prepare model
polygraphy surgeon sanitize model.onnx -o folded.onnx --fold-constants

# 2. Generate golden values (ONNX-Runtime works fine with mark all)
polygraphy run folded.onnx --onnxrt \
    --data-loader-script loader.py \
    --save-inputs inputs.json \
    --onnx-outputs mark all \
    --save-outputs golden.json

# 3. Combine inputs and outputs
polygraphy data to-input inputs.json golden.json -o layerwise_inputs.json

# 4. Find failing subgraph
polygraphy debug reduce folded.onnx -o reduced.onnx \
    --mode=bisect \
    --load-inputs layerwise_inputs.json \
    --fail-regex "NaN Detected" \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --load-inputs layerwise_inputs.json --validate -v

# 5. Inspect what's failing
polygraphy inspect model reduced.onnx --show layers
```

## Why This Works

- **ONNX-Runtime** doesn't have Myelin optimizer, so `mark all` works fine there
- **`debug reduce`** doesn't need to mark all outputs in TensorRT
- **Binary search** finds the failing subgraph in O(log N) time
- **Layerwise inputs** ensure consistent data across iterations

## Common Scenarios

### Scenario 1: You just want to know which layers are problematic

```bash
# After getting reduced.onnx from above:
polygraphy inspect model reduced.onnx --show layers
```

### Scenario 2: You want to fix the issue by using FP32 for specific layers

```bash
# Find which layers need FP32:
polygraphy debug precision reduced.onnx --fp16 \
    --precision-constraints obey \
    --check polygraphy run polygraphy_debug.engine --trt \
        --load-inputs layerwise_inputs.json \
        --load-outputs golden.json

# Apply the fix to full model:
polygraphy run model.onnx --trt --fp16 \
    --layer-precisions problematic_layer:float32 \
    --precision-constraints obey \
    --data-loader-script loader.py
```

### Scenario 3: You want to check if it's a model limitation (not TensorRT-specific)

```bash
# Convert to FP16 and test with ONNX-Runtime:
polygraphy convert model.onnx --fp-to-fp16 -o model_fp16.onnx
polygraphy run model_fp16.onnx --onnxrt \
    --data-loader-script loader.py \
    --validate

# If this also shows NaN, your model needs retraining/normalization
```

## Troubleshooting

### "No failure found" or "All models fail"

**Problem**: Your `--check` command isn't correctly detecting the failure

**Solution**: Use `--fail-regex` to match the specific error:
```bash
--fail-regex "NaN Detected|Inf Detected|FAILED"
```

### Dynamic shape errors

**Problem**: Model has dynamic shapes that aren't frozen

**Solution**: Add `--override-input-shapes` to surgeon sanitize:
```bash
polygraphy surgeon sanitize model.onnx -o folded.onnx \
    --fold-constants \
    --override-input-shapes input_name:[1,3,224,224]
```

### Reduced model doesn't reproduce the issue

**Problem**: Reduction changed the failure behavior

**Solution**: Use `--no-reduce-inputs` to keep original inputs:
```bash
polygraphy debug reduce model.onnx -o reduced.onnx \
    --no-reduce-inputs \
    --data-loader-script loader.py \
    --check <your_check_command>
```

## Time Estimates

- **Bisect mode**: ~5-10 minutes for typical models (100-200 layers)
- **Linear mode**: ~30-60 minutes for typical models
- **Debug precision**: ~10-20 minutes on reduced model

## Next Steps

After identifying problematic layers:

1. **Option A**: Constrain them to FP32 (performance impact)
2. **Option B**: Retrain model with better normalization (best long-term solution)
3. **Option C**: Report bug to NVIDIA if it's a TensorRT issue

## Full Documentation

See [debugging_fp16_nan_issues.md](./debugging_fp16_nan_issues.md) for complete details.
