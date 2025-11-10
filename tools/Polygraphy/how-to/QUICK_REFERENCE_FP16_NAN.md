# Quick Reference: Debugging FP16 NaN Issues

## Problem
Getting NaN/Inf outputs with FP16 in TensorRT, and `--trt-outputs mark all` causes Myelin errors.

## Quick Solutions

### 1. Use debug precision (Recommended) ⭐

```bash
polygraphy debug precision model.onnx \
    --fp16 \
    --precision-constraints obey \
    --check polygraphy run polygraphy_debug.engine --trt --validate --fail-fast
```

**Result:** Tells you which layers need FP32

### 2. Use debug reduce

```bash
# Create check script
echo '#!/bin/bash
polygraphy run "$1" --trt --fp16 --validate --fail-fast 2>&1 | grep -q "NaN Detected"' > check.sh
chmod +x check.sh

# Run reduce
polygraphy debug reduce model.onnx --output reduced.onnx --check ./check.sh
```

**Result:** Creates minimal failing model

### 3. Selective output marking

```bash
# Mark only specific outputs (not all)
polygraphy run model.onnx \
    --trt --fp16 \
    --trt-outputs output tensor_50 tensor_100 \
    --onnxrt \
    --onnx-outputs mark all \
    --validate
```

**Result:** Layerwise comparison without Myelin errors

### 4. Check if TensorRT-specific

```bash
polygraphy convert model.onnx --convert-to fp16 -o model_fp16.onnx
polygraphy run model_fp16.onnx --onnxrt --validate
```

**Result:** If ONNX Runtime also fails, it's an FP16 limitation

## Complete Workflow

```bash
# 1. Confirm issue
polygraphy run model.onnx --trt --fp16 --validate -v

# 2. Find problematic layers
polygraphy debug precision model.onnx --fp16 --precision-constraints obey \
    --check polygraphy run polygraphy_debug.engine --trt --validate --fail-fast

# 3. Get layer names
polygraphy inspect model model.onnx --mode=full > layers.txt

# 4. Apply fix
polygraphy run model.onnx --trt --fp16 --precision-constraints obey \
    --layer-precisions layer_0:float32 layer_1:float32 --validate
```

## Common Commands

| Task | Command |
|------|---------|
| Validate for NaN | `polygraphy run model.onnx --trt --fp16 --validate` |
| Verbose NaN locations | `polygraphy run model.onnx --trt --fp16 --validate -vv` |
| Compare with ONNX-RT | `polygraphy run model.onnx --trt --fp16 --onnxrt --validate` |
| Inspect model | `polygraphy inspect model model.onnx --mode=full` |
| Convert to FP16 | `polygraphy convert model.onnx --convert-to fp16 -o out.onnx` |

## When to Use Each Approach

| Approach | Use When |
|----------|----------|
| `debug precision` | You want automatic layer identification |
| `debug reduce` | You need a minimal test case |
| Selective marking | You want layerwise comparison |
| ONNX Runtime check | You want to verify if it's TensorRT-specific |

## Error Messages

| Error | Solution |
|-------|----------|
| "Myelin optimizer error" | Don't use `--trt-outputs mark all`, use `debug precision` |
| "NaN Detected" | Use `debug precision` to find layers needing FP32 |
| "Invalid Engine" | Try `debug reduce` to simplify the model |

## Full Documentation

- [Complete Guide](./debug_fp16_nan_issues.md)
- [Example](../examples/cli/debug/03_debugging_fp16_nan_issues/)
- [General Accuracy Debugging](./debug_accuracy.md)
- [Reduced Precision Guide](./work_with_reduced_precision.md)

## Need Help?

1. Read the [complete guide](./debug_fp16_nan_issues.md)
2. Try the [automated workflow](../examples/cli/debug/03_debugging_fp16_nan_issues/debug_workflow.sh)
3. Check [existing examples](../examples/cli/debug/)
