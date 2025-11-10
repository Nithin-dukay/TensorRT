# Quick Reference: Debugging FP16 NaN Issues

## Problem
Getting NaN outputs with `--trt --fp16` and Myelin errors when using `--trt-outputs mark all`.

## Quick Solution

### Option 1: Try Layer-wise First (May Fail)
```bash
polygraphy run model.onnx --trt --fp16 --onnxrt \
    --trt-outputs mark all --onnx-outputs mark all \
    --data-loader-script loader.py --validate --fail-fast -v
```

### Option 2: Use Model Reduction (Recommended if Option 1 Fails)
```bash
# Step 1: Prepare model
polygraphy surgeon sanitize model.onnx -o folded.onnx --fold-constants

# Step 2: Generate golden outputs (FP32)
polygraphy run folded.onnx --trt \
    --data-loader-script loader.py \
    --save-inputs inputs.json --save-outputs golden.json

# Step 3: Find problematic layers
polygraphy debug reduce folded.onnx -o reduced.onnx --mode=bisect \
    --load-inputs inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --precision-constraints none --load-inputs inputs.json --validate --fail-fast

# Step 4: Refine further
polygraphy debug reduce reduced.onnx -o minimal.onnx --mode=linear \
    --load-inputs inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --precision-constraints none --load-inputs inputs.json --validate --fail-fast

# Step 5: Inspect problematic layers
polygraphy inspect model minimal.onnx --show layers
```

### Option 3: Fix with Precision Constraints
```bash
# Create precision_constraints.py with problematic layer names
polygraphy run model.onnx --trt --fp16 \
    --trt-config-script precision_constraints.py \
    --data-loader-script loader.py --validate
```

## Why Does `--trt-outputs mark all` Fail?

Marking all outputs prevents layer fusion → Myelin optimizer can't handle unfused operations → Error

## Full Documentation

See [debug_fp16_nan_issues.md](./debug_fp16_nan_issues.md) for comprehensive guide.

## Example

See [examples/cli/run/09_debugging_fp16_nan_outputs](../examples/cli/run/09_debugging_fp16_nan_outputs) for complete working example.
