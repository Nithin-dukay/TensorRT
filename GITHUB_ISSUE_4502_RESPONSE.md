# Response to Issue #4502: How to debug trt fp16 Nan output with polygraphy?

## Summary

The error you're encountering when using `--trt-outputs mark all` is a known limitation. The Myelin optimizer (TensorRT's internal compiler) cannot handle certain operations when all outputs are marked. **The solution is to use the `debug reduce` approach instead of `--trt-outputs mark all`.**

## Root Cause

The error:
```
[E] 2: [myelinBuilderUtils.cpp::operator()::751] Error Code 2: Internal Error 
([ShapeHostToDeviceCopy 0] requires bool or uint8 I/O but node can not be handled by Myelin. 
Operation is not supported.)
```

Occurs because `--trt-outputs mark all`:
1. Disables TensorRT's layer fusion optimizations
2. Forces all intermediate tensors to be outputs
3. Conflicts with the Myelin optimizer's requirements for certain operations

## Recommended Solution

### Step-by-Step Workflow

**1. Prepare your model:**
```bash
polygraphy surgeon sanitize model.onnx -o folded.onnx --fold-constants \
    --override-input-shapes input_name:[batch,channels,height,width]
```

**2. Generate reference outputs:**
```bash
polygraphy run folded.onnx --onnxrt \
    --data-loader-script loader.py \
    --save-inputs inputs.json \
    --save-outputs golden_outputs.json
```

**3. Use `debug reduce` to find the failing subgraph:**
```bash
polygraphy debug reduce folded.onnx -o reduced.onnx \
    --mode=bisect \
    --load-inputs inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --precision-constraints none \
        --load-inputs inputs.json \
        --load-outputs golden_outputs.json \
        --atol 1e-2 --rtol 1e-2 --validate --fail-fast
```

**4. Refine with linear mode:**
```bash
polygraphy debug reduce reduced.onnx -o final_reduced.onnx \
    --mode=linear \
    --load-inputs inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --precision-constraints none \
        --load-inputs inputs.json \
        --load-outputs golden_outputs.json \
        --atol 1e-2 --rtol 1e-2 --validate --fail-fast
```

**5. Inspect the problematic layers:**
```bash
polygraphy inspect model final_reduced.onnx --show layers
```

**6. Apply precision constraints to fix the issue:**
```bash
polygraphy run model.onnx --trt --fp16 \
    --precision-constraints obey \
    --layer-precisions problematic_layer_name:fp32 \
    --data-loader-script loader.py -v --validate
```

You can specify multiple layers:
```bash
--layer-precisions layer1:fp32 layer2:fp32 layer3:fp32
```

## Alternative: Automated Approach

Use `debug precision` to automatically find which layers need FP32:

```bash
# Generate reference data first
polygraphy run model.onnx --onnxrt \
    --data-loader-script loader.py \
    --save-inputs inputs.json \
    --save-outputs golden_outputs.json

# Run debug precision
polygraphy debug precision model.onnx \
    --int-min 16 --int-max 32 \
    --data-loader-script loader.py \
    --check polygraphy run polygraphy_debug.engine --trt \
        --load-inputs inputs.json \
        --load-outputs golden_outputs.json \
        --atol 1e-2 --rtol 1e-2
```

This will automatically bisect through layers to find the minimal set that needs higher precision.

## Why This Approach Works

The `debug reduce` method:
- ✅ **Avoids Myelin errors**: Doesn't require marking all outputs
- ✅ **Preserves optimization**: TensorRT can still perform layer fusion
- ✅ **Automatic**: Finds the minimal failing case without manual intervention
- ✅ **Works with your data**: Uses your existing `loader.py` script
- ✅ **Provides clear results**: Identifies exactly which operations cause NaN

## Additional Debugging Tips

### 1. Verify FP16 Viability First

Before debugging TensorRT-specific issues, check if your model can run in FP16 at all:

```bash
# Convert to FP16 ONNX
polygraphy convert model.onnx --convert-to fp16 -o model_fp16.onnx

# Test with ONNX Runtime
polygraphy run model_fp16.onnx --onnxrt --validate \
    --data-loader-script loader.py -v
```

If this fails with NaN, the issue is a fundamental FP16 limitation, not TensorRT-specific.

### 2. Use Appropriate Tolerances

FP16 has lower precision than FP32. Adjust tolerances accordingly:
- `--atol 1e-2 --rtol 1e-2` for FP16 comparisons
- `--atol 1e-3 --rtol 1e-3` for stricter requirements

### 3. Common FP16 Issues

Operations that commonly cause NaN in FP16:
- **Exponential operations** (`Exp`, `Pow`, `Softmax`) - can overflow (FP16 max = ±65504)
- **Division by small numbers** - can produce infinity
- **Large intermediate values** - exceed FP16 range
- **Long operation chains** - accumulate rounding errors

## Documentation Added

I've added comprehensive documentation to help with this issue:

1. **Comprehensive Guide**: `tools/Polygraphy/how-to/debug_fp16_nan_issues.md`
   - Complete workflow with all options
   - Troubleshooting tips
   - Best practices
   - Common causes and solutions

2. **Practical Example**: `tools/Polygraphy/examples/cli/run/09_debugging_fp16_nan_issues/`
   - README with step-by-step instructions
   - Test model generator
   - Sample data loader
   - Automated workflow script

3. **Quick Reference**: `tools/Polygraphy/DEBUGGING_FP16_NAN.md`
   - Quick command reference
   - Common issues table
   - Tips and tricks

## Summary

**To answer your original question**: 

> Can I get the layerwise outputs from trt model? How can I debug this Nan issue?

**Answer**: 
- **Don't use `--trt-outputs mark all`** when you get Myelin errors
- **Use `polygraphy debug reduce`** instead to automatically find the failing subgraph
- **Then apply selective precision constraints** with `--layer-precisions` to fix the NaN issue
- **Or use `polygraphy debug precision`** to automate finding which layers need FP32

This approach is more robust, provides better debugging information, and avoids the Myelin optimizer conflicts entirely.

## References

- [Debugging FP16 NaN Issues Guide](tools/Polygraphy/how-to/debug_fp16_nan_issues.md)
- [Debugging TensorRT Accuracy Issues](tools/Polygraphy/how-to/debug_accuracy.md)
- [Working With Reduced Precision](tools/Polygraphy/how-to/work_with_reduced_precision.md)
- [Reducing Failing ONNX Models Example](tools/Polygraphy/examples/cli/debug/02_reducing_failing_onnx_models/)
- [Adding Precision Constraints Example](tools/Polygraphy/examples/cli/run/08_adding_precision_constraints/)
- [Checking for NaN/Inf Example](tools/Polygraphy/examples/cli/run/07_checking_nan_inf/)
