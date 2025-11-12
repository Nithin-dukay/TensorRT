# Solution for GitHub Issue #4502: Debugging TRT FP16 NaN Output with Polygraphy

## Problem Summary

When using `polygraphy run model.onnx --trt --fp16 --trt-outputs mark all` to debug NaN outputs, you encounter a Myelin optimizer error:

```
[E] 2: [myelinBuilderUtils.cpp::operator()::751] Error Code 2: Internal Error 
([ShapeHostToDeviceCopy 0] requires bool or uint8 I/O but node can not be handled by Myelin. 
Operation is not supported.)
```

## Root Cause

The `--trt-outputs mark all` flag disables TensorRT's layer fusion optimizations and can interfere with the Myelin optimizer (TensorRT's internal compiler). This is a known limitation when trying to get layer-wise outputs from certain models.

## Recommended Solution

Instead of using `--trt-outputs mark all`, use the **`debug reduce`** approach to isolate the problematic layers. Here's the step-by-step workflow:

### Step 1: Prepare Your Model

Freeze input shapes and fold constants:

```bash
polygraphy surgeon sanitize model.onnx -o folded.onnx --fold-constants \
    --override-input-shapes input_name:[batch,channels,height,width]
```

Replace `input_name:[batch,channels,height,width]` with your actual input tensor names and shapes.

### Step 2: Generate Reference Outputs

Generate golden outputs using ONNX Runtime (or FP32 TensorRT):

```bash
polygraphy run folded.onnx --onnxrt \
    --data-loader-script loader.py \
    --save-inputs inputs.json \
    --save-outputs golden_outputs.json
```

### Step 3: Use Debug Reduce to Find the Failing Subgraph

Run `debug reduce` in bisect mode to automatically find the smallest failing subgraph:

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

This will iteratively test smaller subgraphs until it finds the minimal failing case.

### Step 4: Refine with Linear Mode

Further reduce the model:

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

### Step 5: Inspect the Problematic Layers

Examine the reduced model to identify which operations are causing NaN:

```bash
polygraphy inspect model final_reduced.onnx --show layers
```

### Step 6: Apply Precision Constraints

Once you've identified the problematic layers, constrain them to run in FP32:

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

## Alternative Approach: Debug Precision Tool

If you want to automate finding which layers need FP32 precision, use the `debug precision` tool:

```bash
# First, generate reference outputs
polygraphy run model.onnx --onnxrt \
    --data-loader-script loader.py \
    --save-inputs inputs.json \
    --save-outputs golden_outputs.json

# Then run debug precision
polygraphy debug precision model.onnx \
    --int-min 16 --int-max 32 \
    --data-loader-script loader.py \
    --check polygraphy run polygraphy_debug.engine --trt \
        --load-inputs inputs.json \
        --load-outputs golden_outputs.json \
        --atol 1e-2 --rtol 1e-2
```

This will automatically bisect through layers to find the minimal set that needs higher precision.

## Why This Works

The `debug reduce` approach:
1. ✅ Doesn't require marking all outputs (avoids Myelin errors)
2. ✅ Automatically finds the smallest failing subgraph
3. ✅ Works with your existing data loader script
4. ✅ Preserves TensorRT's optimization behavior
5. ✅ Provides a minimal test case for further debugging

## Additional Tips

### Verify FP16 Viability First

Before debugging TensorRT-specific issues, verify your model can run in FP16 at all:

```bash
# Convert to FP16 ONNX
polygraphy convert model.onnx --convert-to fp16 -o model_fp16.onnx

# Test with ONNX Runtime
polygraphy run model_fp16.onnx --onnxrt --validate \
    --data-loader-script loader.py -v
```

If this fails, the issue is a fundamental FP16 limitation, not TensorRT-specific.

### Use Real Input Data

NaN issues may not appear with synthetic random data. Always test with real data using your `loader.py` script.

### Adjust Tolerances for FP16

FP16 has lower precision than FP32. Use appropriate tolerances:
- `--atol 1e-2 --rtol 1e-2` for FP16 comparisons
- `--atol 1e-3 --rtol 1e-3` for stricter requirements

### Check for Common FP16 Issues

Common operations that cause NaN in FP16:
- Exponential operations (exp, pow, softmax) - can overflow
- Division by small numbers - can produce infinity
- Large intermediate values - FP16 max is ±65504
- Long operation chains - accumulate rounding errors

## Complete Documentation

For a comprehensive guide with more details, troubleshooting tips, and best practices, see:
- **[tools/Polygraphy/how-to/debug_fp16_nan_issues.md](tools/Polygraphy/how-to/debug_fp16_nan_issues.md)**

## Related Resources

- [Debugging TensorRT Accuracy Issues](tools/Polygraphy/how-to/debug_accuracy.md)
- [Working With Reduced Precision](tools/Polygraphy/how-to/work_with_reduced_precision.md)
- [Reducing Failing ONNX Models Example](tools/Polygraphy/examples/cli/debug/02_reducing_failing_onnx_models/)
- [Adding Precision Constraints Example](tools/Polygraphy/examples/cli/run/08_adding_precision_constraints/)
- [Checking for NaN/Inf Example](tools/Polygraphy/examples/cli/run/07_checking_nan_inf/)

## Summary

**Don't use `--trt-outputs mark all` when you get Myelin errors.** Instead:

1. Use `polygraphy debug reduce` to automatically find the failing subgraph
2. Inspect the reduced model to identify problematic layers
3. Apply selective precision constraints with `--layer-precisions`
4. Or use `polygraphy debug precision` to automate the process

This approach is more robust and provides better debugging information than trying to mark all outputs.
