# Solution for GitHub Issue #4502: Debugging TensorRT FP16 NaN Output with Polygraphy

## Issue Summary

**Problem**: When debugging FP16 NaN outputs in TensorRT using Polygraphy, the standard approach of using `--trt-outputs mark all` fails with a Myelin optimizer error:

```
[E] 2: [myelinBuilderUtils.cpp::operator()::751] Error Code 2: Internal Error 
([ShapeHostToDeviceCopy 0] requires bool or uint8 I/O but node can not be handled by Myelin. 
Operation is not supported.)
```

**Question**: How can I get layerwise outputs from TensorRT model to debug NaN issues when `--trt-outputs mark all` doesn't work?

## Root Cause

The `--trt-outputs mark all` option marks all intermediate tensors as outputs, which:

1. **Disables layer fusion** - Prevents TensorRT from fusing operations into optimized kernels
2. **Conflicts with Myelin optimizer** - TensorRT's Myelin optimizer handles certain operations (especially shape operations) in specialized ways that are incompatible with marking them as outputs
3. **Changes engine behavior** - Can perturb the generated engine, potentially hiding the original failure

## Solution

**You don't need to mark all outputs in TensorRT to debug the issue.** Instead, use Polygraphy's `debug reduce` tool, which iteratively bisects the model without requiring all outputs to be marked.

### Quick Solution (5 Commands)

```bash
# 1. Prepare model (fold constants)
polygraphy surgeon sanitize model.onnx -o folded.onnx --fold-constants

# 2. Generate golden values using ONNX-Runtime (mark all works fine here)
polygraphy run folded.onnx --onnxrt \
    --data-loader-script loader.py \
    --save-inputs inputs.json \
    --onnx-outputs mark all \
    --save-outputs golden.json

# 3. Combine inputs and outputs for layerwise comparison
polygraphy data to-input inputs.json golden.json -o layerwise_inputs.json

# 4. Find failing subgraph using binary search (no need to mark all in TensorRT)
polygraphy debug reduce folded.onnx -o reduced.onnx \
    --mode=bisect \
    --load-inputs layerwise_inputs.json \
    --fail-regex "NaN Detected" \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --precision-constraints none \
        --load-inputs layerwise_inputs.json \
        --validate -v

# 5. Inspect the problematic layers
polygraphy inspect model reduced.onnx --show layers
```

### Why This Works

1. **ONNX-Runtime doesn't have Myelin** - So `--onnx-outputs mark all` works fine for generating golden values
2. **`debug reduce` doesn't need to mark all outputs** - It iteratively tests subgraphs by removing layers from the end
3. **Binary search is efficient** - Finds the failing subgraph in O(log N) time
4. **Layerwise inputs ensure consistency** - Using saved inputs ensures each iteration tests the same data

## Complete Workflow

### Step 1: Prepare the Model

If your model has dynamic shapes, freeze them:

```bash
polygraphy surgeon sanitize model.onnx -o folded.onnx \
    --fold-constants \
    --override-input-shapes input_name:[1,3,224,224]
```

Find input names with:
```bash
polygraphy inspect model model.onnx --show layers
```

### Step 2: Generate Golden Reference Values

Use ONNX-Runtime (which works correctly) to generate reference outputs:

```bash
polygraphy run folded.onnx --onnxrt \
    --data-loader-script loader.py \
    --save-inputs inputs.json \
    --onnx-outputs mark all \
    --save-outputs layerwise_golden.json
```

**Key point**: This step uses ONNX-Runtime, so `mark all` works without Myelin errors.

### Step 3: Create Layerwise Input Data

```bash
polygraphy data to-input inputs.json layerwise_golden.json -o layerwise_inputs.json
```

This is important for models with multiple branches, as it allows `debug reduce` to replace branches with correct constant values.

### Step 4: Reduce the Model (Bisect Mode)

```bash
polygraphy debug reduce folded.onnx -o initial_reduced.onnx \
    --mode=bisect \
    --load-inputs layerwise_inputs.json \
    --fail-regex "NaN Detected|Inf Detected" \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --precision-constraints none \
        --load-inputs layerwise_inputs.json \
        --validate -v
```

**Time**: ~5-10 minutes for typical models (O(log N) iterations)

### Step 5: Further Reduce (Linear Mode)

Refine to find the minimal failing subgraph:

```bash
polygraphy debug reduce initial_reduced.onnx -o final_reduced.onnx \
    --mode=linear \
    --load-inputs layerwise_inputs.json \
    --fail-regex "NaN Detected|Inf Detected" \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --precision-constraints none \
        --load-inputs layerwise_inputs.json \
        --validate -v
```

**Time**: ~30-60 minutes for typical models (O(N) iterations)

### Step 6: Inspect the Reduced Model

```bash
polygraphy inspect model final_reduced.onnx --show layers
```

This shows you exactly which layers are causing the NaN issue.

### Step 7: Find Layers Needing FP32

Use `debug precision` to identify which layers need FP32:

```bash
polygraphy debug precision final_reduced.onnx \
    --fp16 \
    --precision-constraints obey \
    --int-min 0 --int-max 0 \
    --check polygraphy run polygraphy_debug.engine --trt \
        --load-inputs layerwise_inputs.json \
        --load-outputs layerwise_golden.json \
        --atol 0.001 --rtol 0.001
```

### Step 8: Apply the Fix

Apply precision constraints to the problematic layers:

```bash
polygraphy run model.onnx --trt --fp16 \
    --layer-precisions layer_name_1:float32 layer_name_2:float32 \
    --precision-constraints obey \
    --data-loader-script loader.py \
    --validate
```

## Alternative Approaches

### Approach 1: Sanity Check with ONNX-Runtime FP16

Determine if the issue is TensorRT-specific or a model limitation:

```bash
# Convert to FP16
polygraphy convert model.onnx --fp-to-fp16 -o model_fp16.onnx

# Test with ONNX-Runtime
polygraphy run model_fp16.onnx --onnxrt \
    --data-loader-script loader.py \
    --validate
```

If ONNX-Runtime also produces NaN, the model needs retraining with better normalization.

### Approach 2: Conservative Reduction

If standard reduction changes the failure behavior:

```bash
polygraphy debug reduce model.onnx -o reduced.onnx \
    --no-reduce-inputs \
    --data-loader-script loader.py \
    --check <your_check_command>
```

This keeps original inputs unchanged and only removes layers from the output end.

### Approach 3: Manual Subgraph Extraction

If you have a hypothesis about which part is failing:

```bash
# Find layer names
polygraphy inspect model model.onnx --show layers

# Extract subgraph
polygraphy surgeon extract model.onnx -o subgraph.onnx \
    --inputs input_tensor_name \
    --outputs output_tensor_name

# Test subgraph
polygraphy run subgraph.onnx --trt --fp16 --onnxrt --validate
```

## Automated Script

For convenience, use the provided automated script:

```bash
# Download the script from documents/debug_fp16_nan.sh

# Make it executable
chmod +x debug_fp16_nan.sh

# Run it
./debug_fp16_nan.sh -m model.onnx -d loader.py -s "input:[1,3,224,224]"
```

The script automates all steps and provides colored output with progress indicators.

## Expected Results

After running the workflow, you'll have:

1. **Reduced model** (`final_reduced.onnx`) - Minimal subgraph reproducing the NaN
2. **Layer list** - Specific layers causing the problem
3. **Precision requirements** - Which layers need FP32
4. **Sanity check results** - Whether it's TensorRT-specific or a model limitation

## Time Estimates

- **Bisect mode**: 5-10 minutes (O(log N) iterations)
- **Linear mode**: 30-60 minutes (O(N) iterations)
- **Debug precision**: 10-20 minutes on reduced model
- **Total workflow**: 15-30 minutes for typical models

## Troubleshooting

### "No failure found"

**Problem**: Check command isn't detecting the failure

**Solution**: Use `--fail-regex "NaN Detected|Inf Detected|FAILED"`

### Dynamic shape errors

**Problem**: Model has dynamic shapes that aren't frozen

**Solution**: Add `--override-input-shapes` to surgeon sanitize

### Reduced model doesn't reproduce the issue

**Problem**: Reduction changed the failure behavior

**Solution**: Use `--no-reduce-inputs` flag

## Documentation

Complete documentation is available in the `documents/` directory:

1. **[debugging_fp16_nan_issues.md](./debugging_fp16_nan_issues.md)** - Complete guide with all details
2. **[fp16_nan_debugging_quickstart.md](./fp16_nan_debugging_quickstart.md)** - Quick reference
3. **[debug_fp16_nan.sh](./debug_fp16_nan.sh)** - Automated script
4. **[README_FP16_NAN_DEBUGGING.md](./README_FP16_NAN_DEBUGGING.md)** - Overview and index

## Key Takeaways

1. ✅ **Don't use `--trt-outputs mark all`** when it causes Myelin errors
2. ✅ **Use ONNX-Runtime with `mark all`** to generate golden values (no Myelin issues)
3. ✅ **Use `debug reduce`** to iteratively bisect the model without marking all outputs
4. ✅ **Use `debug precision`** to find layers needing FP32
5. ✅ **Apply precision constraints** to fix the issue

## References

- [Polygraphy Documentation](https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy)
- [Debugging Accuracy Issues](../tools/Polygraphy/how-to/debug_accuracy.md)
- [Reducing Failing ONNX Models](../tools/Polygraphy/examples/cli/debug/02_reducing_failing_onnx_models/)
- [Working with Reduced Precision](../tools/Polygraphy/how-to/work_with_reduced_precision.md)
- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)

## Issue Status

**Status**: ✅ Resolved

**Resolution**: Use `debug reduce` with ONNX-Runtime golden values instead of `--trt-outputs mark all`

**Workaround**: The Myelin error is expected behavior when marking certain intermediate tensors as outputs. The recommended approach is to use the `debug reduce` workflow which doesn't require marking all outputs in TensorRT.

---

**Created**: November 2025  
**Issue**: #4502  
**Labels**: Module:Performance, Module:Polygraphy, Module:Quantization
