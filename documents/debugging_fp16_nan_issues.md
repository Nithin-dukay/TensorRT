# Debugging FP16 NaN Output Issues in TensorRT with Polygraphy

## Issue Overview

When running TensorRT models with FP16 precision, you may encounter NaN (Not a Number) outputs. This document provides comprehensive guidance on debugging such issues, particularly when the standard approach of marking all outputs fails due to Myelin optimizer errors.

## Problem Statement

**Scenario**: You have an ONNX model (FP32) that produces NaN outputs when converted to TensorRT with FP16 precision.

**Initial Command**:
```bash
polygraphy run model.onnx --trt --fp16 --precision-constraints none \
    --data-loader-script loader.py -v --validate --fail-fast
```

**Error Observed**: NaN values detected in specific outputs (e.g., `pred_multipath`, `path_prob`)

**Attempted Solution**:
```bash
polygraphy run model.onnx --trt --fp16 --precision-constraints none \
    --data-loader-script loader.py -v --validate --fail-fast \
    --trt-outputs mark all --save-outputs outputs.json
```

**New Error**:
```
[E] 2: [myelinBuilderUtils.cpp::operator()::751] Error Code 2: Internal Error 
([ShapeHostToDeviceCopy 0] requires bool or uint8 I/O but node can not be handled by Myelin. 
Operation is not supported.)
[!] Invalid Engine. Please ensure the engine was built correctly
```

## Why `--trt-outputs mark all` Fails

The `--trt-outputs mark all` option marks all intermediate tensors as outputs, which can:

1. **Disable layer fusion**: TensorRT normally fuses multiple operations into single optimized kernels. Marking all outputs prevents this optimization.

2. **Conflict with Myelin optimizer**: TensorRT's Myelin optimizer handles certain operations (like shape operations) in specialized ways. When these intermediate tensors are marked as outputs, Myelin may not be able to process them correctly.

3. **Change engine behavior**: The documentation explicitly warns that marking all outputs can "perturb the generated engine due to differences in timing, layer fusion choices, and format constraints, which can hide the failure."

## Recommended Solutions

### Solution 1: Use `debug reduce` to Bisect the Failing Model (Recommended)

This is the **most robust approach** when layerwise comparison doesn't work. It iteratively reduces your model to find the smallest subgraph that reproduces the NaN issue.

#### Step 1: Prepare the Model

Freeze dynamic shapes and fold constants:

```bash
polygraphy surgeon sanitize model.onnx -o folded.onnx --fold-constants \
    --override-input-shapes input_name:[batch,channels,height,width]
```

**Note**: Replace `input_name` and dimensions with your actual input specifications. You can find input names using:
```bash
polygraphy inspect model model.onnx --show layers
```

#### Step 2: Generate Golden Reference Values

Use ONNX-Runtime (which works correctly) to generate reference outputs for all layers:

```bash
polygraphy run folded.onnx --onnxrt \
    --data-loader-script loader.py \
    --save-inputs inputs.json \
    --onnx-outputs mark all \
    --save-outputs layerwise_golden.json
```

**Important**: This step uses ONNX-Runtime, which doesn't have the Myelin issue, so `mark all` works fine here.

#### Step 3: Create Layerwise Input Data

Combine the inputs and intermediate outputs into a single file:

```bash
polygraphy data to-input inputs.json layerwise_golden.json -o layerwise_inputs.json
```

This is crucial for models with multiple branches, as it allows `debug reduce` to replace branches with constants using the correct values.

#### Step 4: Run `debug reduce` in Bisect Mode

```bash
polygraphy debug reduce folded.onnx -o initial_reduced.onnx \
    --mode=bisect \
    --load-inputs layerwise_inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --precision-constraints none \
        --load-inputs layerwise_inputs.json \
        --load-outputs layerwise_golden.json \
        --validate --fail-fast
```

**How it works**:
- `--mode=bisect`: Uses binary search to find failing subgraph (O(log N) iterations)
- `--load-inputs`: Provides consistent input data for each iteration
- `--check`: Command to test each subgraph (exits with non-zero on failure)
- `polygraphy_debug.onnx`: Temporary file created by `debug reduce` each iteration

**Alternative check command** (if you want to specifically detect NaN):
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

#### Step 5: Further Reduce with Linear Mode

Bisect mode is fast but may not find the minimal model. Refine it with linear mode:

```bash
polygraphy debug reduce initial_reduced.onnx -o final_reduced.onnx \
    --mode=linear \
    --load-inputs layerwise_inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --precision-constraints none \
        --load-inputs layerwise_inputs.json \
        --load-outputs layerwise_golden.json \
        --validate --fail-fast
```

#### Step 6: Inspect the Reduced Model

```bash
polygraphy inspect model final_reduced.onnx --show layers
```

This will show you the minimal set of layers causing the NaN issue.

### Solution 2: Use `debug precision` to Find Layers Needing FP32

Once you have a reduced model (or if you want to work with the full model), use `debug precision` to identify which specific layers need to run in FP32 to avoid NaN:

#### Step 1: Generate Golden Outputs (FP32 or ONNX-Runtime)

```bash
# Option A: Use ONNX-Runtime as reference
polygraphy run model.onnx --onnxrt \
    --data-loader-script loader.py \
    --save-outputs golden.json

# Option B: Use TensorRT FP32 as reference
polygraphy run model.onnx --trt \
    --data-loader-script loader.py \
    --save-outputs golden.json
```

#### Step 2: Run `debug precision`

```bash
polygraphy debug precision model.onnx \
    --fp16 \
    --precision-constraints obey \
    --int-min 0 --int-max 0 \
    --check polygraphy run polygraphy_debug.engine --trt \
        --data-loader-script loader.py \
        --load-outputs golden.json \
        --atol 0.001 --rtol 0.001
```

**Options explained**:
- `--fp16`: Enable FP16 mode
- `--precision-constraints obey`: Force TensorRT to respect precision constraints
- `--int-min 0 --int-max 0`: Disable INT8 (only test FP16/FP32)
- `--check`: Command to validate each iteration

**How it works**:
1. Starts with all layers in FP16
2. Iteratively marks subsets of layers to run in FP32
3. Uses binary search to find minimal set of layers needing FP32
4. Reports which layers must be FP32 to maintain accuracy

#### Step 3: Apply the Precision Constraints

Once you know which layers need FP32, apply them:

```bash
polygraphy run model.onnx --trt --fp16 \
    --layer-precisions layer_name_1:float32 layer_name_2:float32 \
    --precision-constraints obey \
    --data-loader-script loader.py \
    --validate
```

### Solution 3: Sanity-Check FP16 Limitations with ONNX-Runtime

Before diving deep into TensorRT debugging, verify if the issue is inherent to FP16 precision:

#### Step 1: Convert Model to FP16

```bash
polygraphy convert model.onnx --fp-to-fp16 -o model_fp16.onnx
```

#### Step 2: Test with ONNX-Runtime

```bash
polygraphy run model_fp16.onnx --onnxrt \
    --data-loader-script loader.py \
    --onnx-outputs mark all \
    --validate
```

**If ONNX-Runtime also produces NaN in FP16**:
- The issue is a model limitation, not TensorRT-specific
- The model's dynamic range exceeds FP16 representable values
- You need to retrain the model with:
  - Input normalization (scale to [0, 1])
  - Batch normalization
  - Quantization-aware training (QAT)

**If ONNX-Runtime works fine in FP16**:
- The issue is TensorRT-specific
- Continue with Solutions 1 or 2 above

### Solution 4: Conservative Reduction with `--no-reduce-inputs`

If the standard `debug reduce` approach changes the failure behavior, try a more conservative approach:

```bash
polygraphy debug reduce model.onnx -o reduced.onnx \
    --mode=bisect \
    --no-reduce-inputs \
    --data-loader-script loader.py \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --precision-constraints none \
        --data-loader-script loader.py \
        --validate --fail-fast
```

**What `--no-reduce-inputs` does**:
- Keeps original model inputs unchanged
- Only removes layers from the output end
- Useful when the failure is sensitive to input tensor shapes/values

### Solution 5: Manual Subgraph Extraction

If you have a hypothesis about which part of the model is failing, manually extract that subgraph:

#### Step 1: Identify Layer Names

```bash
polygraphy inspect model model.onnx --show layers
```

#### Step 2: Extract Subgraph

```bash
polygraphy surgeon extract model.onnx -o subgraph.onnx \
    --inputs input_tensor_name \
    --outputs output_tensor_name
```

#### Step 3: Test Subgraph

```bash
polygraphy run subgraph.onnx --trt --fp16 --onnxrt \
    --data-loader-script loader.py \
    --validate
```

## Complete Workflow Example

Here's a complete end-to-end workflow for your specific case:

```bash
# 1. Inspect the model to understand its structure
polygraphy inspect model model.onnx --show layers > model_layers.txt

# 2. Prepare the model (assuming input shape is [1, 3, 224, 224])
polygraphy surgeon sanitize model.onnx -o folded.onnx --fold-constants \
    --override-input-shapes input:[1,3,224,224]

# 3. Generate golden values with ONNX-Runtime
polygraphy run folded.onnx --onnxrt \
    --data-loader-script loader.py \
    --save-inputs inputs.json \
    --onnx-outputs mark all \
    --save-outputs layerwise_golden.json

# 4. Create layerwise inputs
polygraphy data to-input inputs.json layerwise_golden.json -o layerwise_inputs.json

# 5. Reduce the model to find the failing subgraph (bisect mode)
polygraphy debug reduce folded.onnx -o initial_reduced.onnx \
    --mode=bisect \
    --load-inputs layerwise_inputs.json \
    --fail-regex "NaN Detected|Inf Detected" \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --precision-constraints none \
        --load-inputs layerwise_inputs.json \
        --validate -v

# 6. Further reduce (linear mode)
polygraphy debug reduce initial_reduced.onnx -o final_reduced.onnx \
    --mode=linear \
    --load-inputs layerwise_inputs.json \
    --fail-regex "NaN Detected|Inf Detected" \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --precision-constraints none \
        --load-inputs layerwise_inputs.json \
        --validate -v

# 7. Inspect the minimal failing model
polygraphy inspect model final_reduced.onnx --show layers

# 8. Find which layers need FP32
polygraphy debug precision final_reduced.onnx \
    --fp16 \
    --precision-constraints obey \
    --int-min 0 --int-max 0 \
    --check polygraphy run polygraphy_debug.engine --trt \
        --load-inputs layerwise_inputs.json \
        --load-outputs layerwise_golden.json \
        --atol 0.001 --rtol 0.001

# 9. Apply precision constraints to the full model
# (Replace layer_name_X with actual layer names from step 8)
polygraphy run model.onnx --trt --fp16 \
    --layer-precisions layer_name_1:float32 layer_name_2:float32 \
    --precision-constraints obey \
    --data-loader-script loader.py \
    --validate
```

## Understanding the Output

### When `--validate` Detects NaN

```
[E]         NaN Detected | One or more NaNs were encountered in this output
[I]         Note: Use -vv or set logging verbosity to EXTRA_VERBOSE to display locations of NaNs
```

**To see NaN locations**, add `-vv`:
```bash
polygraphy run model.onnx --trt --fp16 --validate -vv
```

### When `debug reduce` Completes

```
[I] Minimum Bad Model: final_reduced.onnx
[I] Minimum Good Model: final_reduced_good.onnx (use --min-good to save)
```

The "bad" model is the smallest subgraph that still fails. The "good" model is the largest subgraph that passes.

### When `debug precision` Completes

```
[I] Layers requiring higher precision:
    - layer_name_1
    - layer_name_2
    - layer_name_3
```

These layers must run in FP32 to avoid NaN/accuracy issues.

## Advanced Options

### Saving All Intermediate Artifacts

```bash
polygraphy debug reduce model.onnx \
    --artifacts-dir ./debug_artifacts \
    --artifacts polygraphy_debug.onnx \
    --check <your_check_command>
```

This saves every intermediate model tested, useful for manual inspection.

### Interactive Mode

Omit `--check` to manually evaluate each iteration:

```bash
polygraphy debug reduce model.onnx -o reduced.onnx --mode=bisect
```

Polygraphy will prompt you to mark each iteration as "good" or "bad".

### Adjusting Tolerances

If you're getting false positives/negatives, adjust tolerances:

```bash
polygraphy run model.onnx --trt --fp16 --onnxrt \
    --atol 1e-2 --rtol 1e-2  # More relaxed for FP16
```

### Using Custom Comparison Metrics

```bash
polygraphy run model.onnx --trt --fp16 --onnxrt \
    --check-error-stat median  # Options: elemwise, mean, median, max
```

## Common Pitfalls and Solutions

### Pitfall 1: Dynamic Shapes Not Frozen

**Symptom**: `debug reduce` produces models that fail differently than the original

**Solution**: Always use `polygraphy surgeon sanitize --fold-constants --override-input-shapes`

### Pitfall 2: Inconsistent Input Data

**Symptom**: Failures are non-reproducible across iterations

**Solution**: Always use `--save-inputs` and `--load-inputs` to ensure consistent data

### Pitfall 3: Wrong Tolerances

**Symptom**: `debug reduce` reports "no failure found" or "all models fail"

**Solution**: Adjust `--atol` and `--rtol` to match the error magnitude you observed

### Pitfall 4: Myelin Errors with Reduced Models

**Symptom**: Even reduced models trigger Myelin errors

**Solution**: Use `--no-reduce-inputs` or manually extract subgraphs with `surgeon extract`

## Performance Considerations

### Time Complexity

- **Bisect mode**: O(log N) iterations, where N = number of layers
  - Example: 100-layer model → ~7 iterations
  
- **Linear mode**: O(N) iterations
  - Example: 100-layer model → ~100 iterations

### Recommendation

1. Start with `bisect` mode for speed
2. Refine with `linear` mode for minimal model
3. Use `debug precision` on the reduced model

## Additional Resources

- [Polygraphy Debugging Accuracy Guide](../tools/Polygraphy/how-to/debug_accuracy.md)
- [Working with Reduced Precision](../tools/Polygraphy/how-to/work_with_reduced_precision.md)
- [Debug Reduce Example](../tools/Polygraphy/examples/cli/debug/02_reducing_failing_onnx_models/)
- [Debug Build Example](../tools/Polygraphy/examples/cli/debug/01_debugging_flaky_trt_tactics/)
- [Checking NaN/Inf Example](../tools/Polygraphy/examples/cli/run/07_checking_nan_inf/)
- [Adding Precision Constraints Example](../tools/Polygraphy/examples/cli/run/08_adding_precision_constraints/)

## Summary

When `--trt-outputs mark all` fails with Myelin errors:

1. ✅ **Use `debug reduce`** to iteratively bisect the model without marking all outputs
2. ✅ **Use `debug precision`** to find layers needing FP32
3. ✅ **Sanity-check with ONNX-Runtime** to rule out model limitations
4. ✅ **Apply precision constraints** to problematic layers
5. ❌ **Don't rely on `--trt-outputs mark all`** when it causes Myelin errors

The key insight is that Polygraphy provides a **brute force reduction method** that doesn't rely on marking all outputs, making it the go-to solution when layerwise comparison perturbs the engine behavior.
