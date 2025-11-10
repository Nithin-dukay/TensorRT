# Response to Issue #4502: How to Debug TRT FP16 NaN Output with Polygraphy?

## TL;DR

**You don't need `--trt-outputs mark all` to debug FP16 NaN issues.** Use this workflow instead:

```bash
# 1. Prepare model
polygraphy surgeon sanitize model.onnx -o folded.onnx --fold-constants

# 2. Generate golden values with ONNX-Runtime (no Myelin issues)
polygraphy run folded.onnx --onnxrt \
    --data-loader-script loader.py \
    --save-inputs inputs.json \
    --onnx-outputs mark all \
    --save-outputs golden.json

# 3. Combine inputs and outputs
polygraphy data to-input inputs.json golden.json -o layerwise_inputs.json

# 4. Find failing subgraph (no need to mark all in TensorRT)
polygraphy debug reduce folded.onnx -o reduced.onnx \
    --mode=bisect \
    --load-inputs layerwise_inputs.json \
    --fail-regex "NaN Detected" \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --load-inputs layerwise_inputs.json --validate -v

# 5. Inspect problematic layers
polygraphy inspect model reduced.onnx --show layers
```

**Time**: ~5-10 minutes for typical models

---

## Why `--trt-outputs mark all` Fails

The Myelin optimizer error you're seeing is **expected behavior**. When you mark all intermediate tensors as outputs:

1. **Layer fusion is disabled** - TensorRT can't fuse operations into optimized kernels
2. **Myelin can't handle certain operations** - Shape operations and other specialized ops can't be marked as outputs
3. **Engine behavior changes** - This can actually hide the original failure

The error message:
```
[E] 2: [myelinBuilderUtils.cpp::operator()::751] Error Code 2: Internal Error 
([ShapeHostToDeviceCopy 0] requires bool or uint8 I/O but node can not be handled by Myelin. 
Operation is not supported.)
```

This is telling you that Myelin can't process certain nodes when they're marked as outputs.

---

## The Solution: Use `debug reduce`

Instead of marking all outputs in TensorRT, use Polygraphy's `debug reduce` tool which:

- ✅ **Doesn't require marking all outputs** - Iteratively tests subgraphs by removing layers
- ✅ **Uses ONNX-Runtime for golden values** - ONNX-Runtime doesn't have Myelin, so `mark all` works fine there
- ✅ **Efficient binary search** - Finds failing subgraph in O(log N) time
- ✅ **Identifies exact layers** - Shows you which specific layers cause NaN

---

## Complete Workflow

### Step 1: Prepare Model (Handle Dynamic Shapes)

```bash
# Find input names
polygraphy inspect model model.onnx --show layers

# Freeze shapes and fold constants
polygraphy surgeon sanitize model.onnx -o folded.onnx \
    --fold-constants \
    --override-input-shapes input_name:[1,3,224,224]
```

### Step 2: Generate Golden Reference (ONNX-Runtime)

```bash
polygraphy run folded.onnx --onnxrt \
    --data-loader-script loader.py \
    --save-inputs inputs.json \
    --onnx-outputs mark all \
    --save-outputs layerwise_golden.json
```

**Key**: This uses ONNX-Runtime, so `mark all` works without Myelin errors.

### Step 3: Create Layerwise Inputs

```bash
polygraphy data to-input inputs.json layerwise_golden.json -o layerwise_inputs.json
```

This is important for models with multiple branches.

### Step 4: Reduce Model (Bisect)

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

### Step 5: Further Reduce (Linear)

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

### Step 6: Inspect Results

```bash
polygraphy inspect model final_reduced.onnx --show layers
```

### Step 7: Find Layers Needing FP32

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

### Step 8: Apply Fix

```bash
polygraphy run model.onnx --trt --fp16 \
    --layer-precisions layer_name_1:float32 layer_name_2:float32 \
    --precision-constraints obey \
    --data-loader-script loader.py \
    --validate
```

---

## Alternative: Check if It's a Model Limitation

Before diving deep, check if the issue is TensorRT-specific:

```bash
# Convert to FP16
polygraphy convert model.onnx --fp-to-fp16 -o model_fp16.onnx

# Test with ONNX-Runtime
polygraphy run model_fp16.onnx --onnxrt \
    --data-loader-script loader.py \
    --validate
```

If ONNX-Runtime also produces NaN in FP16, your model needs:
- Input normalization (scale to [0, 1])
- Batch normalization
- Quantization-aware training (QAT)

---

## Automated Script

For convenience, I've created an automated script that handles the entire workflow:

```bash
# Download from: documents/debug_fp16_nan.sh

# Make executable
chmod +x debug_fp16_nan.sh

# Run
./debug_fp16_nan.sh -m model.onnx -d loader.py -s "input:[1,3,224,224]"
```

---

## Why This Works

1. **ONNX-Runtime doesn't have Myelin** - So `mark all` works fine for generating golden values
2. **`debug reduce` doesn't mark all outputs** - It tests subgraphs by removing layers from the end
3. **Binary search is efficient** - O(log N) iterations instead of O(N)
4. **Layerwise inputs ensure consistency** - Each iteration uses the same data

---

## Time Estimates

- **Bisect mode**: 5-10 minutes (O(log N) iterations)
- **Linear mode**: 30-60 minutes (O(N) iterations)
- **Debug precision**: 10-20 minutes on reduced model
- **Total**: 15-30 minutes for typical models

---

## Documentation

Complete documentation is available in the `documents/` directory:

1. **[ISSUE_4502_SOLUTION.md](./documents/ISSUE_4502_SOLUTION.md)** - Detailed solution
2. **[debugging_fp16_nan_issues.md](./documents/debugging_fp16_nan_issues.md)** - Complete guide
3. **[fp16_nan_debugging_quickstart.md](./documents/fp16_nan_debugging_quickstart.md)** - Quick reference
4. **[debug_fp16_nan.sh](./documents/debug_fp16_nan.sh)** - Automated script
5. **[README_FP16_NAN_DEBUGGING.md](./documents/README_FP16_NAN_DEBUGGING.md)** - Overview

---

## Key Takeaways

1. ❌ **Don't use `--trt-outputs mark all`** when it causes Myelin errors
2. ✅ **Use ONNX-Runtime** to generate golden values (no Myelin issues)
3. ✅ **Use `debug reduce`** to bisect the model without marking all outputs
4. ✅ **Use `debug precision`** to find layers needing FP32
5. ✅ **Apply precision constraints** to fix the issue

---

## References

- [Debugging Accuracy Issues](https://github.com/NVIDIA/TensorRT/blob/main/tools/Polygraphy/how-to/debug_accuracy.md)
- [Reducing Failing ONNX Models](https://github.com/NVIDIA/TensorRT/blob/main/tools/Polygraphy/examples/cli/debug/02_reducing_failing_onnx_models/)
- [Working with Reduced Precision](https://github.com/NVIDIA/TensorRT/blob/main/tools/Polygraphy/how-to/work_with_reduced_precision.md)
- [Adding Precision Constraints](https://github.com/NVIDIA/TensorRT/blob/main/tools/Polygraphy/examples/cli/run/08_adding_precision_constraints/)

---

**Hope this helps! Let me know if you have any questions.**
