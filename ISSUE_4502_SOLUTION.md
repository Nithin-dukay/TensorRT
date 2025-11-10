# Solution for GitHub Issue #4502: How to debug trt fp16 Nan output with polygraphy?

## Issue Summary

**Problem:** User encountered NaN outputs when running TensorRT with FP16 precision and got Myelin optimizer errors when trying to use `--trt-outputs mark all` for layer-wise debugging.

**Error encountered:**
```
[E] 2: [myelinBuilderUtils.cpp::operator()::751] Error Code 2: Internal Error 
([ShapeHostToDeviceCopy 0] requires bool or uint8 I/O but node can not be handled by Myelin. 
Operation is not supported.)
```

## Root Cause Analysis

1. **NaN in FP16:** FP16 has limited dynamic range (~6e-8 to 65504). Operations producing values outside this range result in NaN or Inf.

2. **Myelin Optimizer Error:** Using `--trt-outputs mark all` disables layer fusion and optimization, causing conflicts with TensorRT's Myelin optimizer which handles certain operations.

## Recommended Solution

### Primary Solution: Use `polygraphy debug precision`

This is the **correct tool** for this exact problem. It was specifically designed to debug FP16 precision issues without requiring all outputs to be marked.

```bash
polygraphy debug precision model.onnx \
    --fp16 \
    --precision-constraints none \
    --data-loader-script loader.py \
    --mode bisect \
    --check polygraphy run polygraphy_debug.engine \
        --trt \
        --data-loader-script loader.py \
        --validate --fail-fast
```

**How it works:**
- Uses binary search to identify layers that need FP32
- Iteratively builds engines with different layer precision configurations
- Automatically tests each configuration against your validation criteria
- Outputs the minimum set of layers that need FP32 to avoid NaN

**Advantages:**
- ✅ Avoids Myelin optimizer errors (doesn't use `--trt-outputs mark all`)
- ✅ Automated and systematic approach
- ✅ Finds minimal set of layers (better performance)
- ✅ Built-in validation checking

## Alternative Solutions

### Solution 2: Use ONNX Runtime for Layer-wise Debugging

Since TensorRT has issues with `--trt-outputs mark all`, use ONNX Runtime instead:

```bash
# Get layer-wise outputs from ONNX Runtime
polygraphy run model.onnx \
    --onnxrt \
    --onnx-outputs mark all \
    --data-loader-script loader.py \
    --save-outputs onnxrt_layerwise.json

# Compare with TensorRT (without marking all outputs)
polygraphy run model.onnx \
    --trt --fp16 \
    --onnxrt \
    --data-loader-script loader.py \
    --atol 1e-2 --rtol 1e-2
```

### Solution 3: Mark Specific Outputs Only

Instead of marking all outputs, identify and mark only suspicious ones:

```bash
# Inspect model to find tensor names
polygraphy inspect model model.onnx --mode=basic

# Mark only specific outputs
polygraphy run model.onnx \
    --trt --fp16 \
    --trt-outputs output1 suspicious_tensor1 \
    --data-loader-script loader.py \
    --validate
```

### Solution 4: Test with Different Precision Constraint Modes

```bash
# Try "prefer" mode (less strict than "none")
polygraphy run model.onnx \
    --trt --fp16 \
    --precision-constraints prefer \
    --data-loader-script loader.py \
    --validate
```

## Implementation Guide

### Step 1: Verify the Issue

```bash
polygraphy run model.onnx \
    --trt --fp16 \
    --precision-constraints none \
    --data-loader-script loader.py \
    --validate --fail-fast
```

### Step 2: Run Debug Precision

```bash
polygraphy debug precision model.onnx \
    --fp16 \
    --precision-constraints none \
    --data-loader-script loader.py \
    --mode bisect \
    --dir forward \
    --check polygraphy run polygraphy_debug.engine \
        --trt \
        --data-loader-script loader.py \
        --validate --fail-fast
```

**Expected output:**
```
[I] Selecting first 64 layer(s) to run in higher precision
[I] Accuracy check passed
[I] Selecting first 32 layer(s) to run in higher precision
[I] Accuracy check failed
[I] Selecting first 48 layer(s) to run in higher precision
...
[I] To achieve acceptable accuracy, try running the first 42 layer(s) in higher precision
```

### Step 3: Apply Precision Constraints

Create a Python script to apply the constraints:

```python
# apply_constraints.py
from polygraphy.backend.trt import CreateNetwork
from polygraphy import func
import tensorrt as trt

@func.extend(CreateNetwork())
def add_constraints(builder, network):
    # Based on debug precision output, mark first 42 layers as FP32
    num_fp32_layers = 42
    
    for i in range(min(num_fp32_layers, network.num_layers)):
        layer = network.get_layer(i)
        layer.precision = trt.float32
        
        # Set output types
        for j in range(layer.num_outputs):
            if layer.get_output(j).dtype in [trt.float32, trt.float16]:
                layer.set_output_type(j, trt.float32)
    
    return builder, network
```

### Step 4: Build and Test

```bash
# Build engine with constraints
polygraphy convert model.onnx \
    --trt --fp16 \
    --trt-network-func-script apply_constraints.py \
    -o constrained_engine.trt

# Test the engine
polygraphy run constrained_engine.trt \
    --trt \
    --data-loader-script loader.py \
    --validate --fail-fast
```

## Why `--trt-outputs mark all` Fails

The `--trt-outputs mark all` option:
1. Marks every tensor as a network output
2. Prevents layer fusion optimizations
3. Changes memory layout and format requirements
4. Can conflict with Myelin optimizer's assumptions
5. May cause certain operations to be handled differently

**This is a known limitation**, not a bug. The workaround is to use tools that don't require marking all outputs.

## Additional Debugging Options

### Option 1: Check if it's TensorRT-specific

```bash
# Convert to FP16 ONNX
polygraphy convert model.onnx \
    --convert-to onnx \
    --fp-to-fp16 \
    -o model_fp16.onnx

# Test with ONNX Runtime
polygraphy run model_fp16.onnx --onnxrt --validate
```

If ONNX Runtime also fails, it's a model limitation.

### Option 2: Reduce to Minimal Failing Case

```bash
polygraphy debug reduce model.onnx \
    -o reduced.onnx \
    --mode bisect \
    --check polygraphy run polygraphy_debug.onnx \
        --trt --fp16 \
        --validate --fail-fast
```

### Option 3: Use Linear Search (More Thorough)

```bash
polygraphy debug precision model.onnx \
    --fp16 \
    --mode linear \  # Test each layer one by one
    --dir forward \
    --check polygraphy run polygraphy_debug.engine \
        --trt \
        --data-loader-script loader.py \
        --validate --fail-fast
```

## Performance Impact

Marking layers as FP32 affects performance:

| Layers in FP32 | Performance Impact |
|----------------|-------------------|
| 1-5% | Minimal (~5% slower) |
| 5-20% | Moderate (~10-20% slower) |
| >20% | Significant (>20% slower) |

Use `--mode bisect` to find the minimum set.

## Documentation Created

The following files have been created to help with this issue:

1. **`/vercel/sandbox/documents/debugging_fp16_nan_outputs.md`**
   - Comprehensive guide with all approaches
   - Detailed explanations of each method
   - Troubleshooting tips

2. **`/vercel/sandbox/documents/examples/debug_fp16_nan_example.sh`**
   - Complete bash script demonstrating the workflow
   - Automated debugging process
   - Ready to use with your model

3. **`/vercel/sandbox/documents/examples/add_precision_constraints.py`**
   - Python script for programmatic constraint application
   - Flexible layer marking options
   - Built-in comparison functionality

4. **`/vercel/sandbox/documents/examples/README_FP16_NAN_DEBUG.md`**
   - Quick start guide
   - Examples and use cases
   - Troubleshooting section

## Key Takeaways

1. **Don't use `--trt-outputs mark all`** for FP16 debugging - it causes Myelin errors
2. **Use `polygraphy debug precision`** - it's the right tool for this job
3. **Binary search (`--mode bisect`)** is faster than linear search
4. **ONNX Runtime can be used** for layer-wise debugging as a workaround
5. **Precision constraints** are the solution, not a workaround

## Example Usage

Complete example for the reported issue:

```bash
# Step 1: Run debug precision
polygraphy debug precision model.onnx \
    --fp16 \
    --precision-constraints none \
    --data-loader-script loader.py \
    --mode bisect \
    --check polygraphy run polygraphy_debug.engine \
        --trt \
        --data-loader-script loader.py \
        --validate --fail-fast

# Step 2: Note which layers need FP32 from output
# Example output: "try running the first 42 layer(s) in higher precision"

# Step 3: Create constraint script (see apply_constraints.py above)

# Step 4: Build final engine
polygraphy convert model.onnx \
    --trt --fp16 \
    --trt-network-func-script apply_constraints.py \
    -o final_engine.trt

# Step 5: Verify
polygraphy run final_engine.trt \
    --trt \
    --data-loader-script loader.py \
    --validate --fail-fast
```

## Conclusion

The `polygraphy debug precision` tool is the **recommended solution** for debugging FP16 NaN issues. It provides a systematic, automated approach that avoids the Myelin optimizer errors encountered with `--trt-outputs mark all`.

For layer-wise output inspection, use ONNX Runtime with `--onnx-outputs mark all` as a workaround, since it doesn't have the same optimization constraints as TensorRT.

## References

- [Polygraphy Debug Precision Tool](https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy/polygraphy/tools/debug)
- [Working with Reduced Precision](https://github.com/NVIDIA/TensorRT/blob/main/tools/Polygraphy/how-to/work_with_reduced_precision.md)
- [Debugging Accuracy Issues](https://github.com/NVIDIA/TensorRT/blob/main/tools/Polygraphy/how-to/debug_accuracy.md)
- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html)
