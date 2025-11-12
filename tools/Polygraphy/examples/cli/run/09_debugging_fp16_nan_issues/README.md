# Debugging FP16 NaN Issues When `--trt-outputs mark all` Fails

## Introduction

When debugging FP16 NaN issues in TensorRT, the standard approach of using `--trt-outputs mark all` to get layer-wise outputs may fail with Myelin optimizer errors like:

```
[E] 2: [myelinBuilderUtils.cpp::operator()::751] Error Code 2: Internal Error 
([ShapeHostToDeviceCopy 0] requires bool or uint8 I/O but node can not be handled by Myelin. 
Operation is not supported.)
```

This example demonstrates the recommended alternative approach using `debug reduce` to isolate problematic layers without marking all outputs.

## The Problem

The provided model (`nan_in_fp16.onnx`) contains operations that produce NaN values when run in FP16 precision. We'll demonstrate how to debug this without using `--trt-outputs mark all`.

## Running The Example

### Step 1: Verify the Issue Exists

First, confirm that the model produces NaN in FP16:

```bash
polygraphy run nan_in_fp16.onnx --trt --fp16 --validate -v
```

You should see output indicating NaN values were detected.

### Step 2: Prepare the Model

Freeze input shapes and fold constants:

```bash
polygraphy surgeon sanitize nan_in_fp16.onnx -o folded.onnx --fold-constants
```

### Step 3: Generate Reference Outputs

Generate golden outputs using ONNX Runtime:

```bash
polygraphy run folded.onnx --onnxrt \
    --save-inputs inputs.json \
    --save-outputs golden_outputs.json
```

### Step 4: Use Debug Reduce

Find the smallest failing subgraph:

```bash
polygraphy debug reduce folded.onnx -o reduced.onnx \
    --mode=bisect \
    --load-inputs inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --load-inputs inputs.json \
        --load-outputs golden_outputs.json \
        --atol 1e-2 --rtol 1e-2
```

### Step 5: Refine the Result

Further reduce with linear mode:

```bash
polygraphy debug reduce reduced.onnx -o final_reduced.onnx \
    --mode=linear \
    --load-inputs inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --load-inputs inputs.json \
        --load-outputs golden_outputs.json \
        --atol 1e-2 --rtol 1e-2
```

### Step 6: Inspect the Problematic Layers

Examine what operations are causing the issue:

```bash
polygraphy inspect model final_reduced.onnx --show layers
```

### Step 7: Apply Precision Constraints

Based on the inspection, apply precision constraints to problematic layers. For example, if the issue is in a layer named "Exp_5":

```bash
polygraphy run nan_in_fp16.onnx --trt --fp16 \
    --precision-constraints obey \
    --layer-precisions Exp_5:fp32 \
    --validate -v
```

## Alternative: Using Debug Precision

You can also use the `debug precision` tool to automatically find which layers need FP32:

```bash
polygraphy debug precision nan_in_fp16.onnx \
    --int-min 16 --int-max 32 \
    --check polygraphy run polygraphy_debug.engine --trt \
        --load-inputs inputs.json \
        --load-outputs golden_outputs.json \
        --atol 1e-2 --rtol 1e-2
```

## Why Not Use `--trt-outputs mark all`?

While `--trt-outputs mark all` is useful for layer-wise comparison, it has limitations:

1. **Disables layer fusion**: This can change TensorRT's optimization behavior and may hide or introduce issues
2. **Myelin optimizer conflicts**: Some models trigger errors when all outputs are marked
3. **Performance impact**: Marking all outputs significantly increases memory usage and runtime

The `debug reduce` approach:
- ✅ Preserves TensorRT's normal optimization behavior
- ✅ Automatically finds the minimal failing case
- ✅ Works even when marking outputs causes errors
- ✅ Provides a clear path to identifying problematic operations

## Common FP16 Issues and Solutions

### Issue: Exponential Operations Overflow

**Operations affected**: `Exp`, `Pow`, `Softmax`

**Solution**: Constrain these layers to FP32:
```bash
--layer-precisions Exp_layer:fp32 Softmax_layer:fp32
```

### Issue: Division by Small Numbers

**Operations affected**: `Div`, `Reciprocal`

**Solution**: Constrain division operations to FP32 or ensure inputs are normalized.

### Issue: Large Intermediate Values

**Cause**: FP16 max value is ±65504

**Solution**: 
- Normalize inputs to reasonable ranges
- Use batch normalization
- Constrain problematic layers to FP32

### Issue: Accumulation Errors

**Cause**: Long chains of operations accumulate rounding errors

**Solution**: 
- Constrain accumulation operations (like `ReduceSum`, `MatMul` with large dimensions) to FP32
- Use residual connections to limit error propagation

## Best Practices

1. **Test with real data**: Synthetic random data may not expose FP16 issues
2. **Verify FP16 viability**: Test the model in FP16 with ONNX Runtime first
3. **Use appropriate tolerances**: FP16 requires looser tolerances than FP32
4. **Apply constraints selectively**: Only constrain layers that truly need FP32
5. **Document findings**: Keep track of which layers need constraints and why

## See Also

- [Comprehensive FP16 NaN Debugging Guide](../../../../how-to/debug_fp16_nan_issues.md)
- [Debugging TensorRT Accuracy Issues](../../../../how-to/debug_accuracy.md)
- [Working With Reduced Precision](../../../../how-to/work_with_reduced_precision.md)
- [Reducing Failing ONNX Models](../../../cli/debug/02_reducing_failing_onnx_models/)
- [Adding Precision Constraints](../08_adding_precision_constraints/)
- [Checking for NaN/Inf](../07_checking_nan_inf/)
