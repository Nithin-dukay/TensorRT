# Debugging FP16 NaN Output Issues in TensorRT

## Introduction

When running models with FP16 precision in TensorRT, you may encounter NaN (Not a Number) values in the output. This guide provides a comprehensive workflow for debugging such issues, especially when the standard `--trt-outputs mark all` approach fails due to Myelin optimizer errors.

## Understanding the Problem

When you run:
```bash
polygraphy run model.onnx --trt --fp16 --precision-constraints none \
    --data-loader-script loader.py -v --validate --fail-fast
```

And encounter NaN values in outputs, the natural next step is to check layer-wise outputs. However, using:
```bash
polygraphy run model.onnx --trt --fp16 --precision-constraints none \
    --data-loader-script loader.py -v --validate --fail-fast \
    --trt-outputs mark all --save-outputs outputs.json
```

May result in errors like:
```
[E] 2: [myelinBuilderUtils.cpp::operator()::751] Error Code 2: Internal Error 
([ShapeHostToDeviceCopy 0] requires bool or uint8 I/O but node can not be handled by Myelin. 
Operation is not supported.)
```

This happens because `--trt-outputs mark all` disables TensorRT's layer fusion and can interfere with the Myelin optimizer, which is TensorRT's internal compiler for certain operations.

## Recommended Debugging Workflow

### Step 1: Verify the Issue with FP32

First, confirm that the model works correctly in FP32 precision:

```bash
polygraphy run model.onnx --trt --data-loader-script loader.py -v --validate
```

If this passes, the issue is specific to FP16 precision.

### Step 2: Compare FP16 Against a Reference Implementation

Compare TensorRT FP16 outputs against ONNX Runtime to confirm the accuracy issue:

```bash
polygraphy run model.onnx --trt --fp16 --precision-constraints none \
    --onnxrt --data-loader-script loader.py -v \
    --atol 1e-2 --rtol 1e-2
```

**Note:** You may need to adjust tolerances (`--atol` and `--rtol`) for FP16 comparisons.

### Step 3: Check if FP16 is Viable for Your Model

Before debugging TensorRT-specific issues, verify that your model can run in FP16 at all by converting the ONNX model to FP16 and running it with ONNX Runtime:

```bash
# Convert model to FP16
polygraphy convert model.onnx --convert-to fp16 -o model_fp16.onnx

# Validate FP16 model with ONNX Runtime
polygraphy run model_fp16.onnx --onnxrt --validate \
    --data-loader-script loader.py -v
```

If this fails with NaN values, the issue is a fundamental limitation of running your model in FP16, not a TensorRT-specific problem. See [Working With Reduced Precision](./work_with_reduced_precision.md) for guidance on addressing this.

### Step 4: Use Debug Reduce to Isolate the Failing Subgraph

When `--trt-outputs mark all` fails, use the `debug reduce` approach to isolate the problematic part of the model:

#### 4.1: Prepare the Model

Freeze input shapes and fold constants:

```bash
polygraphy surgeon sanitize model.onnx -o folded.onnx --fold-constants \
    --override-input-shapes input_name:[1,3,224,224]
```

**Note:** Replace `input_name:[1,3,224,224]` with your actual input names and shapes.

#### 4.2: Generate Golden Outputs

Generate reference outputs using ONNX Runtime (or FP32 TensorRT if ONNX Runtime also shows issues):

```bash
# Save inputs and outputs from reference implementation
polygraphy run folded.onnx --onnxrt \
    --data-loader-script loader.py \
    --save-inputs inputs.json \
    --save-outputs golden_outputs.json
```

#### 4.3: Run Debug Reduce

Use `debug reduce` to find the smallest failing subgraph:

```bash
polygraphy debug reduce folded.onnx -o reduced.onnx \
    --mode=bisect \
    --load-inputs inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --precision-constraints none \
        --load-inputs inputs.json \
        --load-outputs golden_outputs.json \
        --atol 1e-2 --rtol 1e-2
```

This will iteratively reduce the model to find the smallest subgraph that still exhibits the NaN issue.

#### 4.4: Further Refine with Linear Mode

After bisect mode, refine the result with linear mode:

```bash
polygraphy debug reduce reduced.onnx -o final_reduced.onnx \
    --mode=linear \
    --load-inputs inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --precision-constraints none \
        --load-inputs inputs.json \
        --load-outputs golden_outputs.json \
        --atol 1e-2 --rtol 1e-2
```

### Step 5: Inspect the Reduced Model

Examine the reduced model to identify problematic operations:

```bash
polygraphy inspect model final_reduced.onnx --show layers
```

### Step 6: Apply Precision Constraints

Once you've identified the problematic layers, you can selectively run them in FP32 while keeping the rest of the model in FP16:

```bash
polygraphy run model.onnx --trt --fp16 \
    --precision-constraints obey \
    --layer-precisions layer_name:fp32 \
    --data-loader-script loader.py -v --validate
```

**Note:** Replace `layer_name` with the actual name(s) of the problematic layer(s) identified in Step 5.

You can specify multiple layers:
```bash
--layer-precisions layer1:fp32 layer2:fp32 layer3:fp32
```

### Step 7: Use Debug Precision (Alternative Approach)

If you have many layers and want to automate finding which layers need FP32 precision, use the `debug precision` tool:

```bash
polygraphy debug precision model.onnx \
    --int-min 16 --int-max 32 \
    --data-loader-script loader.py \
    --check polygraphy run polygraphy_debug.engine --trt \
        --load-inputs inputs.json \
        --load-outputs golden_outputs.json \
        --atol 1e-2 --rtol 1e-2
```

This will automatically bisect through layers to find the minimal set that needs higher precision.

## Alternative Approaches When Layer-wise Comparison Isn't Possible

### Approach 1: Manual Binary Search

If automated tools fail, manually extract subgraphs and test them:

1. Identify the model's intermediate tensors:
   ```bash
   polygraphy inspect model model.onnx --show layers
   ```

2. Extract a subgraph up to a specific output:
   ```bash
   polygraphy surgeon extract model.onnx -o subgraph.onnx \
       --outputs intermediate_tensor_name
   ```

3. Test the subgraph:
   ```bash
   polygraphy run subgraph.onnx --trt --fp16 --onnxrt \
       --data-loader-script loader.py -v --validate
   ```

4. Repeat with different intermediate tensors to narrow down the problematic region.

### Approach 2: Incremental Output Marking

Instead of marking all outputs, incrementally mark specific outputs:

```bash
polygraphy run model.onnx --trt --fp16 \
    --trt-outputs output1 output2 output3 \
    --onnxrt --onnx-outputs output1 output2 output3 \
    --data-loader-script loader.py -v
```

Start with a few intermediate outputs and gradually add more until you find where NaN is introduced.

### Approach 3: Use Profiling and Logging

Build the engine with detailed profiling to understand layer execution:

```bash
polygraphy run model.onnx --trt --fp16 \
    --precision-constraints none \
    --data-loader-script loader.py \
    --save-engine model_fp16.engine \
    --trt-config-script config.py
```

Where `config.py` contains:
```python
from polygraphy.backend.trt import CreateConfig
from polygraphy import cuda
import tensorrt as trt

def my_config(builder, network):
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP16)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    return config
```

Then inspect the engine:
```bash
polygraphy inspect model model_fp16.engine --show layers
```

## Common Causes of FP16 NaN Issues

1. **Numerical Overflow/Underflow**: FP16 has a much smaller dynamic range than FP32 (±65504 vs ±3.4×10³⁸). Operations that produce large intermediate values may overflow.

2. **Exponential Operations**: Operations like `exp()`, `pow()`, and `softmax` can easily overflow in FP16.

3. **Division by Small Numbers**: Can lead to infinity or NaN in FP16.

4. **Accumulation Errors**: Long chains of operations can accumulate rounding errors.

5. **Uninitialized or Invalid Inputs**: Ensure your data loader provides valid input data.

## Best Practices

1. **Always validate with real data**: Random synthetic data may not expose FP16 issues that real data would.

2. **Check input data ranges**: Normalize inputs to reasonable ranges (e.g., [0, 1] or [-1, 1]).

3. **Use mixed precision strategically**: Keep numerically sensitive operations (like normalization, softmax, loss calculations) in FP32.

4. **Test incrementally**: When developing models, test FP16 compatibility early and often.

5. **Consider model architecture**: Some architectures (e.g., those with residual connections, batch normalization) are more FP16-friendly.

## Troubleshooting Tips

### Issue: "Invalid Engine" or Myelin Errors

**Solution**: Avoid using `--trt-outputs mark all`. Use the `debug reduce` approach instead.

### Issue: Different Results on Different Runs

**Solution**: This may indicate a flaky tactic. Use `polygraphy debug build` to identify problematic tactics:

```bash
polygraphy debug build model.onnx --fp16 \
    --data-loader-script loader.py \
    --check polygraphy run polygraphy_debug.engine --trt \
        --load-inputs inputs.json \
        --load-outputs golden_outputs.json
```

### Issue: Model Works in FP16 with ONNX Runtime but Not TensorRT

**Solution**: This suggests a TensorRT-specific issue. Use `debug reduce` to create a minimal failing case and report it as a bug.

### Issue: Cannot Reproduce with Synthetic Data

**Solution**: Use real input data. See [Using Custom Input Data](./use_custom_input_data.md) for details.

## Summary

When debugging FP16 NaN issues in TensorRT:

1. ✅ Verify the model works in FP32
2. ✅ Check if the model can run in FP16 at all (test with ONNX Runtime)
3. ✅ Use `debug reduce` instead of `--trt-outputs mark all` when Myelin errors occur
4. ✅ Identify problematic layers and apply selective precision constraints
5. ✅ Use `debug precision` for automated layer precision tuning
6. ✅ Test with real input data, not just synthetic data

## See Also

- [Debugging TensorRT Accuracy Issues](./debug_accuracy.md)
- [Working With Reduced Precision](./work_with_reduced_precision.md)
- [Using Custom Input Data](./use_custom_input_data.md)
- [Reducing Failing ONNX Models](../examples/cli/debug/02_reducing_failing_onnx_models/)
- [Checking for NaN/Inf](../examples/cli/run/07_checking_nan_inf/)
- [Adding Precision Constraints](../examples/cli/run/08_adding_precision_constraints/)
