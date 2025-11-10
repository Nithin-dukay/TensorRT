# Debugging FP16 NaN Issues

## Introduction

This example demonstrates how to debug NaN (Not a Number) or Inf (Infinity) issues that occur when running models with FP16 precision in TensorRT, particularly when the standard approach of using `--trt-outputs mark all` fails due to Myelin optimizer errors.

## Background

When running models in FP16, you may encounter:
1. NaN or Inf values in the output
2. Errors when trying to mark all outputs for layerwise debugging:
   ```
   Error Code 2: Internal Error ([ShapeHostToDeviceCopy 0] requires bool or uint8 I/O 
   but node can not be handled by Myelin. Operation is not supported.)
   ```

This example shows alternative approaches to debug such issues.

## Running The Example

### Prerequisites

You'll need:
- An ONNX model that produces NaN/Inf in FP16
- A data loader script (optional, but recommended for reproducibility)

For this example, we'll use a hypothetical `model.onnx` and `loader.py`.

### Step 1: Confirm the Issue

First, verify that the model produces NaN/Inf values:

```bash
polygraphy run model.onnx \
    --trt --fp16 \
    --precision-constraints none \
    --validate \
    --fail-fast \
    -v
```

If you have a custom data loader:

```bash
polygraphy run model.onnx \
    --trt --fp16 \
    --precision-constraints none \
    --data-loader-script loader.py \
    --validate \
    --fail-fast \
    -v
```

Expected output:
```
[E] NaN Detected | One or more NaNs were encountered in this output
[E] Inf Detected | One or more non-finite values were encountered in this output
```

### Step 2: Check if It's TensorRT-Specific

Verify whether the issue is specific to TensorRT or a general FP16 limitation:

```bash
# Convert model to FP16
polygraphy convert model.onnx \
    --convert-to fp16 \
    -o model_fp16.onnx

# Test with ONNX Runtime
polygraphy run model_fp16.onnx \
    --onnxrt \
    --validate \
    -v
```

If ONNX Runtime also produces NaN, the issue is likely a fundamental FP16 limitation, not a TensorRT bug.

### Step 3: Use Debug Precision (Recommended Approach)

The `debug precision` tool automatically identifies which layers need to run in FP32:

```bash
polygraphy debug precision model.onnx \
    --fp16 \
    --precision-constraints obey \
    --check polygraphy run polygraphy_debug.engine \
        --trt \
        --validate \
        --fail-fast
```

With custom data loader:

```bash
polygraphy debug precision model.onnx \
    --fp16 \
    --precision-constraints obey \
    --check polygraphy run polygraphy_debug.engine \
        --trt \
        --data-loader-script loader.py \
        --validate \
        --fail-fast
```

The tool will output something like:
```
[I] To achieve acceptable accuracy, try running the first 15 layer(s) in higher precision
```

### Step 4: Apply the Fix

Once you know which layers need FP32, inspect the model to get layer names:

```bash
polygraphy inspect model model.onnx --mode=full > model_layers.txt
```

Then build the engine with precision constraints:

```bash
polygraphy run model.onnx \
    --trt --fp16 \
    --precision-constraints obey \
    --layer-precisions layer_0:float32 layer_1:float32 layer_2:float32 \
    --validate
```

### Alternative: Use Debug Reduce

If `debug precision` doesn't help, use `debug reduce` to create a minimal failing model:

#### Create a check script

Create `check_nan.sh`:
```bash
#!/bin/bash
polygraphy run "$1" \
    --trt --fp16 \
    --precision-constraints none \
    --validate \
    --fail-fast 2>&1 | grep -q "NaN Detected"
```

Make it executable:
```bash
chmod +x check_nan.sh
```

#### Run debug reduce

```bash
polygraphy debug reduce model.onnx \
    --output reduced_model.onnx \
    --check ./check_nan.sh
```

#### Analyze the reduced model

```bash
polygraphy inspect model reduced_model.onnx --mode=full
```

The reduced model will be much smaller and easier to debug.

### Alternative: Selective Output Marking

If you need layerwise comparison but `--trt-outputs mark all` fails, mark outputs selectively:

#### Step 1: Identify intermediate tensors

```bash
polygraphy inspect model model.onnx --mode=full | grep "Tensor" > tensors.txt
```

#### Step 2: Mark specific outputs strategically

Start with outputs at 25%, 50%, 75% through the network:

```bash
polygraphy run model.onnx \
    --trt --fp16 \
    --trt-outputs output tensor_25 tensor_50 tensor_75 \
    --onnxrt \
    --onnx-outputs mark all \
    --validate \
    --fail-fast
```

#### Step 3: Narrow down the range

Once you find the range where NaN appears, mark more outputs in that range:

```bash
polygraphy run model.onnx \
    --trt --fp16 \
    --trt-outputs output tensor_50 tensor_55 tensor_60 tensor_65 tensor_70 tensor_75 \
    --onnxrt \
    --onnx-outputs mark all \
    --validate \
    --fail-fast
```

## Advanced Options

### Using Linear Search

If bisect search doesn't work well, try linear search:

```bash
polygraphy debug precision model.onnx \
    --fp16 \
    --mode linear \
    --precision-constraints obey \
    --check polygraphy run polygraphy_debug.engine \
        --trt \
        --validate \
        --fail-fast
```

### Searching from Outputs Backward

Sometimes it's more effective to search from outputs backward:

```bash
polygraphy debug precision model.onnx \
    --fp16 \
    --direction reverse \
    --precision-constraints obey \
    --check polygraphy run polygraphy_debug.engine \
        --trt \
        --validate \
        --fail-fast
```

### Saving Outputs for Manual Comparison

Save outputs from both TensorRT and ONNX Runtime for manual analysis:

```bash
# TensorRT outputs
polygraphy run model.onnx \
    --trt --fp16 \
    --save-outputs trt_outputs.json

# ONNX Runtime outputs
polygraphy run model.onnx \
    --onnxrt \
    --save-outputs onnx_outputs.json

# Compare
polygraphy run --load-outputs trt_outputs.json onnx_outputs.json
```

## Understanding the Output

### Debug Precision Output

```
[I] RUNNING | Iteration 1 / ~4
[I] Marking layer(s): {0, 1, 2, 3, 4, 5, 6, 7} to run in float32 precision
[I] PASSED | Iteration 1 / ~4
[I] RUNNING | Iteration 2 / ~3
[I] Marking layer(s): {0, 1, 2, 3} to run in float32 precision
[I] PASSED | Iteration 2 / ~3
[I] RUNNING | Iteration 3 / ~2
[I] Marking layer(s): {0, 1} to run in float32 precision
[I] FAILED | Iteration 3 / ~2
[I] RUNNING | Iteration 4 / ~1
[I] Marking layer(s): {0, 1, 2} to run in float32 precision
[I] PASSED | Iteration 4 / ~1
[I] To achieve acceptable accuracy, try running the first 3 layer(s) in higher precision
```

This means layers 0, 1, and 2 need to run in FP32 to avoid NaN issues.

### Debug Reduce Output

```
[I] RUNNING | Iteration 1
[I] Reducing model: Trying to remove 50% of nodes
[I] PASSED | Iteration 1 - Reduced model still fails
[I] RUNNING | Iteration 2
[I] Reducing model: Trying to remove 75% of nodes
[I] PASSED | Iteration 2 - Reduced model still fails
...
[I] Reduced model saved to: reduced_model.onnx
[I] Original model had 100 nodes, reduced model has 5 nodes
```

The reduced model contains only the essential nodes that reproduce the NaN issue.

## Common Pitfalls

### Pitfall 1: Using Random Data

Random data may not trigger the NaN issue. Always use real input data when possible:

```python
# loader.py
import numpy as np

def load_data():
    # Load real data instead of random
    data = np.load("real_input.npy")
    return {"input_tensor": data}
```

### Pitfall 2: Not Checking ONNX Runtime

Always verify if the issue is TensorRT-specific:

```bash
polygraphy run model.onnx --onnxrt --fp16 --validate
```

If ONNX Runtime also fails, you need to modify your model or use FP32.

### Pitfall 3: Marking Too Many Outputs

Marking too many outputs can cause the same Myelin errors. Start with a few strategic outputs.

## See Also

- [Debugging FP16 NaN Issues How-To Guide](../../../../how-to/debug_fp16_nan_issues.md)
- [Debugging TensorRT Accuracy Issues](../../../../how-to/debug_accuracy.md)
- [Working With Reduced Precision](../../../../how-to/work_with_reduced_precision.md)
- [Checking for NaN/Inf](../../run/07_checking_nan_inf/)
- [Debugging Flaky TRT Tactics](../01_debugging_flaky_trt_tactics/)
- [Reducing Failing ONNX Models](../02_reducing_failing_onnx_models/)
