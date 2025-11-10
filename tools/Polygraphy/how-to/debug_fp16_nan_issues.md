# Debugging FP16 NaN Issues in TensorRT

## Introduction

When running models with FP16 precision in TensorRT, you may encounter NaN (Not a Number) or Inf (Infinity) values in the outputs. This guide provides a systematic approach to debugging such issues, especially when the standard layerwise comparison approach (`--trt-outputs mark all`) fails due to TensorRT optimization constraints or Myelin errors.

## Table of Contents

- [Understanding the Problem](#understanding-the-problem)
- [Initial Validation](#initial-validation)
- [Debugging Approaches](#debugging-approaches)
  - [Approach 1: Using debug precision (Recommended)](#approach-1-using-debug-precision-recommended)
  - [Approach 2: Using debug reduce](#approach-2-using-debug-reduce)
  - [Approach 3: Manual Layer-by-Layer Investigation](#approach-3-manual-layer-by-layer-investigation)
  - [Approach 4: Selective Output Marking](#approach-4-selective-output-marking)
- [Common Issues and Solutions](#common-issues-and-solutions)
- [Best Practices](#best-practices)

## Understanding the Problem

### Why Does `--trt-outputs mark all` Fail?

When you use `--trt-outputs mark all`, TensorRT is forced to:
1. Disable certain layer fusions that would normally optimize the network
2. Preserve intermediate tensors that would otherwise be eliminated
3. Apply different format constraints to accommodate multiple outputs

This can lead to errors such as:
```
Error Code 2: Internal Error ([ShapeHostToDeviceCopy 0] requires bool or uint8 I/O 
but node can not be handled by Myelin. Operation is not supported.)
```

These errors occur because marking all outputs can prevent TensorRT's Myelin optimizer from handling certain operations, or it may expose incompatibilities in the network that are normally hidden by optimizations.

### When Does This Happen?

This typically occurs with:
- Complex models with many intermediate tensors
- Models using dynamic shapes
- Models with operations that have strict I/O type requirements
- Models where layer fusion is critical for correctness

## Initial Validation

Before diving into debugging, confirm that you're actually experiencing a NaN/Inf issue:

```bash
polygraphy run model.onnx \
    --trt --fp16 \
    --precision-constraints none \
    --data-loader-script loader.py \
    --validate \
    --fail-fast \
    -v
```

This command will:
- Run the model with FP16 precision
- Use your custom data loader
- Validate outputs for NaN/Inf values
- Stop at the first failure
- Provide verbose output

If you see output like:
```
[E] NaN Detected | One or more NaNs were encountered in this output
[E] Inf Detected | One or more non-finite values were encountered in this output
```

Then you have confirmed the issue and can proceed with debugging.

## Debugging Approaches

### Approach 1: Using debug precision (Recommended)

The `debug precision` tool is specifically designed to identify which layers need to run in higher precision (FP32) to avoid accuracy issues, including NaN/Inf problems.

#### Step 1: Run debug precision

```bash
polygraphy debug precision model.onnx \
    --fp16 \
    --precision-constraints obey \
    --int8 \
    --check polygraphy run polygraphy_debug.engine \
        --trt \
        --data-loader-script loader.py \
        --validate \
        --fail-fast
```

**Explanation:**
- `--fp16`: Enable FP16 precision
- `--precision-constraints obey`: Strictly follow precision constraints
- `--int8`: (Optional) If you're also using INT8
- `--check`: Command to validate each generated engine

#### Step 2: Understand the output

The tool will iteratively test different layer precision configurations and report:
```
[I] To achieve acceptable accuracy, try running the first 15 layer(s) in higher precision
```

#### Step 3: Apply the fix

Once you know which layers need FP32, you can build your engine with those constraints:

```bash
polygraphy run model.onnx \
    --trt --fp16 \
    --precision-constraints obey \
    --layer-precisions layer_0:float32 layer_1:float32 ... layer_14:float32 \
    --data-loader-script loader.py \
    --validate
```

#### Advanced Options

**Use linear search instead of bisect:**
```bash
polygraphy debug precision model.onnx \
    --fp16 \
    --mode linear \
    --check <validation_command>
```

**Search from outputs backward:**
```bash
polygraphy debug precision model.onnx \
    --fp16 \
    --direction reverse \
    --check <validation_command>
```

### Approach 2: Using debug reduce

When `debug precision` doesn't help or you need to isolate the problematic subgraph, use `debug reduce`:

#### Step 1: Create a check script

Create a file `check.sh`:
```bash
#!/bin/bash
polygraphy run model.onnx \
    --trt --fp16 \
    --precision-constraints none \
    --data-loader-script loader.py \
    --validate \
    --fail-fast 2>&1 | grep -q "NaN Detected"
```

Make it executable:
```bash
chmod +x check.sh
```

#### Step 2: Run debug reduce

```bash
polygraphy debug reduce model.onnx \
    --output reduced_model.onnx \
    --check ./check.sh
```

**Explanation:**
- This will iteratively remove nodes from the model
- It keeps only the nodes necessary to reproduce the NaN issue
- The result is a minimal failing model that's easier to debug

#### Step 3: Analyze the reduced model

```bash
polygraphy inspect model reduced_model.onnx --mode=full
```

This will show you the exact operations causing the issue.

#### Step 4: Test with ONNX Runtime

Verify if the issue is TensorRT-specific or a general FP16 limitation:

```bash
# First convert to FP16
polygraphy convert reduced_model.onnx \
    --convert-to fp16 \
    -o reduced_model_fp16.onnx

# Then test with ONNX Runtime
polygraphy run reduced_model_fp16.onnx \
    --onnxrt \
    --data-loader-script loader.py \
    --validate
```

If ONNX Runtime also produces NaN values, the issue is likely a fundamental FP16 limitation of your model, not a TensorRT bug.

### Approach 3: Manual Layer-by-Layer Investigation

When automated tools don't work, you can manually investigate:

#### Step 1: Inspect the model structure

```bash
polygraphy inspect model model.onnx --mode=full > model_structure.txt
```

#### Step 2: Extract subgraphs progressively

Start from the input and progressively include more layers:

```bash
# Extract first N layers
polygraphy surgeon extract model.onnx \
    -o subgraph_1.onnx \
    --inputs input_tensor \
    --outputs intermediate_tensor_1

# Test the subgraph
polygraphy run subgraph_1.onnx \
    --trt --fp16 \
    --onnxrt \
    --validate
```

Repeat this process, increasing the subgraph size until you find where NaN first appears.

#### Step 3: Isolate the problematic layer

Once you've narrowed it down, extract just the problematic layer:

```bash
polygraphy surgeon extract model.onnx \
    -o problem_layer.onnx \
    --inputs tensor_before_problem \
    --outputs tensor_after_problem
```

### Approach 4: Selective Output Marking

Instead of marking all outputs, selectively mark specific intermediate tensors:

#### Step 1: Identify key intermediate tensors

```bash
polygraphy inspect model model.onnx --mode=full | grep -E "Tensor|Output"
```

#### Step 2: Mark specific outputs

```bash
polygraphy run model.onnx \
    --trt --fp16 \
    --trt-outputs output_1 intermediate_tensor_5 intermediate_tensor_10 \
    --onnxrt \
    --onnx-outputs mark all \
    --validate \
    --fail-fast
```

**Strategy:**
- Start by marking outputs at 25%, 50%, 75% through the network
- Once you find the range where NaN appears, narrow it down further
- This avoids the issues with marking all outputs while still providing layerwise insight

#### Step 3: Save and compare outputs

```bash
polygraphy run model.onnx \
    --trt --fp16 \
    --trt-outputs output_1 intermediate_tensor_5 \
    --save-outputs trt_outputs.json \
    --data-loader-script loader.py

polygraphy run model.onnx \
    --onnxrt \
    --onnx-outputs output_1 intermediate_tensor_5 \
    --save-outputs onnx_outputs.json \
    --data-loader-script loader.py

# Compare the outputs
polygraphy run --load-outputs trt_outputs.json onnx_outputs.json
```

## Common Issues and Solutions

### Issue 1: Myelin Optimizer Errors

**Error:**
```
Error Code 2: Internal Error (Operation is not supported by Myelin)
```

**Solution:**
- Don't use `--trt-outputs mark all`
- Use `debug precision` or `debug reduce` instead
- If you must mark outputs, do so selectively (see Approach 4)

### Issue 2: Engine Build Fails with Marked Outputs

**Error:**
```
[!] Invalid Engine. Please ensure the engine was built correctly
```

**Solution:**
- The model may have operations incompatible with output marking
- Use `debug reduce` to create a simpler model
- Try marking fewer outputs at a time
- Check if the issue is with specific tensor types (bool, uint8)

### Issue 3: NaN Only Appears in Full Model

**Symptom:** Subgraphs work fine, but full model produces NaN

**Solution:**
- This suggests accumulation of numerical errors
- Use `debug precision` with `--direction forward`
- Consider using mixed precision more aggressively
- Check for operations that amplify small errors (exp, pow, etc.)

### Issue 4: Intermittent NaN Issues

**Symptom:** NaN appears only sometimes

**Solution:**
```bash
polygraphy debug build model.onnx \
    --fp16 \
    --artifacts-dir debug_artifacts \
    --until=10 \
    --check polygraphy run polygraphy_debug.engine \
        --trt \
        --data-loader-script loader.py \
        --validate \
        --fail-fast
```

This will build multiple engines and separate good/bad ones for analysis.

## Best Practices

### 1. Start with Validation

Always confirm the issue first:
```bash
polygraphy run model.onnx --trt --fp16 --validate -v
```

### 2. Use Custom Data Loaders

Random data may not trigger the issue. Use real data:
```python
# loader.py
import numpy as np

def load_data():
    # Load your actual input data
    data = np.load("real_input.npy")
    return {"input_tensor": data}
```

### 3. Check ONNX Runtime First

Verify if it's a TensorRT issue or FP16 limitation:
```bash
polygraphy run model.onnx --onnxrt --fp16 --validate
```

### 4. Use Verbose Logging

Get detailed information about where NaN appears:
```bash
polygraphy run model.onnx --trt --fp16 --validate -vv
```

The `-vv` flag will show exact locations of NaN values.

### 5. Document Your Findings

Keep track of which layers cause issues:
```bash
polygraphy inspect model model.onnx --mode=full > model_analysis.txt
# Add your notes about problematic layers
```

### 6. Incremental Debugging

Don't try to fix everything at once:
1. First, get the model running (even with poor accuracy)
2. Then, iteratively improve precision where needed
3. Use `debug precision` to automate this process

### 7. Consider Model Modifications

If FP16 issues persist:
- Add layer normalization
- Clip extreme values
- Use residual connections
- Retrain with FP16-aware training

## Example Workflow

Here's a complete workflow for debugging FP16 NaN issues:

```bash
# Step 1: Confirm the issue
polygraphy run model.onnx \
    --trt --fp16 \
    --data-loader-script loader.py \
    --validate --fail-fast -v

# Step 2: Check if it's TensorRT-specific
polygraphy run model.onnx \
    --onnxrt --fp16 \
    --data-loader-script loader.py \
    --validate

# Step 3: Use debug precision to find problematic layers
polygraphy debug precision model.onnx \
    --fp16 \
    --precision-constraints obey \
    --check polygraphy run polygraphy_debug.engine \
        --trt \
        --data-loader-script loader.py \
        --validate \
        --fail-fast

# Step 4: Apply the fix
# (Use the layer names from step 3)
polygraphy run model.onnx \
    --trt --fp16 \
    --precision-constraints obey \
    --layer-precisions problematic_layer_1:float32 problematic_layer_2:float32 \
    --data-loader-script loader.py \
    --validate

# Step 5: If debug precision doesn't work, try debug reduce
polygraphy debug reduce model.onnx \
    --output reduced_model.onnx \
    --check "polygraphy run {model} --trt --fp16 --validate --fail-fast 2>&1 | grep -q 'NaN Detected'"

# Step 6: Analyze the reduced model
polygraphy inspect model reduced_model.onnx --mode=full
```

## Additional Resources

- [Debugging TensorRT Accuracy Issues](./debug_accuracy.md)
- [Working With Reduced Precision](./work_with_reduced_precision.md)
- [Using Debug Subtools Effectively](./use_debug_subtools_effectively.md)
- [Checking for NaN/Inf Example](../examples/cli/run/07_checking_nan_inf/)
- [Debug Precision Example](../examples/cli/debug/01_debugging_flaky_trt_tactics/)
- [Debug Reduce Example](../examples/cli/debug/02_reducing_failing_onnx_models/)

## Summary

When debugging FP16 NaN issues in TensorRT:

1. **Don't rely solely on `--trt-outputs mark all`** - it can cause Myelin errors
2. **Use `debug precision`** as your primary tool - it's designed for this exact problem
3. **Use `debug reduce`** when you need to isolate the problematic subgraph
4. **Selectively mark outputs** if you need layerwise comparison
5. **Verify with ONNX Runtime** to distinguish TensorRT issues from FP16 limitations
6. **Document your findings** and apply precision constraints incrementally

By following these approaches, you can effectively debug FP16 NaN issues even when standard layerwise comparison tools fail.
