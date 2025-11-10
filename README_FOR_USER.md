# Solution for GitHub Issue #4502: Debugging FP16 NaN Outputs with Polygraphy

## Your Question
> How to debug trt fp16 Nan output with polygraphy?
> 
> I used `polygraphy run model.onnx --trt --fp16 --trt-outputs mark all` but got a Myelin error.

## Answer

You've encountered a known limitation: **marking all outputs can cause Myelin optimizer errors**. Here's how to debug FP16 NaN issues when `--trt-outputs mark all` fails.

## Quick Solution

### Step 1: Prepare Your Model
```bash
polygraphy surgeon sanitize model.onnx -o folded.onnx --fold-constants
```

### Step 2: Generate Golden Outputs (FP32)
```bash
polygraphy run folded.onnx --trt \
    --data-loader-script loader.py \
    --save-inputs inputs.json \
    --save-outputs golden_outputs.json
```

### Step 3: Find Problematic Layers Using Model Reduction
```bash
# Bisect mode - quickly narrow down the problem
polygraphy debug reduce folded.onnx -o reduced.onnx --mode=bisect \
    --load-inputs inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 --precision-constraints none \
        --load-inputs inputs.json --validate --fail-fast

# Linear mode - further refine
polygraphy debug reduce reduced.onnx -o minimal.onnx --mode=linear \
    --load-inputs inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 --precision-constraints none \
        --load-inputs inputs.json --validate --fail-fast
```

### Step 4: Identify the Problematic Layers
```bash
polygraphy inspect model minimal.onnx --show layers
```

### Step 5: Fix by Constraining Layers to FP32

Create `precision_constraints.py`:
```python
from polygraphy.backend.trt import CreateConfig
from polygraphy import func
import tensorrt as trt

@func.extend(CreateConfig())
def set_precision_constraints(config, network):
    # Replace with your actual problematic layer names
    fp32_layers = [
        "pred_multipath_layer",  # Example from your error
        "path_prob_layer",       # Example from your error
    ]
    
    for layer_idx in range(network.num_layers):
        layer = network.get_layer(layer_idx)
        if layer.name in fp32_layers:
            layer.precision = trt.DataType.FLOAT
            for output_idx in range(layer.num_outputs):
                layer.set_output_type(output_idx, trt.DataType.FLOAT)
            print(f"Constrained {layer.name} to FP32")
    
    return config
```

Run with constraints:
```bash
polygraphy run model.onnx --trt --fp16 \
    --trt-config-script precision_constraints.py \
    --data-loader-script loader.py \
    --validate
```

## Why Does `--trt-outputs mark all` Fail?

The Myelin optimizer error occurs because:
1. **Marking all outputs prevents layer fusion** - TensorRT normally fuses layers for optimization
2. **Unfused operations expose Myelin limitations** - Some operations can't be handled by Myelin when unfused
3. **Result: Error instead of debugging info** - You can't get the layer-wise outputs you need

## Why Model Reduction Works

The `debug reduce` approach:
- ✅ **Doesn't require marking all outputs** - Avoids Myelin errors
- ✅ **Automatically finds the problem** - Iteratively reduces the model
- ✅ **Identifies minimal failing case** - Shows exactly which layers cause NaN
- ✅ **Works reliably** - No optimizer conflicts

## Complete Documentation

I've created comprehensive documentation for you:

### 1. Main Guide (Read This First)
**Location**: `tools/Polygraphy/how-to/debug_fp16_nan_issues.md`

Covers:
- Understanding FP16 NaN issues
- Multiple debugging strategies
- Handling Myelin errors
- Common causes and solutions
- Complete workflows

### 2. Quick Reference
**Location**: `tools/Polygraphy/how-to/QUICK_REFERENCE_FP16_NAN.md`

One-page reference with all the key commands.

### 3. Working Example
**Location**: `tools/Polygraphy/examples/cli/run/09_debugging_fp16_nan_outputs/`

Includes:
- Complete tutorial README
- Example precision constraints script (4 different methods)
- Model generator for testing
- Data loader example

## Your Specific Case

Based on your error output showing NaN in `pred_multipath` and `path_prob`:

```bash
# 1. Prepare your model
polygraphy surgeon sanitize model.onnx -o folded.onnx --fold-constants

# 2. Generate golden outputs
polygraphy run folded.onnx --trt \
    --data-loader-script loader.py \
    --save-inputs inputs.json \
    --save-outputs golden.json

# 3. Find the problematic layers
polygraphy debug reduce folded.onnx -o reduced.onnx --mode=bisect \
    --load-inputs inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 --precision-constraints none \
        --load-inputs inputs.json --validate --fail-fast

# 4. Inspect what layers are in the reduced model
polygraphy inspect model reduced.onnx --show layers

# 5. Create precision_constraints.py with those layer names
# (See example above)

# 6. Run with constraints
polygraphy run model.onnx --trt --fp16 \
    --trt-config-script precision_constraints.py \
    --data-loader-script loader.py \
    --validate
```

## Alternative: Try Layer-wise First

Sometimes `--trt-outputs mark all` does work. Try it first:

```bash
polygraphy run model.onnx --trt --fp16 --onnxrt \
    --trt-outputs mark all --onnx-outputs mark all \
    --data-loader-script loader.py \
    --validate --fail-fast -v
```

If you get the Myelin error, use the model reduction approach above.

## Common FP16 NaN Causes

Your NaN issues might be caused by:
1. **Exponential operations** - `exp()` with large inputs exceeds FP16 max (~65,504)
2. **Softmax with large logits** - Can overflow during exponentiation
3. **Division by small numbers** - Can cause overflow
4. **Large activations** - Values exceeding FP16 range

## Need More Help?

1. **Read the comprehensive guide**: `tools/Polygraphy/how-to/debug_fp16_nan_issues.md`
2. **Try the example**: `tools/Polygraphy/examples/cli/run/09_debugging_fp16_nan_outputs/`
3. **Check the quick reference**: `tools/Polygraphy/how-to/QUICK_REFERENCE_FP16_NAN.md`

## Summary

**Problem**: `--trt-outputs mark all` causes Myelin errors  
**Solution**: Use `polygraphy debug reduce` to find problematic layers  
**Fix**: Constrain those layers to FP32 with precision constraints  
**Result**: Working FP16 model with acceptable accuracy  

The model reduction approach is more reliable than layer-wise marking and will successfully identify your NaN issues without Myelin errors.
