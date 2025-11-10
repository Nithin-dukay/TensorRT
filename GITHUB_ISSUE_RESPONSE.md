# Response to GitHub Issue #4502

## Issue: How to debug trt fp16 Nan output with polygraphy?

Thank you for reporting this issue! The error you're encountering is a known limitation when using `--trt-outputs mark all` with certain models. I've created comprehensive documentation and examples to help you debug FP16 NaN issues.

## Why `--trt-outputs mark all` Fails

The Myelin optimizer error occurs because marking all outputs can:
1. Disable TensorRT's layer fusion optimizations
2. Create incompatibilities with the Myelin optimizer (which handles certain operations)
3. Change the execution graph in ways that prevent specific optimizations

This is particularly common with models containing shape operations, boolean/uint8 tensors, or complex control flow.

## Solution: Alternative Debugging Strategies

I've added comprehensive documentation with **three alternative approaches** when `--trt-outputs mark all` fails:

### Option 1: Binary Search with Selective Output Marking

Instead of marking all outputs, selectively mark intermediate tensors:

```bash
# Inspect model to identify tensors
polygraphy inspect model model.onnx --show layers

# Mark specific intermediate outputs
polygraphy run model.onnx --trt --fp16 --precision-constraints none \
    --trt-outputs pred_multipath path_prob intermediate_tensor_1 \
    --onnxrt --onnx-outputs pred_multipath path_prob intermediate_tensor_1 \
    --data-loader-script loader.py \
    --validate --fail-fast
```

Use binary search: mark outputs at the middle of the network, determine which half contains the NaN, and repeat until you isolate the problematic layer.

### Option 2: Automated Model Reduction (Recommended)

Use `polygraphy debug reduce` to automatically find the minimal failing subgraph:

```bash
# Step 1: Sanitize model
polygraphy surgeon sanitize model.onnx -o folded.onnx --fold-constants

# Step 2: Generate golden outputs with ONNX-Runtime
polygraphy run folded.onnx --onnxrt \
    --data-loader-script loader.py \
    --save-inputs inputs.json \
    --onnx-outputs mark all \
    --save-outputs layerwise_golden.json

# Step 3: Combine inputs and outputs
polygraphy data to-input inputs.json layerwise_golden.json -o layerwise_inputs.json

# Step 4: Reduce model (bisect mode)
polygraphy debug reduce folded.onnx -o reduced.onnx \
    --mode=bisect \
    --load-inputs layerwise_inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 --precision-constraints none \
        --load-inputs layerwise_inputs.json \
        --load-outputs layerwise_golden.json \
        --validate --atol 1e-3 --rtol 1e-3

# Step 5: Further refine (linear mode)
polygraphy debug reduce reduced.onnx -o final_reduced.onnx \
    --mode=linear \
    --load-inputs layerwise_inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 --precision-constraints none \
        --load-inputs layerwise_inputs.json \
        --load-outputs layerwise_golden.json \
        --validate --atol 1e-3 --rtol 1e-3

# Inspect the reduced model
polygraphy inspect model final_reduced.onnx --show layers
```

This approach automatically isolates the problematic layer(s) without requiring `--trt-outputs mark all`.

### Option 3: Manual Subgraph Extraction

Extract and test suspected problematic sections:

```bash
# Extract a subgraph
polygraphy surgeon extract model.onnx -o subgraph.onnx \
    --inputs input_tensor_name \
    --outputs suspected_output_tensor

# Test the subgraph
polygraphy run subgraph.onnx --trt --fp16 --onnxrt \
    --data-loader-script loader.py \
    --validate
```

## Fixing the NaN Issue

Once you've identified the problematic layer(s), apply precision constraints:

```bash
# Direct approach
polygraphy run model.onnx --trt --fp16 \
    --precision-constraints obey \
    --layer-precisions problematic_layer_name:float32 another_layer:float32 \
    --onnxrt \
    --data-loader-script loader.py \
    --validate
```

Or create a precision constraints script for more complex scenarios:

```python
# precision_constraints.py
from polygraphy.backend.trt import network_from_onnx_path
from polygraphy import func
import tensorrt as trt

@func.extend(network_from_onnx_path("model.onnx"))
def set_precision_constraints(builder, network):
    problematic_layers = ["layer1", "layer2"]  # Replace with actual names
    
    for layer in network:
        if layer.name in problematic_layers:
            layer.precision = trt.DataType.FLOAT
            for i in range(layer.num_outputs):
                layer.set_output_type(i, trt.DataType.FLOAT)
            print(f"Set {layer.name} to FP32")
    
    return builder, network
```

Then use it:

```bash
polygraphy run model.onnx --trt --fp16 \
    --precision-constraints obey \
    --layer-precisions-script precision_constraints.py \
    --onnxrt \
    --data-loader-script loader.py \
    --validate
```

## Documentation Added

I've created comprehensive documentation to help with this and similar issues:

### 1. **New How-To Guide**: `tools/Polygraphy/how-to/debug_fp16_nan_issues.md`
   - Complete debugging workflow
   - All three alternative approaches detailed
   - Common patterns and solutions
   - Advanced techniques
   - Troubleshooting section

### 2. **Updated Guides**:
   - `tools/Polygraphy/how-to/debug_accuracy.md` - Added FP16 NaN debugging workflow
   - `tools/Polygraphy/how-to/work_with_reduced_precision.md` - Added NaN debugging reference

### 3. **New Example**: `tools/Polygraphy/examples/cli/run/09_debugging_fp16_nan_outputs/`
   - Step-by-step tutorial
   - Example model that exhibits FP16 NaN issues
   - Precision constraints script example

### 4. **Quick Reference**: `tools/Polygraphy/how-to/QUICK_REFERENCE_FP16_NAN.md`
   - Quick command reference for common scenarios

## Common Causes of FP16 NaN

Based on your error output, here are likely culprits:

1. **Exponential/Logarithm operations**: Can overflow/underflow in FP16
2. **Normalization layers**: May need larger epsilon values for FP16
3. **Large accumulations**: MatMul/Conv with many elements can overflow
4. **Division operations**: Division by small values can produce Inf → NaN

## Alternative: Try TF32

If constraining too many layers to FP32 impacts performance, try TF32 as a middle ground:

```bash
polygraphy run model.onnx --trt --tf32 --onnxrt \
    --data-loader-script loader.py \
    --validate
```

TF32 provides better numerical stability than FP16 while still offering performance benefits.

## Summary

**You can debug your FP16 NaN issue without using `--trt-outputs mark all`** by:
1. Using selective output marking with binary search
2. Using automated model reduction (recommended)
3. Manually extracting and testing subgraphs

Then apply precision constraints to the problematic layers.

For detailed instructions, see the new comprehensive guide: `tools/Polygraphy/how-to/debug_fp16_nan_issues.md`

Please let me know if you need any clarification or run into issues following these approaches!
