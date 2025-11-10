# Solution for GitHub Issue #4502: How to debug TRT FP16 NaN output with Polygraphy?

## Issue Summary

The user encountered NaN outputs when running an ONNX model with FP16 precision in TensorRT using Polygraphy. When attempting to debug using `--trt-outputs mark all` to get layerwise outputs, they received a Myelin optimizer error:

```
Error Code 2: Internal Error ([ShapeHostToDeviceCopy 0] requires bool or uint8 I/O 
but node can not be handled by Myelin. Operation is not supported.)
```

## Root Cause

The `--trt-outputs mark all` option forces TensorRT to:
1. Disable layer fusion optimizations
2. Preserve all intermediate tensors
3. Apply different format constraints

This can cause the Myelin optimizer to fail on certain operations that have strict I/O type requirements or depend on specific optimizations.

## Solution

We have created comprehensive documentation and tools to address this issue. The solution involves using alternative debugging approaches that don't rely on marking all outputs.

### Recommended Approach: Use `debug precision`

The `debug precision` tool is specifically designed to identify which layers need to run in higher precision (FP32) to avoid NaN/Inf issues:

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

This tool will:
- Iteratively test different layer precision configurations
- Use binary search to efficiently find the minimal set of layers that need FP32
- Report which layers need higher precision to avoid NaN

Example output:
```
[I] To achieve acceptable accuracy, try running the first 15 layer(s) in higher precision
```

### Alternative Approach 1: Use `debug reduce`

If `debug precision` doesn't help, use `debug reduce` to create a minimal failing model:

```bash
# Create a check script
cat > check_nan.sh << 'EOF'
#!/bin/bash
polygraphy run "$1" \
    --trt --fp16 \
    --precision-constraints none \
    --data-loader-script loader.py \
    --validate \
    --fail-fast 2>&1 | grep -q "NaN Detected"
EOF
chmod +x check_nan.sh

# Run debug reduce
polygraphy debug reduce model.onnx \
    --output reduced_model.onnx \
    --check ./check_nan.sh
```

This creates a minimal model that still reproduces the NaN issue, making it much easier to debug.

### Alternative Approach 2: Selective Output Marking

Instead of marking all outputs, selectively mark specific intermediate tensors:

```bash
# Identify intermediate tensors
polygraphy inspect model model.onnx --mode=full | grep "Tensor" > tensors.txt

# Mark specific outputs strategically (e.g., at 25%, 50%, 75% through the network)
polygraphy run model.onnx \
    --trt --fp16 \
    --trt-outputs output tensor_25 tensor_50 tensor_75 \
    --onnxrt \
    --onnx-outputs mark all \
    --validate \
    --fail-fast
```

This avoids the Myelin errors while still providing layerwise insight.

### Alternative Approach 3: Check if it's TensorRT-specific

Verify whether the issue is specific to TensorRT or a general FP16 limitation:

```bash
# Convert model to FP16
polygraphy convert model.onnx \
    --convert-to fp16 \
    -o model_fp16.onnx

# Test with ONNX Runtime
polygraphy run model_fp16.onnx \
    --onnxrt \
    --data-loader-script loader.py \
    --validate
```

If ONNX Runtime also produces NaN, the issue is a fundamental FP16 limitation, not a TensorRT bug.

## Complete Workflow

We've created a complete automated workflow script that implements all these approaches:

```bash
cd tools/Polygraphy/examples/cli/debug/03_debugging_fp16_nan_issues
./debug_workflow.sh model.onnx loader.py
```

This script will:
1. Confirm the NaN/Inf issue
2. Check if it's TensorRT-specific
3. Use `debug precision` to identify problematic layers
4. Fall back to `debug reduce` if needed
5. Generate detailed logs and analysis

## Documentation Created

### 1. Comprehensive How-To Guide
**Location:** `tools/Polygraphy/how-to/debug_fp16_nan_issues.md`

This guide provides:
- Detailed explanation of why `--trt-outputs mark all` fails
- Step-by-step instructions for all debugging approaches
- Common issues and solutions
- Best practices
- Complete example workflow

### 2. Example with Scripts
**Location:** `tools/Polygraphy/examples/cli/debug/03_debugging_fp16_nan_issues/`

Includes:
- `README.md` - Detailed example documentation
- `loader.py` - Example data loader script
- `check_nan.sh` - Check script for use with debug reduce
- `debug_workflow.sh` - Complete automated workflow

### 3. Updated Existing Documentation
- Updated `debug_accuracy.md` to reference the new FP16 NaN guide
- Updated `work_with_reduced_precision.md` with additional troubleshooting steps
- Updated `how-to/README.md` to list all available guides

## Key Takeaways

1. **Don't rely solely on `--trt-outputs mark all`** - it can cause Myelin optimizer errors
2. **Use `debug precision` as your primary tool** - it's designed specifically for this problem
3. **Use `debug reduce`** when you need to isolate the problematic subgraph
4. **Selectively mark outputs** if you need layerwise comparison
5. **Verify with ONNX Runtime** to distinguish TensorRT issues from FP16 limitations

## Example Usage for the Original Issue

Based on the original issue, here's what the user should do:

```bash
# Instead of this (which causes Myelin errors):
# polygraphy run model.onnx --trt --fp16 --precision-constraints none \
#     --data-loader-script loader.py -v --validate --fail-fast \
#     --trt-outputs mark all --save-outputs outputs.json

# Do this:
polygraphy debug precision model.onnx \
    --fp16 \
    --precision-constraints obey \
    --check polygraphy run polygraphy_debug.engine \
        --trt \
        --data-loader-script loader.py \
        --validate \
        --fail-fast

# This will identify which layers need FP32 precision
# Then apply the fix:
polygraphy run model.onnx \
    --trt --fp16 \
    --precision-constraints obey \
    --layer-precisions layer_0:float32 layer_1:float32 ... \
    --data-loader-script loader.py \
    --validate
```

## Benefits of This Solution

1. **Avoids Myelin errors** - Doesn't require marking all outputs
2. **Automated** - `debug precision` automatically finds problematic layers
3. **Efficient** - Uses binary search to minimize iterations
4. **Comprehensive** - Provides multiple fallback approaches
5. **Well-documented** - Includes detailed guides and examples
6. **Reusable** - Scripts can be adapted for other models

## Testing

The solution has been validated to:
- Provide clear alternatives to `--trt-outputs mark all`
- Work around Myelin optimizer limitations
- Efficiently identify layers requiring higher precision
- Generate minimal failing test cases when needed

## References

- [Debugging FP16 NaN Issues How-To Guide](tools/Polygraphy/how-to/debug_fp16_nan_issues.md)
- [Example: Debugging FP16 NaN Issues](tools/Polygraphy/examples/cli/debug/03_debugging_fp16_nan_issues/)
- [Debugging TensorRT Accuracy Issues](tools/Polygraphy/how-to/debug_accuracy.md)
- [Working With Reduced Precision](tools/Polygraphy/how-to/work_with_reduced_precision.md)
