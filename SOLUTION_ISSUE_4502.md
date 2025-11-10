# Solution for GitHub Issue #4502: How to debug TRT FP16 NaN output with Polygraphy

## Issue Summary

The user encountered NaN outputs when running FP16 inference with TensorRT using Polygraphy. When attempting to debug using `--trt-outputs mark all` to get layer-wise outputs, they received a Myelin optimizer error:

```
[E] 2: [myelinBuilderUtils.cpp::operator()::751] Error Code 2: Internal Error 
([ShapeHostToDeviceCopy 0] requires bool or uint8 I/O but node can not be handled by Myelin. 
Operation is not supported.)
```

## Root Cause

The Myelin optimizer error occurs because marking all tensors as network outputs (`--trt-outputs mark all`) can disable TensorRT's layer fusion optimizations. This prevents the Myelin optimizer from handling certain operations that require specific I/O types.

## Solution Provided

I've created comprehensive documentation and examples to address this issue with multiple debugging strategies:

### 1. New How-To Guide: `debug_fp16_nan_issues.md`

**Location**: `/tools/Polygraphy/how-to/debug_fp16_nan_issues.md`

This comprehensive guide provides:

- **Understanding FP16 NaN Issues**: Explains why NaN occurs in FP16 (limited dynamic range)
- **Initial Validation**: How to verify the issue is FP16-specific
- **Multiple Debugging Strategies**:
  
  **Strategy 1: Layer-wise Comparison (Preferred)**
  - Try `--trt-outputs mark all` first
  - If it works, directly identifies the problematic layer
  
  **Strategy 2: Binary Search with Model Reduction (When Strategy 1 Fails)**
  - Use `polygraphy debug reduce` to iteratively reduce the model
  - Avoids the Myelin optimizer error by not marking all outputs
  - Steps:
    1. Sanitize model with `polygraphy surgeon sanitize`
    2. Generate golden outputs with ONNX-Runtime
    3. Use `debug reduce --mode=bisect` for binary search
    4. Refine with `debug reduce --mode=linear`
    5. Inspect the reduced model to identify problematic layers
  
  **Strategy 3: Precision Constraints**
  - Force problematic layers to run in FP32
  - Provides example scripts for constraining by name, type, or pattern
  
  **Strategy 4: Compare with ONNX-Runtime FP16**
  - Determine if the issue is TensorRT-specific or inherent to FP16

- **Handling Myelin Optimizer Errors**: Alternative approaches when `--trt-outputs mark all` fails
- **Common Causes and Solutions**: Specific guidance for softmax, normalization, division, etc.
- **Complete Example Workflow**: End-to-end commands for debugging

### 2. New Example: `09_debugging_fp16_nan_outputs`

**Location**: `/tools/Polygraphy/examples/cli/run/09_debugging_fp16_nan_outputs/`

Contains:

- **README.md**: Practical step-by-step example demonstrating:
  - The problem and error messages
  - All three debugging approaches with actual commands
  - How to fix issues with precision constraints
  - Complete workflow from problem to solution

- **precision_constraints.py**: Example script showing four approaches:
  - Constrain by layer name
  - Constrain by layer type
  - Constrain by name pattern
  - Hybrid approach combining all strategies

### 3. Updated Existing Documentation

**Updated `debug_accuracy.md`**:
- Added new section "Are You Seeing NaN Values with FP16?" at the beginning of the flowchart
- Added note about Myelin optimizer errors in the "Is Layerwise An Option?" section
- Links to the new comprehensive FP16 NaN debugging guide

**Updated `work_with_reduced_precision.md`**:
- Added dedicated section on NaN issues with FP16
- Links to the new debugging guide
- Distinguishes between NaN issues and general accuracy issues

## How to Use the Solution

For users encountering the same issue, the recommended workflow is:

### Quick Start (Recommended)

```bash
# 1. Verify the issue
polygraphy run model.onnx --trt --fp16 --data-loader-script loader.py --validate --fail-fast

# 2. Try layer-wise comparison first
polygraphy run model.onnx --trt --fp16 --onnxrt \
    --trt-outputs mark all --onnx-outputs mark all \
    --data-loader-script loader.py --validate --fail-fast -v
```

### If Myelin Error Occurs (Alternative Approach)

```bash
# 3. Sanitize the model
polygraphy surgeon sanitize model.onnx -o folded.onnx --fold-constants

# 4. Generate golden outputs
polygraphy run folded.onnx --onnxrt \
    --data-loader-script loader.py \
    --save-inputs inputs.json \
    --onnx-outputs mark all \
    --save-outputs layerwise_golden.json

# 5. Create layerwise inputs
polygraphy data to-input inputs.json layerwise_golden.json -o layerwise_inputs.json

# 6. Use debug reduce to find problematic layers
polygraphy debug reduce folded.onnx -o reduced.onnx --mode=bisect \
    --load-inputs layerwise_inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --load-inputs layerwise_inputs.json --validate --fail-fast

# 7. Refine the reduction
polygraphy debug reduce reduced.onnx -o final_reduced.onnx --mode=linear \
    --load-inputs layerwise_inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --load-inputs layerwise_inputs.json --validate --fail-fast

# 8. Inspect the problematic layers
polygraphy inspect model final_reduced.onnx --show layers

# 9. Apply precision constraints (create precision_constraints.py)
polygraphy run model.onnx --trt --fp16 \
    --trt-config-script precision_constraints.py \
    --data-loader-script loader.py --validate
```

## Key Benefits of This Solution

1. **Addresses the Specific Error**: Provides alternative debugging methods when `--trt-outputs mark all` fails with Myelin errors

2. **Multiple Strategies**: Offers several approaches depending on the situation and user preference

3. **Practical Examples**: Includes working code and commands that users can adapt to their models

4. **Comprehensive Coverage**: Covers the entire workflow from problem identification to solution implementation

5. **Integration with Existing Docs**: Updates existing documentation to guide users to the right resources

6. **Reusable Scripts**: Provides precision constraint scripts that can be easily customized

## Files Changed/Created

### New Files:
1. `/tools/Polygraphy/how-to/debug_fp16_nan_issues.md` - Comprehensive how-to guide
2. `/tools/Polygraphy/examples/cli/run/09_debugging_fp16_nan_outputs/README.md` - Practical example
3. `/tools/Polygraphy/examples/cli/run/09_debugging_fp16_nan_outputs/precision_constraints.py` - Example script

### Modified Files:
1. `/tools/Polygraphy/how-to/debug_accuracy.md` - Added FP16 NaN section and Myelin error handling
2. `/tools/Polygraphy/how-to/work_with_reduced_precision.md` - Added reference to NaN debugging

## Answer to Original Questions

**Q: Can I get the layerwise outputs from TRT model?**

A: Yes, but with caveats:
- Try `--trt-outputs mark all` first
- If you get Myelin errors, use the model reduction approach (`polygraphy debug reduce`) instead
- Alternatively, mark outputs incrementally rather than all at once

**Q: How can I debug this NaN issue?**

A: Follow the comprehensive workflow in the new documentation:
1. Use `polygraphy debug reduce` to isolate the problematic subgraph (avoids Myelin errors)
2. Identify the specific layers causing NaN
3. Apply precision constraints to force those layers to FP32
4. Verify the fix doesn't significantly impact performance

## Testing Recommendations

Users should test the solution by:
1. Following the example workflow in `09_debugging_fp16_nan_outputs/README.md`
2. Adapting the `precision_constraints.py` script to their specific model
3. Verifying that the precision constraints resolve the NaN issue without excessive performance degradation

## Additional Notes

- The solution is backward compatible and doesn't change any existing Polygraphy functionality
- All new documentation follows the existing Polygraphy documentation style and structure
- The solution provides both quick fixes and comprehensive debugging strategies
- Links between related documentation ensure users can navigate the debugging process effectively
