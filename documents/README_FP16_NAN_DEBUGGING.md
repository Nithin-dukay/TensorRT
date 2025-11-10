# FP16 NaN Debugging Documentation

This directory contains comprehensive documentation and tools for debugging FP16 NaN output issues in TensorRT models using Polygraphy.

## Files in This Directory

### 📚 Documentation

1. **[debugging_fp16_nan_issues.md](./debugging_fp16_nan_issues.md)** - Complete Guide
   - Comprehensive documentation covering all aspects of FP16 NaN debugging
   - Detailed explanations of why `--trt-outputs mark all` fails with Myelin errors
   - Multiple solution approaches with step-by-step instructions
   - Advanced options and troubleshooting tips
   - **Read this for**: In-depth understanding and reference

2. **[fp16_nan_debugging_quickstart.md](./fp16_nan_debugging_quickstart.md)** - Quick Reference
   - TL;DR version with fast solutions
   - Common scenarios and their solutions
   - Quick troubleshooting guide
   - Time estimates for each approach
   - **Read this for**: Quick solutions and common use cases

### 🛠️ Tools

3. **[debug_fp16_nan.sh](./debug_fp16_nan.sh)** - Automated Debugging Script
   - Bash script that automates the entire debugging workflow
   - Handles all steps from model preparation to finding problematic layers
   - Colored output for easy reading
   - Comprehensive error handling
   - **Use this for**: Automated end-to-end debugging

## Quick Start

### Option 1: Use the Automated Script (Recommended)

```bash
# Basic usage
./documents/debug_fp16_nan.sh -m model.onnx

# With custom data loader
./documents/debug_fp16_nan.sh -m model.onnx -d loader.py

# With input shapes
./documents/debug_fp16_nan.sh -m model.onnx -s "input:[1,3,224,224]"

# Full example
./documents/debug_fp16_nan.sh -m model.onnx -d loader.py -s "input:[1,3,224,224]" -o ./debug_output
```

### Option 2: Manual Step-by-Step

Follow the commands in [fp16_nan_debugging_quickstart.md](./fp16_nan_debugging_quickstart.md):

```bash
# 1. Prepare model
polygraphy surgeon sanitize model.onnx -o folded.onnx --fold-constants

# 2. Generate golden values
polygraphy run folded.onnx --onnxrt \
    --data-loader-script loader.py \
    --save-inputs inputs.json \
    --onnx-outputs mark all \
    --save-outputs golden.json

# 3. Combine inputs and outputs
polygraphy data to-input inputs.json golden.json -o layerwise_inputs.json

# 4. Find failing subgraph
polygraphy debug reduce folded.onnx -o reduced.onnx \
    --mode=bisect \
    --load-inputs layerwise_inputs.json \
    --fail-regex "NaN Detected" \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --load-inputs layerwise_inputs.json --validate -v

# 5. Inspect what's failing
polygraphy inspect model reduced.onnx --show layers
```

## Problem Statement

When running TensorRT models with FP16 precision, you may encounter:

1. **NaN outputs** in specific tensors
2. **Myelin optimizer errors** when trying to use `--trt-outputs mark all`
3. **Invalid engine builds** when attempting layerwise debugging

Example error:
```
[E] 2: [myelinBuilderUtils.cpp::operator()::751] Error Code 2: Internal Error 
([ShapeHostToDeviceCopy 0] requires bool or uint8 I/O but node can not be handled by Myelin. 
Operation is not supported.)
```

## Solution Overview

The key insight is that **you don't need to mark all outputs in TensorRT** to debug the issue. Instead:

1. Use **ONNX-Runtime** (which doesn't have Myelin) to generate golden values with `mark all`
2. Use **`debug reduce`** to iteratively bisect the model without marking outputs
3. Use **`debug precision`** to find which layers need FP32
4. Apply **precision constraints** to fix the issue

## Workflow Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│ 1. Prepare Model                                                │
│    polygraphy surgeon sanitize --fold-constants                 │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│ 2. Generate Golden Values (ONNX-Runtime)                        │
│    polygraphy run --onnxrt --onnx-outputs mark all              │
│    ✓ No Myelin issues with ONNX-Runtime                         │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│ 3. Create Layerwise Inputs                                      │
│    polygraphy data to-input inputs.json golden.json             │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│ 4. Reduce Model (Bisect)                                        │
│    polygraphy debug reduce --mode=bisect                        │
│    ✓ Doesn't need to mark all outputs in TensorRT               │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│ 5. Further Reduce (Linear)                                      │
│    polygraphy debug reduce --mode=linear                        │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│ 6. Find Layers Needing FP32                                     │
│    polygraphy debug precision --fp16                            │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│ 7. Apply Precision Constraints                                  │
│    polygraphy run --trt --fp16 --layer-precisions layer:float32 │
└─────────────────────────────────────────────────────────────────┘
```

## Expected Output

After running the debugging workflow, you'll get:

1. **Reduced model** (`final_reduced.onnx`) - Minimal subgraph that reproduces the NaN issue
2. **Layer list** - Specific layers causing the problem
3. **Precision requirements** - Which layers need FP32 to avoid NaN
4. **Sanity check results** - Whether the issue is TensorRT-specific or a model limitation

## Time Estimates

- **Automated script**: 15-30 minutes for typical models
- **Manual workflow**: 20-40 minutes
- **Bisect mode**: ~5-10 minutes (O(log N) iterations)
- **Linear mode**: ~30-60 minutes (O(N) iterations)
- **Debug precision**: ~10-20 minutes on reduced model

## Common Use Cases

### Use Case 1: Quick Diagnosis

**Goal**: Quickly find which layers are problematic

**Solution**: Use the automated script
```bash
./documents/debug_fp16_nan.sh -m model.onnx -d loader.py
```

### Use Case 2: Apply Fix to Production Model

**Goal**: Fix the NaN issue in your production model

**Steps**:
1. Run debugging workflow to identify problematic layers
2. Apply precision constraints:
   ```bash
   polygraphy run model.onnx --trt --fp16 \
       --layer-precisions layer1:float32 layer2:float32 \
       --precision-constraints obey
   ```

### Use Case 3: Report Bug to NVIDIA

**Goal**: Create minimal reproducible case for bug report

**Steps**:
1. Run debugging workflow to get reduced model
2. Share `final_reduced.onnx` and `layerwise_inputs.json`
3. Include output from `polygraphy inspect model final_reduced.onnx --show layers`

### Use Case 4: Determine if Model Needs Retraining

**Goal**: Check if the issue is inherent to FP16 precision

**Steps**:
1. Convert model to FP16: `polygraphy convert --fp-to-fp16`
2. Test with ONNX-Runtime: `polygraphy run --onnxrt --validate`
3. If ONNX-Runtime also fails, model needs retraining

## Troubleshooting

### Issue: "No failure found"

**Cause**: Check command isn't detecting the failure correctly

**Solution**: Use `--fail-regex "NaN Detected|Inf Detected"`

### Issue: Dynamic shape errors

**Cause**: Model has dynamic shapes that aren't frozen

**Solution**: Add `--override-input-shapes` to surgeon sanitize

### Issue: Reduced model doesn't reproduce the issue

**Cause**: Reduction changed the failure behavior

**Solution**: Use `--no-reduce-inputs` flag

### Issue: Script fails with "command not found"

**Cause**: Polygraphy not installed or not in PATH

**Solution**: Install Polygraphy:
```bash
pip install colored polygraphy --extra-index-url https://pypi.ngc.nvidia.com
```

## Additional Resources

### Polygraphy Documentation
- [Polygraphy GitHub](https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy)
- [Polygraphy Examples](../tools/Polygraphy/examples/)
- [Polygraphy How-To Guides](../tools/Polygraphy/how-to/)

### TensorRT Documentation
- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [Working with Reduced Precision](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#reduced-precision)
- [INT8 Calibration](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#working-with-int8)

### Related Examples
- [Debugging Accuracy Issues](../tools/Polygraphy/how-to/debug_accuracy.md)
- [Reducing Failing ONNX Models](../tools/Polygraphy/examples/cli/debug/02_reducing_failing_onnx_models/)
- [Adding Precision Constraints](../tools/Polygraphy/examples/cli/run/08_adding_precision_constraints/)
- [Checking NaN/Inf](../tools/Polygraphy/examples/cli/run/07_checking_nan_inf/)

## Contributing

If you find issues with this documentation or have suggestions for improvements:

1. Check existing issues: [TensorRT GitHub Issues](https://github.com/NVIDIA/TensorRT/issues)
2. Create a new issue with the label `Module:Polygraphy`
3. Provide details about your use case and any errors encountered

## License

This documentation is part of the TensorRT OSS project and is licensed under Apache 2.0.

## Support

For questions and support:
- [TensorRT Discussion Forums](https://devtalk.nvidia.com/default/board/304/tensorrt/)
- [NVIDIA Developer Zone](https://developer.nvidia.com/tensorrt)
- [TensorRT GitHub Issues](https://github.com/NVIDIA/TensorRT/issues)

---

**Last Updated**: November 2025  
**Applies to**: TensorRT 10.x, Polygraphy 0.49.x+
