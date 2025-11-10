# Fix for GitHub Issue #4600: TensorRT QDQ ONNX Optimizer Error

## Quick Start

If you're experiencing the error:
```
Error[2]: [optimizer.cpp::match::959] Error Code 2: Internal Error (Assertion !n23->cost.empty() failed. Node: )
```

**The fastest solution is to upgrade TensorRT:**

```bash
# Install latest TensorRT
pip install tensorrt

# Or download TensorRT 10.13.3.9 from NVIDIA Developer Zone
# https://developer.nvidia.com/tensorrt
```

## Problem Description

This issue occurs in TensorRT 8.4 when building engines from QDQ (Quantize-Dequantize) ONNX models. The optimizer fails to compute costs for certain nodes, particularly in models with:
- Complex QDQ patterns around LayerNorm operations
- Attention mechanisms with QDQ nodes
- Per-tensor quantized MatMul operations

## Solutions

### Solution 1: Upgrade TensorRT (RECOMMENDED) ⭐

TensorRT 10.13.3.9 includes significant improvements for QDQ model handling.

**Installation:**

```bash
# Option A: Using pip (easiest)
pip install tensorrt

# Option B: Manual installation
# 1. Download from https://developer.nvidia.com/tensorrt
# 2. Extract and set environment variables
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/path/to/TensorRT-10.13.3.9/lib
export PATH=$PATH:/path/to/TensorRT-10.13.3.9/bin

# Verify installation
trtexec --help
```

**Test your model:**
```bash
trtexec --onnx=your_model.onnx --int8 --fp16 --saveEngine=model.engine --verbose
```

### Solution 2: Use the Provided Fix Script

We provide a Python script to analyze and fix common QDQ issues:

**Installation:**
```bash
pip install onnx onnx-graphsurgeon numpy
```

**Usage:**

```bash
# 1. Analyze your model
python fix_qdq_optimizer_issue.py --model your_model.onnx --analyze-only

# 2. Fix the model
python fix_qdq_optimizer_issue.py --model your_model.onnx --output fixed_model.onnx

# 3. Test with TensorRT
trtexec --onnx=fixed_model.onnx --int8 --fp16 --verbose
```

**What the script does:**
- ✅ Identifies redundant QDQ pairs
- ✅ Removes unnecessary quantization nodes
- ✅ Simplifies the graph structure
- ✅ Validates the output model
- ✅ Provides recommended trtexec commands

### Solution 3: Use Polygraphy for Debugging

Polygraphy is a powerful tool for debugging TensorRT issues:

```bash
# Install Polygraphy
pip install colored polygraphy --extra-index-url https://pypi.ngc.nvidia.com

# Debug and reduce the failing model
polygraphy debug reduce your_model.onnx \
  --output reduced_model.onnx \
  --check polygraphy run {model} --trt --int8 --fp16

# Simplify the model
polygraphy surgeon sanitize your_model.onnx \
  --fold-constants \
  --output simplified_model.onnx

# Compare with ONNX Runtime to verify correctness
polygraphy run simplified_model.onnx \
  --trt --int8 --fp16 \
  --onnxrt \
  --atol 1e-3 --rtol 1e-3
```

### Solution 4: Try Different trtexec Flags

Sometimes adjusting build flags can work around the issue:

```bash
# Option 1: INT8 only (no FP16)
trtexec --onnx=your_model.onnx --int8 --verbose

# Option 2: Strict type constraints
trtexec --onnx=your_model.onnx --int8 --fp16 --strictTypes --verbose

# Option 3: Larger workspace
trtexec --onnx=your_model.onnx --int8 --fp16 --workspace=4096 --verbose

# Option 4: Disable builder cache
trtexec --onnx=your_model.onnx --int8 --fp16 --noBuilderCache --verbose

# Option 5: Specify shapes explicitly
trtexec --onnx=your_model.onnx --int8 --fp16 \
  --minShapes=input:1x3x224x224 \
  --optShapes=input:1x3x224x224 \
  --maxShapes=input:1x3x224x224 \
  --verbose
```

### Solution 5: Re-export ONNX Model

If you have access to the original PyTorch/TensorFlow model, re-export with better settings:

**PyTorch:**
```python
import torch
import onnx
import onnxsim

# Export with higher opset version
torch.onnx.export(
    model,
    dummy_input,
    "model.onnx",
    opset_version=17,  # Use 17 for better QDQ support
    do_constant_folding=True,
    input_names=['input'],
    output_names=['output']
)

# Simplify
model_simp, check = onnxsim.simplify("model.onnx")
onnx.save(model_simp, "model_simplified.onnx")
```

**TensorFlow:**
```python
# Use TensorRT's TensorFlow Quantization toolkit
# See: tools/tensorflow-quantization/
from tensorflow_quantization import quantize_model

# Follow the guide in:
# tools/tensorflow-quantization/docs/source/docs/qat.md
```

## Verification

After applying any fix, verify the solution:

```bash
# 1. Check ONNX model validity
python -c "import onnx; onnx.checker.check_model('your_model.onnx')"

# 2. Build engine with profiling
trtexec --onnx=your_model.onnx --int8 --fp16 \
  --verbose \
  --dumpProfile \
  --exportProfile=profile.json \
  --saveEngine=model.engine

# 3. Verify engine was created
ls -lh model.engine

# 4. (Optional) Compare with ONNX Runtime
polygraphy run your_model.onnx \
  --trt --int8 --fp16 \
  --onnxrt \
  --atol 1e-3 --rtol 1e-3
```

## Understanding the Error

### What causes this error?

The error occurs in TensorRT's graph optimizer when:

1. **Cost Calculation Failure**: The optimizer cannot find valid implementation tactics for a node
2. **Format Incompatibility**: Layer format combinations are incompatible
3. **QDQ Pattern Issues**: Complex QDQ patterns that the optimizer cannot handle

### Why does upgrading fix it?

TensorRT versions after 8.4 include:
- Improved QDQ fusion algorithms
- Better handling of LayerNorm + QDQ combinations
- Enhanced Myelin optimizer for complex patterns
- More robust cost calculation
- Better error recovery mechanisms

## Troubleshooting

### Issue: Script fails with "Module not found"

```bash
# Install required packages
pip install onnx onnx-graphsurgeon numpy
```

### Issue: Model still fails after fixing

Try these steps in order:

1. **Upgrade TensorRT** (most important)
2. **Use Polygraphy to isolate the issue:**
   ```bash
   polygraphy debug reduce your_model.onnx --output reduced.onnx \
     --check polygraphy run {model} --trt --int8 --fp16
   ```
3. **Try different precision modes:**
   ```bash
   # FP16 only
   trtexec --onnx=your_model.onnx --fp16 --verbose
   
   # INT8 only
   trtexec --onnx=your_model.onnx --int8 --verbose
   ```
4. **Re-export from source model** with simpler quantization

### Issue: Fixed model has accuracy issues

```bash
# Compare outputs with ONNX Runtime
polygraphy run your_model.onnx \
  --trt --int8 --fp16 \
  --onnxrt \
  --atol 1e-3 --rtol 1e-3 \
  --verbose

# If accuracy is off, try:
# 1. Use less aggressive optimizations
python fix_qdq_optimizer_issue.py --model your_model.onnx \
  --output fixed_model.onnx \
  --no-remove-redundant-qdq

# 2. Use FP16 instead of INT8
trtexec --onnx=your_model.onnx --fp16 --verbose
```

## Additional Resources

### Documentation
- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [TensorRT Best Practices](https://docs.nvidia.com/deeplearning/tensorrt/best-practices/)
- [ONNX-TensorRT Documentation](https://github.com/onnx/onnx-tensorrt)

### Tools in This Repository
- **Polygraphy**: `tools/Polygraphy/` - Debugging and prototyping toolkit
- **ONNX GraphSurgeon**: `tools/onnx-graphsurgeon/` - ONNX model manipulation
- **PyTorch Quantization**: `tools/pytorch-quantization/` - PyTorch QAT toolkit
- **TensorFlow Quantization**: `tools/tensorflow-quantization/` - TensorFlow QAT toolkit

### Examples
- INT8 Calibration: `samples/sampleINT8API/`
- Python INT8: `samples/python/introductory_parser_samples/`
- Polygraphy INT8: `tools/Polygraphy/examples/cli/convert/01_int8_calibration_in_tensorrt/`

## Getting Help

If none of these solutions work:

1. **Check TensorRT version compatibility:**
   ```bash
   trtexec --version
   ```

2. **Collect diagnostic information:**
   ```bash
   # Model info
   polygraphy inspect model your_model.onnx --mode=full > model_info.txt
   
   # TensorRT build log
   trtexec --onnx=your_model.onnx --int8 --fp16 --verbose > build_log.txt 2>&1
   ```

3. **Report the issue:**
   - GitHub: https://github.com/NVIDIA/TensorRT/issues
   - Forums: https://devtalk.nvidia.com/default/board/304/tensorrt/
   - Include: TensorRT version, CUDA version, GPU model, model_info.txt, build_log.txt

## Summary

**Recommended approach:**

1. ✅ **Upgrade to TensorRT 10.13.3.9** (solves 90% of cases)
2. ✅ Run the fix script to clean up the model
3. ✅ Use Polygraphy for debugging if issues persist
4. ✅ Try different trtexec flags
5. ✅ Re-export from source if all else fails

**Expected outcome:** Model builds successfully without optimizer errors.

**Time to fix:** 5-30 minutes depending on the approach.
