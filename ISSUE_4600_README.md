# Fix for TensorRT Issue #4600: QDQ ONNX Optimizer Error

## Quick Summary

**Problem:** TensorRT 8.4 fails to build engines from QDQ (Quantize-Dequantize) ONNX models with error:
```
Error[2]: [optimizer.cpp::match::959] Error Code 2: Internal Error 
(Assertion !n23->cost.empty() failed. Node: )
```

**Solution:** Upgrade to TensorRT 8.5+ OR use the provided optimization script to fix your model.

---

## Table of Contents

1. [Understanding the Issue](#understanding-the-issue)
2. [Quick Fix (Recommended)](#quick-fix-recommended)
3. [Alternative Solutions](#alternative-solutions)
4. [Using the Fix Script](#using-the-fix-script)
5. [Testing Your Fixed Model](#testing-your-fixed-model)
6. [Troubleshooting](#troubleshooting)

---

## Understanding the Issue

### What Causes This Error?

TensorRT 8.4 has a known limitation in its graph optimizer when processing complex QDQ models. The error occurs when:

1. **LayerNorm operations** are surrounded by QDQ nodes
2. **Attention mechanisms** (QKV patterns) use per-tensor quantization
3. **Redundant QDQ pairs** confuse the optimizer's cost computation
4. **Complex fusion patterns** in quantized models

### Why Does It Happen?

The TensorRT optimizer tries to find the best kernel implementation for each operation by computing "costs" for different strategies. In TensorRT 8.4, certain QDQ patterns cause the optimizer to fail to compute these costs, resulting in the assertion failure.

---

## Quick Fix (Recommended)

### Option 1: Upgrade TensorRT (Best Solution)

**For NVIDIA Orin / Jetson Devices:**

```bash
# Check your current JetPack version
sudo apt-cache show nvidia-jetpack

# Upgrade to JetPack 5.1+ (includes TensorRT 8.5+)
sudo apt update
sudo apt upgrade nvidia-jetpack

# Verify TensorRT version
dpkg -l | grep TensorRT
```

**For x86_64 Systems:**

Download TensorRT 8.5+ or later from [NVIDIA Developer Zone](https://developer.nvidia.com/tensorrt)

### Option 2: Use the Optimization Script

If you cannot upgrade TensorRT immediately:

```bash
# Install dependencies
pip install onnx onnx-graphsurgeon numpy

# Run the fix script
python ISSUE_4600_FIX_SCRIPT.py \
  --input your_model.onnx \
  --output fixed_model.onnx \
  --report analysis_report.txt

# Test the fixed model
trtexec --onnx=fixed_model.onnx --int8 --fp16 --workspace=4096
```

---

## Alternative Solutions

### Solution A: Adjust trtexec Flags

Try different builder configurations:

```bash
# Increase workspace size
trtexec --onnx=model.onnx --int8 --fp16 --workspace=4096

# Use timing cache to avoid recomputation
trtexec --onnx=model.onnx --int8 --fp16 \
  --timingCacheFile=timing.cache \
  --workspace=4096

# Disable certain tactic sources
trtexec --onnx=model.onnx --int8 --fp16 \
  --tacticSources=-CUDNN \
  --workspace=4096

# Disable builder cache
trtexec --onnx=model.onnx --int8 --fp16 \
  --noBuilderCache \
  --workspace=4096

# Use explicit precision constraints
trtexec --onnx=model.onnx --int8 --fp16 \
  --precisionConstraints=obey \
  --workspace=4096
```

### Solution B: Simplify Your ONNX Model

Use ONNX GraphSurgeon to manually optimize:

```python
import onnx
import onnx_graphsurgeon as gs

# Load model
model = onnx.load("model.onnx")
graph = gs.import_onnx(model)

# Remove redundant QDQ pairs
graph.fold_constants()
graph.cleanup()

# Export
model = gs.export_onnx(graph)
onnx.save(model, "simplified_model.onnx")
```

### Solution C: Modify Quantization Strategy

If you control the quantization process:

1. **Use per-channel quantization** instead of per-tensor for weights
2. **Avoid quantizing LayerNorm** operations
3. **Use symmetric quantization** where possible
4. **Simplify attention patterns** before quantization

---

## Using the Fix Script

### Installation

```bash
# Install required packages
pip install onnx onnx-graphsurgeon numpy

# Make script executable (Linux/Mac)
chmod +x ISSUE_4600_FIX_SCRIPT.py
```

### Basic Usage

```bash
# Analyze and fix a model
python ISSUE_4600_FIX_SCRIPT.py \
  --input your_model.onnx \
  --output fixed_model.onnx
```

### Advanced Usage

```bash
# Analyze only (no modifications)
python ISSUE_4600_FIX_SCRIPT.py \
  --input your_model.onnx \
  --analyze-only

# Generate detailed report
python ISSUE_4600_FIX_SCRIPT.py \
  --input your_model.onnx \
  --output fixed_model.onnx \
  --report detailed_report.txt

# Verbose output
python ISSUE_4600_FIX_SCRIPT.py \
  --input your_model.onnx \
  --output fixed_model.onnx \
  --verbose
```

### What the Script Does

1. **Analyzes** your model for problematic QDQ patterns
2. **Removes** redundant QuantizeLinear->DequantizeLinear pairs
3. **Folds** constant operations
4. **Cleans up** unused nodes and tensors
5. **Optimizes** graph topology
6. **Generates** a detailed report of issues found

---

## Testing Your Fixed Model

### Step 1: Validate ONNX Model

```bash
# Check model validity
python -c "import onnx; onnx.checker.check_model('fixed_model.onnx')"
```

### Step 2: Test with TensorRT

```bash
# Build engine with verbose output
trtexec --onnx=fixed_model.onnx \
  --int8 \
  --fp16 \
  --workspace=4096 \
  --verbose \
  --dumpProfile \
  --exportProfile=profile.json
```

### Step 3: Compare Accuracy

```python
import onnxruntime as ort
import numpy as np

# Load ONNX model
session = ort.InferenceSession("fixed_model.onnx")

# Prepare dummy input
input_name = session.get_inputs()[0].name
input_shape = session.get_inputs()[0].shape
input_data = np.random.randn(*input_shape).astype(np.float32)

# Run inference
outputs = session.run(None, {input_name: input_data})

print("ONNX Runtime output shape:", outputs[0].shape)
print("Output sample:", outputs[0].flatten()[:10])
```

### Step 4: Profile Performance

```bash
# Run performance benchmark
trtexec --onnx=fixed_model.onnx \
  --int8 \
  --fp16 \
  --workspace=4096 \
  --iterations=100 \
  --avgRuns=10 \
  --dumpProfile
```

---

## Troubleshooting

### Issue: Script fails with "module not found"

**Solution:**
```bash
pip install --upgrade onnx onnx-graphsurgeon numpy
```

### Issue: Fixed model still fails in TensorRT

**Solutions:**

1. **Try different trtexec flags:**
   ```bash
   trtexec --onnx=fixed_model.onnx --int8 --fp16 \
     --workspace=8192 \
     --tacticSources=-CUDNN,-CUBLAS
   ```

2. **Check TensorRT version:**
   ```bash
   dpkg -l | grep TensorRT
   # Should be 8.5.0 or later
   ```

3. **Simplify model further:**
   - Remove INT8 quantization: `trtexec --onnx=fixed_model.onnx --fp16`
   - Test with FP32: `trtexec --onnx=fixed_model.onnx`

### Issue: Accuracy degradation after optimization

**Solutions:**

1. **Compare outputs:**
   ```python
   # Compare original vs fixed model outputs
   import onnxruntime as ort
   import numpy as np
   
   sess1 = ort.InferenceSession("original_model.onnx")
   sess2 = ort.InferenceSession("fixed_model.onnx")
   
   input_data = np.random.randn(1, 3, 224, 224).astype(np.float32)
   
   out1 = sess1.run(None, {sess1.get_inputs()[0].name: input_data})
   out2 = sess2.run(None, {sess2.get_inputs()[0].name: input_data})
   
   print("Max difference:", np.max(np.abs(out1[0] - out2[0])))
   ```

2. **Use --analyze-only flag** to see what would be changed without modifying the model

### Issue: Out of memory during engine build

**Solutions:**

```bash
# Reduce workspace size
trtexec --onnx=fixed_model.onnx --int8 --fp16 --workspace=2048

# Use builder optimization level
trtexec --onnx=fixed_model.onnx --int8 --fp16 \
  --builderOptimizationLevel=3

# Enable weight streaming (TensorRT 10+)
trtexec --onnx=fixed_model.onnx --int8 --fp16 \
  --weightStreamingBudget=50%
```

---

## Additional Resources

### TensorRT Documentation

- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [TensorRT Release Notes](https://docs.nvidia.com/deeplearning/tensorrt/release-notes/)
- [TensorRT Best Practices](https://docs.nvidia.com/deeplearning/tensorrt/best-practices/)

### Related Tools

- [ONNX GraphSurgeon](https://github.com/NVIDIA/TensorRT/tree/main/tools/onnx-graphsurgeon)
- [Polygraphy](https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy)
- [TensorRT Model Optimizer](https://github.com/NVIDIA/TensorRT-Model-Optimizer)

### Community Support

- [TensorRT Discussion Forums](https://forums.developer.nvidia.com/c/ai/tensorrt/)
- [TensorRT GitHub Issues](https://github.com/NVIDIA/TensorRT/issues)

---

## Summary

**Best Solution:** Upgrade to TensorRT 8.5 or later

**Quick Workaround:** Use the provided `ISSUE_4600_FIX_SCRIPT.py` to optimize your model

**If All Else Fails:** Try different trtexec flags or simplify your quantization strategy

---

## Version Compatibility

| TensorRT Version | QDQ Support | Recommendation |
|-----------------|-------------|----------------|
| 8.4.x | Limited | ⚠️ Known issues - upgrade recommended |
| 8.5.x | Good | ✅ Minimum recommended version |
| 8.6.x | Better | ✅ Improved QDQ handling |
| 10.x | Excellent | ✅ Best support for QDQ models |

---

## Need Help?

If you continue to experience issues:

1. **Check the analysis report** generated by the script
2. **Review TensorRT logs** with `--verbose` flag
3. **Post on NVIDIA forums** with:
   - TensorRT version
   - CUDA version
   - Model architecture
   - Complete error log
   - Output from the fix script

---

**Last Updated:** 2025-11-10  
**TensorRT OSS Version:** 10.13.3.9
