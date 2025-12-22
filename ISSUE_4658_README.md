# TensorRT Issue #4658: Complete Solution Package

This directory contains a complete solution for TensorRT Issue #4658, which causes ONNX to TensorRT engine conversion failures when models contain quantized ConvTranspose operations.

## 📋 Issue Summary

**Problem:** TensorRT 10.8.0 fails to build engines from ONNX models with quantized ConvTranspose layers.

**Error:**
```
Error[10]: Could not find any implementation for node ... + QuantizeLinear + ConvTranspose
```

**Affected:** Models exported from PyTorch with quantization-aware training (QAT) that include ConvTranspose operations.

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install onnx onnx-graphsurgeon onnxruntime
```

### 2. Fix Your Model

```bash
python fix_quantized_convtranspose_gs.py your_model.onnx fixed_model.onnx
```

### 3. Verify the Fix

```bash
python test_fixed_model.py fixed_model.onnx --compare your_model.onnx
```

### 4. Build TensorRT Engine

```bash
trtexec --onnx=fixed_model.onnx --saveEngine=model.engine --fp16
```

## 📁 Files in This Solution

### Core Solution Files

| File | Purpose | When to Use |
|------|---------|-------------|
| `fix_quantized_convtranspose.py` | Basic fix script using pure ONNX | Simple models, minimal dependencies |
| `fix_quantized_convtranspose_gs.py` | **Advanced fix using GraphSurgeon** | **Recommended for all cases** |
| `test_fixed_model.py` | Verification and testing tool | After applying fix |

### Documentation Files

| File | Content | Audience |
|------|---------|----------|
| `ISSUE_4658_SOLUTION.md` | **Complete solution guide** | **Start here** |
| `ISSUE_4658_ANALYSIS.md` | Technical deep-dive | Developers, researchers |
| `ISSUE_4658_WORKAROUND.md` | Detailed user guide | End users |
| `ISSUE_4658_README.md` | This file | Everyone |

### Example Files

| File | Purpose |
|------|---------|
| `example_create_problematic_model.py` | Create demo model showing the issue |

## 🔧 Usage Guide

### Basic Workflow

```bash
# Step 1: Fix the model
python fix_quantized_convtranspose_gs.py input.onnx output.onnx

# Step 2: Verify
python test_fixed_model.py output.onnx

# Step 3: Build engine
trtexec --onnx=output.onnx --saveEngine=model.engine --fp16

# Step 4: Test inference
trtexec --loadEngine=model.engine --iterations=100
```

### Advanced Workflow

```bash
# Fix with comparison
python fix_quantized_convtranspose_gs.py original.onnx fixed.onnx
python test_fixed_model.py fixed.onnx --compare original.onnx

# Build with optimization
trtexec --onnx=fixed.onnx \
        --saveEngine=model.engine \
        --fp16 \
        --workspace=4096 \
        --timingCacheFile=timing.cache

# Profile performance
trtexec --loadEngine=model.engine \
        --iterations=1000 \
        --dumpProfile \
        --exportProfile=profile.json
```

## 📖 Detailed Documentation

### For Users

1. **Start here:** Read `ISSUE_4658_SOLUTION.md` for complete solution overview
2. **User guide:** See `ISSUE_4658_WORKAROUND.md` for detailed instructions
3. **Troubleshooting:** Check the troubleshooting sections in the documentation

### For Developers

1. **Technical analysis:** Read `ISSUE_4658_ANALYSIS.md` for root cause analysis
2. **Code review:** Examine the fix scripts to understand the implementation
3. **Testing:** Use `test_fixed_model.py` to verify your modifications

## 🎯 Which Script Should I Use?

### Use `fix_quantized_convtranspose_gs.py` (Recommended)

✅ **Best for:**
- Most users
- Complex models
- Production use
- Better error handling

**Pros:**
- More robust graph manipulation
- Better pattern detection
- Cleaner code
- Handles edge cases

**Cons:**
- Requires onnx-graphsurgeon

### Use `fix_quantized_convtranspose.py`

✅ **Best for:**
- Minimal dependencies
- Simple models
- Quick fixes
- Learning purposes

**Pros:**
- Only requires onnx
- Simpler code
- Faster for small models

**Cons:**
- Less robust
- May miss complex patterns

## 🧪 Testing Your Fix

### Quick Test

```bash
# Validate ONNX model
python test_fixed_model.py fixed_model.onnx

# Test with ONNX Runtime
python -c "
import onnxruntime as ort
import numpy as np
sess = ort.InferenceSession('fixed_model.onnx')
inp = sess.get_inputs()[0]
out = sess.run(None, {inp.name: np.random.randn(1,3,224,224).astype(np.float32)})
print('✓ Inference successful!')
"
```

### Comprehensive Test

```bash
# Compare models
python test_fixed_model.py fixed_model.onnx --compare original_model.onnx

# Build TensorRT engine
trtexec --onnx=fixed_model.onnx --saveEngine=test.engine --fp16 --verbose

# Benchmark
trtexec --loadEngine=test.engine --iterations=1000
```

## ❓ FAQ

### Q: Will this affect model accuracy?

**A:** Minimal impact expected. ConvTranspose layers will use FP16 instead of INT8, which typically has negligible accuracy impact. Always validate with your test dataset.

### Q: What about performance?

**A:** Negligible impact in most cases. ConvTranspose operations are typically not the bottleneck. The slight increase in precision (INT8 → FP16) has minimal latency impact.

### Q: Can I keep other layers quantized?

**A:** Yes! The fix only affects ConvTranspose layers. All other quantized layers remain INT8.

### Q: Does this work with TensorRT 10.9+?

**A:** This workaround is for TensorRT 10.8.0. Newer versions may have fixed the issue. Check the TensorRT release notes.

### Q: What if the fix doesn't work?

**A:** 
1. Check the troubleshooting section in `ISSUE_4658_WORKAROUND.md`
2. Verify your TensorRT version
3. Try building with verbose logging: `trtexec --verbose`
4. Report issues on the TensorRT GitHub

## 🐛 Troubleshooting

### Common Issues

**Issue:** "No module named 'onnx_graphsurgeon'"
```bash
pip install onnx-graphsurgeon
```

**Issue:** "Model validation failed"
```bash
# Try building anyway - it may still work
trtexec --onnx=fixed_model.onnx --saveEngine=test.engine --fp16
```

**Issue:** "No QuantizeLinear nodes found"
```bash
# Your model may not have the issue
# Try building with TensorRT directly
trtexec --onnx=your_model.onnx --saveEngine=test.engine
```

**Issue:** "TensorRT build still fails"
```bash
# Check for other issues
trtexec --onnx=fixed_model.onnx --verbose --saveEngine=test.engine 2>&1 | tee build.log
grep "Error" build.log
```

## 📊 Before vs After

### Before Fix
```
❌ TensorRT build fails
❌ Error: Could not find implementation
❌ Multiple tactic failures
❌ Cannot deploy model
```

### After Fix
```
✅ TensorRT build succeeds
✅ Engine runs inference
✅ Minimal accuracy impact
✅ Ready for deployment
```

## 🔍 Example

### Create a Demo Model

```bash
# Create a model that demonstrates the issue
python example_create_problematic_model.py

# This creates: problematic_model_with_quant.onnx
```

### Fix the Demo Model

```bash
# Apply the fix
python fix_quantized_convtranspose_gs.py \
    problematic_model_with_quant.onnx \
    fixed_demo_model.onnx

# Verify
python test_fixed_model.py fixed_demo_model.onnx

# Build
trtexec --onnx=fixed_demo_model.onnx --saveEngine=demo.engine --fp16
```

## 📈 Performance Tips

After fixing your model, optimize performance:

```bash
# Use FP16 precision
trtexec --onnx=model.onnx --saveEngine=model.engine --fp16

# Increase workspace
trtexec --onnx=model.onnx --saveEngine=model.engine --workspace=4096

# Use timing cache
trtexec --onnx=model.onnx --saveEngine=model.engine --timingCacheFile=cache.bin

# Optimize for batch size
trtexec --onnx=model.onnx --saveEngine=model.engine \
    --minShapes=input:1x3x224x224 \
    --optShapes=input:8x3x224x224 \
    --maxShapes=input:16x3x224x224
```

## 🤝 Contributing

Found an issue or have an improvement?

1. Test thoroughly with the provided scripts
2. Document your findings
3. Submit to [TensorRT GitHub Issues](https://github.com/NVIDIA/TensorRT/issues)

## 📚 Additional Resources

- [TensorRT Documentation](https://docs.nvidia.com/deeplearning/tensorrt/)
- [ONNX Documentation](https://onnx.ai/)
- [ONNX GraphSurgeon](https://github.com/NVIDIA/TensorRT/tree/main/tools/onnx-graphsurgeon)
- [PyTorch Quantization](https://github.com/NVIDIA/TensorRT/tree/main/tools/pytorch-quantization)

## 📝 License

These solution files are provided under the Apache 2.0 license, consistent with TensorRT OSS.

## 🆘 Support

Need help?

1. **Read the docs:** Start with `ISSUE_4658_SOLUTION.md`
2. **Check examples:** Run `example_create_problematic_model.py`
3. **Test your fix:** Use `test_fixed_model.py`
4. **Report issues:** [TensorRT GitHub](https://github.com/NVIDIA/TensorRT/issues/4658)

---

**Version:** 1.0  
**Date:** December 22, 2025  
**TensorRT Version:** 10.8.0  
**Status:** ✅ Solution Available

**Quick Links:**
- 📖 [Complete Solution](ISSUE_4658_SOLUTION.md)
- 🔧 [User Guide](ISSUE_4658_WORKAROUND.md)
- 🔬 [Technical Analysis](ISSUE_4658_ANALYSIS.md)
- 🐛 [GitHub Issue #4658](https://github.com/NVIDIA/TensorRT/issues/4658)
