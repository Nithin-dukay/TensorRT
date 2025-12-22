# Solution for GitHub Issue #4658: ONNX to TensorRT Engine Failure with Quantized ConvTranspose

## Issue Summary

**Issue:** TensorRT 10.8.0 fails to convert ONNX models containing quantized `ConvTranspose` operations to TensorRT engines.

**Error Message:**
```
Error[10]: IBuilder::buildSerializedNetwork: Error Code 10: Internal Error 
(Could not find any implementation for node ... + QuantizeLinear + ConvTranspose.)
```

**Affected:**
- TensorRT 10.8.0
- ONNX models with quantized ConvTranspose layers
- Models exported from PyTorch with quantization-aware training (QAT)

## Root Cause

The TensorRT ONNX parser in version 10.8.0 cannot find valid kernel implementations for the fused operation pattern:
```
Weight → QuantizeLinear → ConvTranspose
```

All available tactics fail internal volume assertions (`vol == 1` and `vol == GK`), resulting in no valid implementation being found.

## Solution Overview

We provide a complete solution consisting of:

1. **Analysis Document** (`ISSUE_4658_ANALYSIS.md`) - Technical deep-dive
2. **Workaround Scripts** - Two Python scripts to fix affected models
3. **Testing Tool** (`test_fixed_model.py`) - Verify the fix
4. **Documentation** (`ISSUE_4658_WORKAROUND.md`) - User guide

## Quick Start

### Step 1: Install Dependencies

```bash
# Minimum requirements
pip install onnx

# Recommended (for advanced script)
pip install onnx onnx-graphsurgeon

# Optional (for testing)
pip install onnxruntime
```

### Step 2: Fix Your Model

Choose one of the two provided scripts:

**Option A: Basic Script (Pure ONNX)**
```bash
python fix_quantized_convtranspose.py input_model.onnx output_model.onnx
```

**Option B: Advanced Script (ONNX GraphSurgeon) - Recommended**
```bash
python fix_quantized_convtranspose_gs.py input_model.onnx output_model.onnx
```

### Step 3: Verify the Fix

```bash
python test_fixed_model.py output_model.onnx --compare input_model.onnx
```

### Step 4: Build TensorRT Engine

```bash
# FP16 precision (recommended)
trtexec --onnx=output_model.onnx --saveEngine=model.engine --fp16

# Or FP32 precision
trtexec --onnx=output_model.onnx --saveEngine=model.engine
```

## Detailed Solution

### What the Fix Does

The solution removes `QuantizeLinear` nodes that precede `ConvTranspose` operations in the ONNX graph. This allows TensorRT to use standard FP32/FP16 implementations for ConvTranspose while maintaining quantization for other layers.

**Before Fix:**
```
Input → Conv2d (INT8) → ... → QuantizeLinear → ConvTranspose → Output
                                      ↑
                                   FAILS HERE
```

**After Fix:**
```
Input → Conv2d (INT8) → ... → ConvTranspose (FP16/FP32) → Output
                                      ↑
                                   WORKS!
```

### Script Comparison

| Feature | Basic Script | Advanced Script (GS) |
|---------|-------------|---------------------|
| Dependencies | onnx only | onnx + onnx-graphsurgeon |
| Graph Manipulation | Manual | GraphSurgeon API |
| Pattern Detection | Basic | Advanced |
| Robustness | Good | Excellent |
| Performance | Fast | Fast |
| Recommended | For simple cases | For all cases |

### Files Provided

1. **`fix_quantized_convtranspose.py`**
   - Basic ONNX manipulation
   - Minimal dependencies
   - Good for simple models

2. **`fix_quantized_convtranspose_gs.py`**
   - Uses ONNX GraphSurgeon
   - More robust graph manipulation
   - Better error handling
   - **Recommended for most users**

3. **`test_fixed_model.py`**
   - Validates fixed models
   - Compares before/after
   - Tests inference with ONNX Runtime
   - Provides recommendations

4. **`ISSUE_4658_ANALYSIS.md`**
   - Technical analysis
   - Root cause explanation
   - Detailed error breakdown

5. **`ISSUE_4658_WORKAROUND.md`**
   - Complete user guide
   - Multiple workaround options
   - Troubleshooting tips

## Usage Examples

### Example 1: Basic Usage

```bash
# Fix the model
python fix_quantized_convtranspose_gs.py model.onnx model_fixed.onnx

# Verify the fix
python test_fixed_model.py model_fixed.onnx

# Build TensorRT engine
trtexec --onnx=model_fixed.onnx --saveEngine=model.engine --fp16
```

### Example 2: With Comparison

```bash
# Fix and compare
python fix_quantized_convtranspose_gs.py original.onnx fixed.onnx
python test_fixed_model.py fixed.onnx --compare original.onnx

# Build and test
trtexec --onnx=fixed.onnx --saveEngine=model.engine --fp16
trtexec --loadEngine=model.engine --iterations=100
```

### Example 3: Batch Processing

```bash
#!/bin/bash
# Fix multiple models
for model in models/*.onnx; do
    output="fixed/$(basename $model)"
    python fix_quantized_convtranspose_gs.py "$model" "$output"
    python test_fixed_model.py "$output"
done
```

## Impact Assessment

### What Changes
- ✅ ConvTranspose layers use FP16/FP32 instead of INT8
- ✅ All other quantized layers remain INT8
- ✅ Model structure preserved
- ✅ Input/output interfaces unchanged

### Performance Impact
- **Memory:** Slight increase (INT8 → FP16 for ConvTranspose weights)
- **Latency:** Minimal impact (ConvTranspose typically not bottleneck)
- **Throughput:** Negligible difference in most cases

### Accuracy Impact
- **Expected:** Minimal to no accuracy loss
- **Reason:** FP16 precision is typically sufficient for ConvTranspose
- **Recommendation:** Validate with your test dataset

## Verification Checklist

After applying the fix, verify:

- [ ] ONNX model loads without errors
- [ ] Model passes ONNX checker
- [ ] No QuantizeLinear nodes before ConvTranspose
- [ ] TensorRT engine builds successfully
- [ ] Engine runs inference without errors
- [ ] Output shapes match expectations
- [ ] Inference accuracy is acceptable
- [ ] Performance meets requirements

## Troubleshooting

### Problem: Script fails with "No module named 'onnx_graphsurgeon'"

**Solution:**
```bash
pip install onnx-graphsurgeon
```

### Problem: "Model validation failed"

**Solution:**
The model may still work. Try building the TensorRT engine:
```bash
trtexec --onnx=model_fixed.onnx --saveEngine=test.engine --verbose
```

### Problem: TensorRT build still fails

**Possible causes:**
1. Other unsupported operations in the model
2. TensorRT version incompatibility
3. CUDA/cuDNN version mismatch

**Debug steps:**
```bash
# Check TensorRT version
trtexec --version

# Build with verbose logging
trtexec --onnx=model.onnx --verbose --saveEngine=test.engine 2>&1 | tee build.log

# Check for other errors in the log
grep "Error" build.log
```

### Problem: Accuracy degradation

**Solutions:**
1. Use FP16 precision: `--fp16`
2. Enable TF32: Remove `--noTF32` flag
3. Use mixed precision: `--fp16 --int8` with calibration
4. Increase workspace size: `--workspace=4096`

## Alternative Solutions

### Solution 1: Modify PyTorch Export

Exclude ConvTranspose from quantization during export:

```python
import torch
from pytorch_quantization import nn as quant_nn

# Disable quantization for ConvTranspose layers
for name, module in model.named_modules():
    if isinstance(module, torch.nn.ConvTranspose2d):
        if hasattr(module, 'weight_quantizer'):
            module.weight_quantizer.disable()

# Export to ONNX
torch.onnx.export(model, dummy_input, "model.onnx", opset_version=17)
```

### Solution 2: Use TensorRT 10.9+

Check if newer versions have fixed this issue:

```bash
# Check current version
trtexec --version

# Update TensorRT (if available)
pip install --upgrade tensorrt
```

### Solution 3: Use FP16 Throughout

If INT8 quantization is not critical:

```bash
trtexec --onnx=original_model.onnx --saveEngine=model.engine --fp16
```

## Testing Recommendations

### Unit Testing

```python
import onnx
import onnxruntime as ort
import numpy as np

def test_model(model_path):
    # Load and validate
    model = onnx.load(model_path)
    onnx.checker.check_model(model)
    
    # Test inference
    session = ort.InferenceSession(model_path)
    input_name = session.get_inputs()[0].name
    input_shape = [1, 3, 224, 224]  # Adjust as needed
    
    dummy_input = np.random.randn(*input_shape).astype(np.float32)
    outputs = session.run(None, {input_name: dummy_input})
    
    print(f"✓ Test passed: {model_path}")
    return outputs

# Test both models
original_output = test_model("original.onnx")
fixed_output = test_model("fixed.onnx")

# Compare outputs (should be similar)
diff = np.abs(original_output[0] - fixed_output[0]).mean()
print(f"Mean absolute difference: {diff}")
```

### Integration Testing

```bash
# Build engine
trtexec --onnx=fixed.onnx --saveEngine=model.engine --fp16

# Benchmark
trtexec --loadEngine=model.engine --iterations=1000

# Profile
trtexec --loadEngine=model.engine --dumpProfile --exportProfile=profile.json
```

## Performance Optimization Tips

After applying the fix, optimize performance:

1. **Use FP16 precision:**
   ```bash
   trtexec --onnx=model.onnx --saveEngine=model.engine --fp16
   ```

2. **Increase workspace:**
   ```bash
   trtexec --onnx=model.onnx --saveEngine=model.engine --workspace=4096
   ```

3. **Enable timing cache:**
   ```bash
   trtexec --onnx=model.onnx --saveEngine=model.engine --timingCacheFile=timing.cache
   ```

4. **Optimize for specific batch size:**
   ```bash
   trtexec --onnx=model.onnx --saveEngine=model.engine --minShapes=input:1x3x224x224 --optShapes=input:8x3x224x224 --maxShapes=input:16x3x224x224
   ```

## Known Limitations

1. **ConvTranspose precision:** After the fix, ConvTranspose layers will use FP16/FP32 instead of INT8
2. **Model size:** Slight increase due to higher precision weights for ConvTranspose
3. **TensorRT version:** This workaround is specifically for TensorRT 10.8.0

## Future Improvements

This issue should be fixed in future TensorRT releases. The ONNX parser needs to:

1. Add proper support for quantized ConvTranspose operations
2. Implement fallback mechanisms when quantized tactics fail
3. Provide better error messages for unsupported patterns

## Contributing

If you encounter issues or have improvements:

1. Test with the provided scripts
2. Document your findings
3. Submit issues to [TensorRT GitHub](https://github.com/NVIDIA/TensorRT/issues)

## References

- **Issue:** [GitHub Issue #4658](https://github.com/NVIDIA/TensorRT/issues/4658)
- **TensorRT Docs:** https://docs.nvidia.com/deeplearning/tensorrt/
- **ONNX Docs:** https://onnx.ai/
- **ONNX GraphSurgeon:** https://github.com/NVIDIA/TensorRT/tree/main/tools/onnx-graphsurgeon

## License

These solution files are provided under the Apache 2.0 license, consistent with TensorRT OSS.

## Support

For additional help:

1. Check the troubleshooting section above
2. Review the detailed analysis in `ISSUE_4658_ANALYSIS.md`
3. Consult the user guide in `ISSUE_4658_WORKAROUND.md`
4. Report issues on the TensorRT GitHub repository

---

**Last Updated:** December 22, 2025
**TensorRT Version:** 10.8.0
**Status:** Workaround Available
