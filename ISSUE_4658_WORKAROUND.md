# Workaround for Issue #4658: Quantized ConvTranspose TensorRT Build Failure

## Problem

TensorRT 10.8.0 fails to build engines from ONNX models containing quantized `ConvTranspose` operations with the following error:

```
Error[10]: Could not find any implementation for node ... + QuantizeLinear + ConvTranspose
```

Multiple tactics fail with assertions:
- `Assertion vol == 1 failed`
- `Assertion vol == GK failed`

## Quick Fix

We provide two Python scripts to fix affected ONNX models:

### Option 1: Basic Fix (Pure ONNX)
```bash
python fix_quantized_convtranspose.py input_model.onnx output_model.onnx
```

**Requirements:**
```bash
pip install onnx
```

### Option 2: Advanced Fix (ONNX GraphSurgeon)
```bash
python fix_quantized_convtranspose_gs.py input_model.onnx output_model.onnx
```

**Requirements:**
```bash
pip install onnx onnx-graphsurgeon
```

## What the Scripts Do

Both scripts:
1. Identify `ConvTranspose` nodes in the ONNX model
2. Find `QuantizeLinear` nodes that feed into these operations
3. Remove the quantization nodes and rewire the graph
4. Validate and save the fixed model

The result is a model where `ConvTranspose` layers use FP32/FP16 precision instead of INT8.

## Step-by-Step Guide

### Step 1: Fix Your ONNX Model

```bash
# Using the basic script
python fix_quantized_convtranspose.py DPUNet_second_argmax_12_quan.onnx DPUNet_fixed.onnx

# OR using the GraphSurgeon version (recommended)
python fix_quantized_convtranspose_gs.py DPUNet_second_argmax_12_quan.onnx DPUNet_fixed.onnx
```

### Step 2: Build TensorRT Engine

```bash
# FP32 precision
trtexec --onnx=DPUNet_fixed.onnx --saveEngine=fp32.engine

# FP16 precision (recommended for performance)
trtexec --onnx=DPUNet_fixed.onnx --saveEngine=fp16.engine --fp16

# Mixed precision (INT8 for other layers, FP16 for ConvTranspose)
trtexec --onnx=DPUNet_fixed.onnx --saveEngine=mixed.engine --int8 --fp16
```

### Step 3: Verify the Engine

```bash
# Run inference test
trtexec --loadEngine=fp16.engine --iterations=100
```

## Alternative Workarounds

### Workaround 1: Modify PyTorch Export

If you're exporting from PyTorch, exclude `ConvTranspose` layers from quantization:

```python
import torch
from pytorch_quantization import nn as quant_nn
from pytorch_quantization import quant_modules

# Initialize quantization
quant_modules.initialize()

# Your model definition here
model = YourModel()

# Disable quantization for ConvTranspose layers
for name, module in model.named_modules():
    if isinstance(module, (torch.nn.ConvTranspose2d, torch.nn.ConvTranspose3d)):
        # Disable quantization for this layer
        if hasattr(module, 'input_quantizer'):
            module.input_quantizer.disable()
        if hasattr(module, 'weight_quantizer'):
            module.weight_quantizer.disable()

# Export to ONNX
torch.onnx.export(
    model,
    dummy_input,
    "model.onnx",
    opset_version=17,
    input_names=['input'],
    output_names=['output'],
    dynamic_axes={'input': {0: 'batch'}, 'output': {0: 'batch'}}
)
```

### Workaround 2: Use FP16 Instead of INT8

If quantization is not critical for your use case:

```bash
trtexec --onnx=original_model.onnx --saveEngine=engine.trt --fp16 --noTF32
```

### Workaround 3: Update TensorRT

Check if newer TensorRT versions (10.9+) have fixed this issue:

```bash
# Check your TensorRT version
trtexec --version

# Update TensorRT if available
pip install --upgrade tensorrt
```

## Impact Analysis

### What Changes
- `ConvTranspose` layers will use FP32 or FP16 precision instead of INT8
- Quantization is preserved for all other layers

### Performance Impact
- Minimal: ConvTranspose operations are typically not the bottleneck
- Memory: Slight increase in model size (INT8 → FP16/FP32 for ConvTranspose weights)
- Latency: Negligible impact on most models

### Accuracy Impact
- Expected: Minimal to no accuracy loss
- FP16 precision is typically sufficient for ConvTranspose operations
- Recommend testing with your validation dataset

## Verification Checklist

After applying the fix:

- [ ] ONNX model loads without errors
- [ ] TensorRT engine builds successfully
- [ ] Engine runs inference without errors
- [ ] Output shapes match expected dimensions
- [ ] Inference accuracy is within acceptable range
- [ ] Performance meets requirements

## Testing the Fix

### Test Script

```python
import onnx
import onnxruntime as ort
import numpy as np

# Load fixed model
model = onnx.load("DPUNet_fixed.onnx")
onnx.checker.check_model(model)
print("✓ ONNX model is valid")

# Test with ONNX Runtime
session = ort.InferenceSession("DPUNet_fixed.onnx")

# Get input shape
input_name = session.get_inputs()[0].name
input_shape = session.get_inputs()[0].shape
print(f"Input: {input_name}, Shape: {input_shape}")

# Create dummy input
dummy_input = np.random.randn(*input_shape).astype(np.float32)

# Run inference
outputs = session.run(None, {input_name: dummy_input})
print(f"✓ Inference successful, output shape: {outputs[0].shape}")
```

## Troubleshooting

### Issue: "Model validation failed"
**Solution:** The model may still work. Try building the TensorRT engine anyway.

### Issue: "No QuantizeLinear nodes found"
**Solution:** Your model may not have the issue, or it's structured differently. Try building with TensorRT directly.

### Issue: "Accuracy degradation after fix"
**Solution:** 
1. Use FP16 precision: `--fp16`
2. Enable TF32: Remove `--noTF32` flag
3. Calibrate INT8 for non-ConvTranspose layers

### Issue: "Engine build still fails"
**Solution:**
1. Check TensorRT version: `trtexec --version`
2. Verify CUDA/cuDNN compatibility
3. Try with verbose logging: `trtexec --verbose --onnx=model.onnx`
4. Check for other unsupported operations

## Technical Details

### Root Cause
TensorRT 10.8.0's ONNX parser cannot find valid kernel implementations (tactics) for the fused operation pattern:
```
Weight → QuantizeLinear → ConvTranspose
```

The internal volume assertions fail for all available tactics, resulting in no valid implementation being found.

### Why This Fix Works
By removing the `QuantizeLinear` nodes before `ConvTranspose`, we:
1. Avoid the problematic fusion pattern
2. Allow TensorRT to use standard FP32/FP16 ConvTranspose implementations
3. Maintain quantization for other layers in the model

### Affected Operations
- `ConvTranspose` (ConvTranspose2d, ConvTranspose3d)
- When preceded by `QuantizeLinear` nodes
- In ONNX models with opset 13+

## Related Issues

- Similar issues with quantized operations in TensorRT 10.x
- ConvTranspose dynamic shape issues in earlier versions
- INT8 calibration issues with transpose operations

## Status

- **Affected Versions:** TensorRT 10.8.0 (confirmed)
- **Status:** Workaround available, fix pending in future TensorRT release
- **Tracking:** GitHub Issue #4658

## Support

If you encounter issues with this workaround:

1. Check the [TensorRT GitHub Issues](https://github.com/NVIDIA/TensorRT/issues)
2. Verify your environment matches the requirements
3. Test with the provided verification scripts
4. Report issues with detailed error logs

## Additional Resources

- [TensorRT Documentation](https://docs.nvidia.com/deeplearning/tensorrt/)
- [ONNX GraphSurgeon](https://github.com/NVIDIA/TensorRT/tree/main/tools/onnx-graphsurgeon)
- [TensorRT ONNX Parser](https://github.com/onnx/onnx-tensorrt)
- [PyTorch Quantization Toolkit](https://github.com/NVIDIA/TensorRT/tree/main/tools/pytorch-quantization)

## License

These workaround scripts are provided under the same license as TensorRT OSS (Apache 2.0).
