# GitHub Issue #4600 Analysis: TensorRT 8.4 QDQ ONNX Optimizer Error

## Issue Summary

**Error Message:**
```
Error[2]: [optimizer.cpp::match::959] Error Code 2: Internal Error (Assertion !n23->cost.empty() failed. Node: )
Error[2]: [builder.cpp::buildSerializedNetwork::619] Error Code 2: Internal Error (Assertion engine != nullptr failed. )
```

**Environment:**
- TensorRT Version: 8.4
- NVIDIA GPU: Orin
- CUDA Version: 11.4
- Model Type: QDQ (Quantize-Dequantize) ONNX model with INT8 quantization

**Command:**
```bash
./trtexec --onnx=sim_online_calib256_int8_percent_matmul_pertensor_with_blacklist__stage2_qdq_rep_ln_rep_qkv.onnx \
  --dumpProfile=true --verbose=true --int8 --fp16
```

## Root Cause Analysis

### 1. **Optimizer Cost Calculation Failure**

The error `Assertion !n23->cost.empty() failed` indicates that during the graph optimization phase, TensorRT's optimizer failed to compute valid costs for a particular node (n23). This typically happens when:

- The optimizer cannot find any valid implementation/tactic for a specific layer or subgraph
- Format combinations between layers are incompatible
- QDQ (QuantizeLinear/DequantizeLinear) node placement causes optimization conflicts

### 2. **TensorRT 8.4 Limitations**

TensorRT 8.4 is an older version (released in 2022) with known limitations in QDQ model handling:

- Less mature QDQ fusion and optimization
- Limited support for complex QDQ patterns
- Potential issues with LayerNorm + QDQ combinations (as suggested by the model name containing "rep_ln_rep_qkv")
- Myelin optimizer may fail on certain QDQ patterns

### 3. **Model-Specific Issues**

The model name suggests several potential problem areas:
- `rep_ln`: Replaced LayerNorm operations
- `rep_qkv`: Replaced Query-Key-Value operations
- Complex QDQ patterns around attention mechanisms
- Per-tensor quantization for MatMul operations

## Solutions and Workarounds

### Solution 1: Upgrade to Latest TensorRT Version (RECOMMENDED)

**Current Version: TensorRT 10.13.3.9**

The latest TensorRT versions include significant improvements for QDQ model handling:

#### Key Improvements in Recent Versions:

**TensorRT 10.10.0 (April 2025):**
- UINT8 constants properly imported for `QuantizeLinear` & `DequantizeLinear` nodes
- Plugin fallback importer improvements

**TensorRT 10.8.0 (January 2025):**
- Added support for `FLOAT4E2M1` types for quantized networks
- Improved dynamic axes support

**TensorRT 10.7.0 (December 2024):**
- Better mixed-precision `BatchNormalization` support
- Dynamic axes support for `Squeeze` and `Unsqueeze`

**TensorRT 8.6+ (2023):**
- Significant QDQ optimization improvements
- Better handling of LayerNorm with QDQ nodes
- Improved Myelin optimizer for complex patterns

#### Migration Steps:

1. **Install Latest TensorRT:**
```bash
# For Python users
pip install tensorrt

# Or download from NVIDIA Developer Zone
# TensorRT 10.13.3.9 for CUDA 12.9 or 13.0
wget https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/10.13.3/tars/TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-13.0.tar.gz
tar -xvzf TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-13.0.tar.gz
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/path/to/TensorRT-10.13.3.9/lib
```

2. **Update CUDA (if needed):**
```bash
# TensorRT 10.13.3.9 requires CUDA 12.9 or 13.0
# Check current CUDA version
nvcc --version

# Update if necessary from NVIDIA CUDA Toolkit downloads
```

3. **Rebuild the engine:**
```bash
trtexec --onnx=your_model.onnx --int8 --fp16 --saveEngine=model.engine --verbose
```

### Solution 2: Simplify QDQ Model Using Polygraphy

Use Polygraphy to debug and simplify the ONNX model:

```bash
# Install Polygraphy
pip install colored polygraphy --extra-index-url https://pypi.ngc.nvidia.com

# 1. Inspect the model to identify problematic nodes
polygraphy inspect model your_model.onnx --mode=full

# 2. Use debug reduce to isolate the failing subgraph
polygraphy debug reduce your_model.onnx \
  --output reduced_model.onnx \
  --check polygraphy run {model} \
    --trt --int8 --fp16

# 3. Try constant folding to simplify the graph
polygraphy surgeon sanitize your_model.onnx \
  --fold-constants \
  --output simplified_model.onnx

# 4. Test the simplified model
trtexec --onnx=simplified_model.onnx --int8 --fp16 --verbose
```

### Solution 3: Modify QDQ Patterns Using ONNX GraphSurgeon

Use ONNX GraphSurgeon to modify problematic QDQ patterns:

```python
import onnx
import onnx_graphsurgeon as gs
import numpy as np

# Load the model
graph = gs.import_onnx(onnx.load("your_model.onnx"))

# Option A: Remove specific QDQ pairs that might be causing issues
# Find and remove redundant QDQ nodes
for node in graph.nodes:
    if node.op == "DequantizeLinear":
        # Check if followed immediately by QuantizeLinear with same scale
        if len(node.outputs[0].outputs) == 1:
            next_node = node.outputs[0].outputs[0]
            if next_node.op == "QuantizeLinear":
                # Check if scales match
                if (node.inputs[1].values == next_node.inputs[1].values).all():
                    # Bypass this QDQ pair
                    node.outputs[0].outputs[0].inputs[0] = node.inputs[0]

# Option B: Convert per-tensor quantization to per-channel if needed
# (This depends on your specific model structure)

# Clean up and export
graph.cleanup()
onnx.save(gs.export_onnx(graph), "modified_model.onnx")
```

### Solution 4: Adjust trtexec Flags

Try different flag combinations to work around the optimizer issue:

```bash
# Option A: Disable FP16 (use INT8 only)
trtexec --onnx=your_model.onnx --int8 --verbose

# Option B: Use explicit precision constraints
trtexec --onnx=your_model.onnx --int8 --fp16 \
  --precisionConstraints=obey \
  --layerPrecisions=layer_name:int8 \
  --verbose

# Option C: Increase workspace size
trtexec --onnx=your_model.onnx --int8 --fp16 \
  --workspace=4096 \
  --verbose

# Option D: Disable specific optimizations
trtexec --onnx=your_model.onnx --int8 --fp16 \
  --noBuilderCache \
  --verbose

# Option E: Use strict types
trtexec --onnx=your_model.onnx --int8 --fp16 \
  --strictTypes \
  --verbose

# Option F: Specify optimization profile
trtexec --onnx=your_model.onnx --int8 --fp16 \
  --minShapes=input:1x3x224x224 \
  --optShapes=input:1x3x224x224 \
  --maxShapes=input:1x3x224x224 \
  --verbose
```

### Solution 5: Re-export ONNX Model with Better QDQ Placement

If you have access to the original PyTorch/TensorFlow model:

#### For PyTorch Models:

```python
import torch
from pytorch_quantization import nn as quant_nn
from pytorch_quantization import calib
from pytorch_quantization.tensor_quant import QuantDescriptor

# Use TensorRT's pytorch-quantization toolkit
# Available at: tools/pytorch-quantization/

# 1. Calibrate with better settings
def calibrate_model(model, data_loader):
    with torch.no_grad():
        for batch in data_loader:
            model(batch)

# 2. Export with explicit opset
torch.onnx.export(
    model,
    dummy_input,
    "model_qdq.onnx",
    opset_version=13,  # or 17 for better QDQ support
    do_constant_folding=True,
    input_names=['input'],
    output_names=['output'],
    dynamic_axes={'input': {0: 'batch'}, 'output': {0: 'batch'}}
)

# 3. Simplify the exported model
import onnxsim
model_simp, check = onnxsim.simplify("model_qdq.onnx")
onnx.save(model_simp, "model_qdq_simplified.onnx")
```

#### For TensorFlow Models:

```python
# Use TensorFlow Quantization toolkit
# Available at: tools/tensorflow-quantization/

from tensorflow_quantization import quantize_model
from tensorflow_quantization.utils import CreateAssetsFolders

# Export with proper QDQ node placement
# See: tools/tensorflow-quantization/docs/source/docs/qat.md
```

### Solution 6: Use Alternative Quantization Approach

If the QDQ model continues to fail, consider alternative quantization methods:

```bash
# Option A: Use TensorRT's built-in INT8 calibration (PTQ)
# Instead of pre-quantized QDQ model

# 1. Export FP32 ONNX model
# 2. Use TensorRT's calibration

trtexec --onnx=model_fp32.onnx \
  --int8 \
  --calib=entropy \
  --calibrationData=calibration_data.cache \
  --verbose

# Option B: Use Polygraphy for calibration
polygraphy convert your_model.onnx \
  --int8 \
  --calibration-cache=calibration.cache \
  --data-loader-script=data_loader.py \
  -o model.engine
```

## Verification Steps

After applying any solution, verify the fix:

```bash
# 1. Check ONNX model validity
polygraphy inspect model your_model.onnx --validate

# 2. Test with verbose logging
trtexec --onnx=your_model.onnx --int8 --fp16 \
  --verbose \
  --dumpProfile \
  --exportProfile=profile.json

# 3. Compare outputs with reference
polygraphy run your_model.onnx \
  --trt --int8 --fp16 \
  --onnxrt \
  --atol 1e-3 --rtol 1e-3

# 4. Inspect the built engine
polygraphy inspect model model.engine --mode=full
```

## Additional Resources

### Documentation:
- [TensorRT Developer Guide - INT8 Quantization](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#working-with-int8)
- [TensorRT Best Practices - Quantization](https://docs.nvidia.com/deeplearning/tensorrt/best-practices/index.html#quantization)
- [ONNX-TensorRT QDQ Support](https://github.com/onnx/onnx-tensorrt/blob/main/docs/operators.md)

### Tools:
- **Polygraphy**: `/vercel/sandbox/tools/Polygraphy/`
- **ONNX GraphSurgeon**: `/vercel/sandbox/tools/onnx-graphsurgeon/`
- **PyTorch Quantization**: `/vercel/sandbox/tools/pytorch-quantization/`
- **TensorFlow Quantization**: `/vercel/sandbox/tools/tensorflow-quantization/`

### Examples:
- INT8 Calibration: `/vercel/sandbox/samples/sampleINT8API/`
- Python INT8 Example: `/vercel/sandbox/samples/python/introductory_parser_samples/`
- Polygraphy INT8: `/vercel/sandbox/tools/Polygraphy/examples/cli/convert/01_int8_calibration_in_tensorrt/`

## Recommended Action Plan

**For immediate resolution:**

1. ✅ **Upgrade to TensorRT 10.13.3.9** (highest priority)
2. ✅ Update CUDA to 12.9 or 13.0
3. ✅ Use Polygraphy to debug and simplify the model
4. ✅ Try different trtexec flags
5. ✅ If still failing, re-export the ONNX model with better QDQ placement

**For long-term solution:**

1. Adopt TensorRT's quantization toolkits (pytorch-quantization or tensorflow-quantization)
2. Use Polygraphy for model validation in CI/CD pipeline
3. Keep TensorRT updated to benefit from ongoing QDQ improvements
4. Consider using TensorRT's native PTQ instead of explicit QDQ nodes for simpler models

## Expected Outcome

After upgrading to TensorRT 10.13.3.9 and following the recommended steps, the model should build successfully without the optimizer assertion error. The newer TensorRT versions have significantly improved QDQ handling and should resolve this issue.

If the issue persists even after upgrading, use Polygraphy's debug reduce feature to isolate the exact subgraph causing the problem and report it to NVIDIA with the reduced model for further investigation.
