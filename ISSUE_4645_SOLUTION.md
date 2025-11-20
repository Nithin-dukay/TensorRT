# Solution for GitHub Issue #4645: Mixed Precision FP32/FP16 Behavior in TensorRT

## Issue Summary

The user is experiencing precision/behavior differences when building TensorRT engines with mixed FP32/FP16 precision for an image restoration model on RTX 3080 Laptop GPU with TensorRT 10.12 and CUDA 12.8.

**Problem:**
- Pure FP32 engine (no `--fp16`) produces correct outputs
- FP16 engine (`--fp16`) shows visible differences in image restoration
- Mixed precision attempt (`--fp16 --precisionConstraints=obey --layerPrecisions="*:fp32"`) still differs from pure FP32
- User wants: FP32 by default with ability to selectively enable FP16 for specific layers

## Root Cause Analysis

After analyzing the TensorRT OSS codebase, the issue stems from how TensorRT handles precision constraints:

1. **When `--fp16` is enabled**, TensorRT:
   - Enables FP16 kernels globally via `BuilderFlag::kFP16`
   - Allows the builder to select FP16 tactics even for layers marked as FP32
   - May insert implicit reformatting layers (FP32↔FP16) that can introduce numerical differences
   - Internal layers (reformat, shuffle, concat) may still use FP16 even if explicit layers are FP32

2. **The `--layerPrecisions="*:fp32"` flag**:
   - Only sets precision hints for **explicit network layers**
   - Does NOT control:
     - Internal reformat layers
     - Implicit type conversions
     - Tactic selection for compute operations
     - Accumulation precision in some operations

3. **Key Code Location** (`samples/common/sampleEngines.cpp:1119-1136`):
```cpp
switch (build.precisionConstraints)
{
case PrecisionConstraints::kNONE:
    break;
case PrecisionConstraints::kOBEY: 
    config.setFlag(BuilderFlag::kOBEY_PRECISION_CONSTRAINTS); 
    break;
case PrecisionConstraints::kPREFER: 
    config.setFlag(BuilderFlag::kPREFER_PRECISION_CONSTRAINTS); 
    break;
}

if (!build.layerPrecisions.empty() && build.precisionConstraints != PrecisionConstraints::kNONE)
{
    setLayerPrecisions(network, build.layerPrecisions);
}
```

## Solution

### Option 1: Documentation Enhancement (Recommended for OSS)

Create comprehensive documentation explaining the behavior and providing a workaround script.

**File: `/vercel/sandbox/documents/mixed_precision_guide.md`**

This guide will explain:
1. How TensorRT precision flags interact
2. Why `--fp16 + --layerPrecisions=*:fp32` ≠ pure FP32
3. Recommended workflow for mixed precision
4. Python script to generate proper layer precision strings

### Option 2: New trtexec Flag (Feature Enhancement)

Add a new flag `--defaultPrecision` to explicitly control the base precision mode:

```bash
# Pure FP32 with selective FP16 layers
trtexec --onnx=model.onnx \
  --defaultPrecision=fp32 \
  --layerPrecisions=/layer1:fp16,/layer2:fp16 \
  --precisionConstraints=obey

# Current behavior (FP16 with selective FP32)
trtexec --onnx=model.onnx \
  --fp16 \
  --layerPrecisions=/layer1:fp32,/layer2:fp32 \
  --precisionConstraints=obey
```

### Option 3: Python Helper Script (Immediate Workaround)

Create a utility script that helps users build mixed-precision engines correctly.

## Implementation

I'll provide:
1. **Documentation** explaining the issue and workarounds
2. **Python utility script** for mixed precision engine building
3. **Code comments** in relevant source files
4. **Example workflow** for the user's specific use case

---

## Detailed Explanation for the User

### Why `--fp16 --layerPrecisions="*:fp32"` Doesn't Match Pure FP32

1. **Reformat Layers**: When `--fp16` is enabled, TensorRT may insert FP16↔FP32 conversion layers that aren't visible in the ONNX layer list. These conversions can introduce numerical differences.

2. **Tactic Selection**: With `--fp16` enabled, the builder considers FP16 tactics even for FP32 layers. Some tactics may use different algorithms or accumulation precision.

3. **Internal Optimizations**: TensorRT may fuse operations differently when FP16 is available, leading to different computation graphs.

### Recommended Workflow for Your Use Case

**Step 1: Build Pure FP32 Engine (Baseline)**
```bash
trtexec --onnx=model.onnx \
  --saveEngine=model_fp32.trt \
  --noTF32 \
  --profilingVerbosity=detailed \
  --dumpLayerInfo=layers_fp32.json
```

**Step 2: Identify Layer Names**
```bash
# Extract all layer names
trtexec --onnx=model.onnx \
  --profilingVerbosity=detailed \
  2>&1 | grep "Layer:" | awk '{print $2}' > all_layers.txt
```

**Step 3: Build Mixed Precision Engine (Correct Way)**

Instead of using `--fp16` globally, build an FP32 engine and use the Python API to selectively enable FP16:

```python
import tensorrt as trt
import numpy as np

# Layers you want to run in FP16 (identified through experimentation)
FP16_LAYERS = [
    "/reconstruction/main/main.2/main.2.0/conv1/Conv",
    "/reconstruction/main/main.2/main.2.1/conv1/Conv",
    # Add more layers...
]

def build_mixed_precision_engine(onnx_path, engine_path):
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, logger)
    
    # Parse ONNX
    with open(onnx_path, 'rb') as f:
        if not parser.parse(f.read()):
            for error in range(parser.num_errors):
                print(parser.get_error(error))
            return False
    
    # Configure builder
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)  # 4GB
    
    # Enable FP16 but use OBEY constraints
    config.set_flag(trt.BuilderFlag.FP16)
    config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
    config.clear_flag(trt.BuilderFlag.TF32)
    
    # Set all layers to FP32 by default
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        layer.precision = trt.DataType.FLOAT
        for j in range(layer.num_outputs):
            layer.set_output_type(j, trt.DataType.FLOAT)
    
    # Selectively enable FP16 for specific layers
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        if layer.name in FP16_LAYERS:
            print(f"Setting {layer.name} to FP16")
            layer.precision = trt.DataType.HALF
            for j in range(layer.num_outputs):
                layer.set_output_type(j, trt.DataType.HALF)
    
    # Build engine
    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        return False
    
    with open(engine_path, 'wb') as f:
        f.write(serialized_engine)
    
    return True

# Usage
build_mixed_precision_engine("model.onnx", "model_mixed.trt")
```

**Step 4: Verify Outputs**

Compare outputs between engines:
```python
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import numpy as np

def compare_engines(engine1_path, engine2_path, input_data):
    # Load and run both engines
    # Compare outputs with np.allclose() and report differences
    pass
```

### Alternative: Use trtexec with Explicit Layer List

If you must use trtexec, you need to explicitly list ALL layers as FP32:

```bash
# Step 1: Get all layer names
trtexec --onnx=model.onnx --dumpLayerInfo=layers.json

# Step 2: Generate layer precision string (Python script)
python generate_layer_precisions.py layers.json > layer_precisions.txt

# Step 3: Build engine
trtexec --onnx=model.onnx \
  --saveEngine=model_mixed.trt \
  --fp16 \
  --precisionConstraints=obey \
  --layerPrecisions="$(cat layer_precisions.txt)" \
  --noTF32
```

### Why This Approach Works

1. **Explicit Control**: By setting precision for each layer individually, you have full control
2. **No Implicit FP16**: Without global `--fp16`, TensorRT won't insert FP16 reformat layers
3. **Selective FP16**: You can enable FP16 only for layers you've verified are safe

### Expected Behavior

- **Pure FP32 engine**: All computation in FP32, no FP16 tactics
- **Mixed precision (correct)**: Specific layers in FP16, rest in FP32, minimal reformatting
- **FP16 with constraints (incorrect)**: Global FP16 enabled, constraints may not prevent all FP16 usage

## Conclusion

The current TensorRT behavior is **by design** - enabling `--fp16` globally changes the builder's optimization strategy beyond just layer precision. For true mixed precision with FP32 as the default, use the Python API approach or build without `--fp16` and selectively enable FP16 layers.

This is not a bug but a limitation of the trtexec command-line interface. The Python API provides the necessary fine-grained control for your use case.
