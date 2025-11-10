# Issue #4600 Analysis: TensorRT 8.4 QDQ ONNX Optimizer Error

## Problem Summary

**Error**: `Error[2]: [optimizer.cpp::match::959] Error Code 2: Internal Error (Assertion !n23->cost.empty() failed. Node: )`

**Environment**:
- TensorRT Version: 8.4
- GPU: NVIDIA Orin
- CUDA Version: 11.4
- Model Type: QDQ (Quantize-Dequantize) ONNX model with INT8 quantization

## Root Cause Analysis

This is an internal TensorRT optimizer error that occurs during the engine building phase when processing QDQ ONNX models. The error indicates that during graph optimization, a node (referred to as `n23` in the error) failed to have any valid execution cost computed. This typically happens when:

1. **QDQ Node Fusion Issues**: The optimizer cannot properly fuse or optimize QDQ node patterns
2. **Unsupported Layer Combinations**: Certain layer combinations with QDQ nodes are not properly handled
3. **Plugin Compatibility**: Custom plugins (like LayerNorm, QKV) may not be compatible with QDQ quantization
4. **Optimization Profile Conflicts**: The optimizer cannot find a valid tactic for certain operations

## Known Issues in TensorRT 8.4

Based on the TensorRT OSS changelog and known issues:

1. TensorRT 8.4 had several QDQ-related bugs that were fixed in later versions
2. The error occurs specifically with complex models using:
   - LayerNorm operations with QDQ
   - Multi-head attention with QDQ
   - Certain plugin combinations

## Solutions and Workarounds

### Solution 1: Upgrade to TensorRT 8.5+ (Recommended)

The most reliable solution is to upgrade to TensorRT 8.5 or later, which includes:
- Improved QDQ node handling
- Better optimizer stability
- Fixed assertion failures in the optimizer

**Steps**:
```bash
# Download and install TensorRT 8.5+ or later
# For Jetson Orin, use JetPack 5.1+ which includes TensorRT 8.5+
```

### Solution 2: Simplify QDQ Model

Modify the ONNX model to reduce complexity:

**Steps**:
1. Remove unnecessary QDQ nodes
2. Simplify quantization patterns
3. Use per-tensor quantization instead of per-channel where possible

```python
import onnx
from onnx import helper, numpy_helper
import onnx_graphsurgeon as gs

# Load the model
model = onnx.load("your_model.onnx")
graph = gs.import_onnx(model)

# Remove redundant QDQ pairs
def remove_redundant_qdq(graph):
    """Remove back-to-back Q->DQ pairs that don't change scale/zero_point"""
    removed = 0
    for node in graph.nodes:
        if node.op == "DequantizeLinear":
            # Check if input comes from QuantizeLinear with same params
            if len(node.inputs) > 0 and node.inputs[0].op == "QuantizeLinear":
                q_node = node.inputs[0]
                # If scale and zero_point match, bypass the Q->DQ pair
                if (len(node.inputs) >= 2 and len(q_node.inputs) >= 2 and
                    node.inputs[1] == q_node.inputs[1]):  # Same scale
                    # Bypass the Q->DQ pair
                    node.outputs[0].inputs.clear()
                    for out_node in node.outputs[0].outputs:
                        out_node.inputs[node.outputs[0].inputs.index(node.outputs[0])] = q_node.inputs[0]
                    removed += 1
    
    graph.cleanup()
    return removed

removed = remove_redundant_qdq(graph)
print(f"Removed {removed} redundant QDQ pairs")

# Export cleaned model
onnx.save(gs.export_onnx(graph), "cleaned_model.onnx")
```

### Solution 3: Disable Specific Optimizations

Try building with different optimization flags:

```bash
# Disable certain builder optimizations
trtexec --onnx=your_model.onnx \
    --int8 \
    --fp16 \
    --verbose \
    --builderOptimizationLevel=3 \
    --tacticSources=-CUDNN,-CUBLAS \
    --saveEngine=output.engine
```

### Solution 4: Use Explicit Precision Mode

Force explicit precision handling:

```bash
trtexec --onnx=your_model.onnx \
    --int8 \
    --fp16 \
    --verbose \
    --precisionConstraints=obey \
    --layerPrecisions=* \
    --saveEngine=output.engine
```

### Solution 5: Modify Model Architecture

If the model uses custom plugins (LayerNorm, QKV attention), try:

1. **Replace custom plugins with native TensorRT layers**:
   - Use native `INormalizationLayer` instead of LayerNorm plugin
   - Use native attention mechanisms

2. **Simplify attention mechanisms**:
   - Break down complex multi-head attention into simpler operations
   - Avoid QDQ nodes around attention operations

### Solution 6: Use Alternative Quantization Approach

Instead of QDQ ONNX model, use TensorRT's native INT8 calibration:

```python
import tensorrt as trt

# Create builder with INT8 calibration instead of QDQ
builder = trt.Builder(logger)
config = builder.create_builder_config()
config.set_flag(trt.BuilderFlag.INT8)

# Use calibration instead of QDQ nodes
config.int8_calibrator = MyCalibrator()

# Build engine
engine = builder.build_engine(network, config)
```

### Solution 7: Increase Workspace Size

Sometimes the optimizer fails due to insufficient workspace:

```bash
trtexec --onnx=your_model.onnx \
    --int8 \
    --fp16 \
    --workspace=8192 \
    --verbose \
    --saveEngine=output.engine
```

### Solution 8: Use Timing Cache

Build with a timing cache to help the optimizer:

```bash
# First build (may fail but creates cache)
trtexec --onnx=your_model.onnx \
    --int8 \
    --fp16 \
    --saveTimingCache=timing.cache \
    --verbose

# Second build using cache
trtexec --onnx=your_model.onnx \
    --int8 \
    --fp16 \
    --loadTimingCache=timing.cache \
    --verbose \
    --saveEngine=output.engine
```

## Debugging Steps

1. **Enable verbose logging**:
```bash
trtexec --onnx=your_model.onnx --verbose --dumpProfile=true
```

2. **Check ONNX model validity**:
```python
import onnx
model = onnx.load("your_model.onnx")
onnx.checker.check_model(model)
```

3. **Simplify the model progressively**:
   - Remove layers one by one to identify the problematic layer
   - Use ONNX GraphSurgeon to isolate problematic subgraphs

4. **Check for unsupported operations**:
```python
import onnx
model = onnx.load("your_model.onnx")
for node in model.graph.node:
    print(f"Op: {node.op_type}, Name: {node.name}")
```

## Prevention

For future models:

1. **Use TensorRT 8.5+ or later** (current OSS version is 10.13.3.9)
2. **Test quantization incrementally** - quantize layer by layer
3. **Use TensorRT Model Optimizer** for quantization instead of manual QDQ insertion
4. **Validate model with Polygraphy** before building engines
5. **Keep QDQ patterns simple** - avoid complex nested quantization

## Additional Resources

- [TensorRT Developer Guide - INT8 Quantization](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#working-with-int8)
- [TensorRT Model Optimizer](https://github.com/NVIDIA/TensorRT-Model-Optimizer)
- [ONNX GraphSurgeon](https://github.com/NVIDIA/TensorRT/tree/main/tools/onnx-graphsurgeon)
- [Polygraphy](https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy)

## Conclusion

This issue is a known limitation in TensorRT 8.4 with QDQ models. The recommended solution is to upgrade to TensorRT 8.5+ or use the workarounds provided above. If upgrading is not possible, simplifying the QDQ model structure or using native TensorRT INT8 calibration are the best alternatives.
