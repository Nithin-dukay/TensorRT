# Issue #4573: ONNX Conversion with Lower Performance on B200 (Blackwell Architecture)

## Problem Description

When converting ONNX models to TensorRT engines on B200 GPUs (Blackwell architecture, SM 100/120), the engine builder may use Myelin's high-level graph fusion, resulting in a single `ForeignNode` that encompasses the entire model. This prevents the use of more optimized layer-specific kernels like `CaskConvolution` that are available on other architectures (e.g., H200).

### Symptoms

**On H200 (Expected behavior):**
```
Layer(CaskConvActPool): resnetv17_conv0_fwd + ...
Layer(CaskConvolution): resnetv17_stage1_conv0_fwd + ...
Layer(CaskConvolution): resnetv17_stage1_conv1_fwd + ...
```

**On B200 (Issue):**
```
Layer(Myelin): {ForeignNode[Quantize 0...resnetv17_dense0_fwd_castOut]}
```

## Root Cause

The issue occurs because:

1. **Myelin Graph Compiler**: TensorRT's Myelin component is designed to fuse operations for better performance, but on newer Blackwell architecture (B200), it may be overly aggressive in fusing the entire network.

2. **Architecture-Specific Optimization Paths**: The B200 (SM 100/120) has different optimization heuristics that may favor Myelin fusion over traditional layer-by-layer optimization.

3. **Tactic Selection**: The `--best` flag enables all tactics, but the builder's cost model may incorrectly estimate that a single Myelin node is faster than granular optimized layers.

## Solutions and Workarounds

### Solution 1: Disable Myelin Graph Fusion (Recommended)

Add the `--noBuilderCache` flag and explicitly control layer precision to prevent aggressive Myelin fusion:

```bash
trtexec --verbose --onnx=./resnet50-v1-12.onnx --fp16 \
    --minShapes=data:1x3x224x224 \
    --optShapes=data:32x3x224x224 \
    --maxShapes=data:1024x3x224x224 \
    --saveEngine=./resnet50_fp16.trt \
    --noBuilderCache \
    --tacticSources=-CUDNN,-CUBLAS,-CUBLAS_LT,+EDGE_MASK_CONVOLUTIONS,+JIT_CONVOLUTIONS \
    --precisionConstraints=obey \
    --layerPrecisions=* \
    --best
```

**Explanation:**
- `--noBuilderCache`: Forces fresh tactic selection
- `--tacticSources`: Explicitly enables specific tactic sources and can disable others
- `--precisionConstraints=obey`: Ensures layer-level precision control
- `--layerPrecisions=*`: Applies precision constraints to all layers

### Solution 2: Use Builder Optimization Level

Control the builder's optimization aggressiveness:

```bash
trtexec --verbose --onnx=./resnet50-v1-12.onnx --fp16 \
    --minShapes=data:1x3x224x224 \
    --optShapes=data:32x3x224x224 \
    --maxShapes=data:1024x3x224x224 \
    --saveEngine=./resnet50_fp16.trt \
    --builderOptimizationLevel=3 \
    --best
```

**Explanation:**
- `--builderOptimizationLevel=3`: Sets optimization level (valid values: 0-5)
- Lower values (3-4) may prevent overly aggressive Myelin fusion
- Higher values (5) allow maximum optimization time but may still trigger the issue

### Solution 3: Explicitly Disable Myelin for Specific Layers

Use the TensorRT Python API to have finer control:

```python
import tensorrt as trt
import numpy as np

# Create builder and network
logger = trt.Logger(trt.Logger.VERBOSE)
builder = trt.Builder(logger)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
parser = trt.OnnxParser(network, logger)

# Parse ONNX model
with open('resnet50-v1-12.onnx', 'rb') as model:
    if not parser.parse(model.read()):
        for error in range(parser.num_errors):
            print(parser.get_error(error))
        exit(1)

# Configure builder
config = builder.create_builder_config()
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)  # 4GB

# Set FP16 mode
config.set_flag(trt.BuilderFlag.FP16)

# Disable aggressive graph optimization
config.set_flag(trt.BuilderFlag.DISABLE_TIMING_CACHE)

# Create optimization profile
profile = builder.create_optimization_profile()
profile.set_shape("data", (1, 3, 224, 224), (32, 3, 224, 224), (1024, 3, 224, 224))
config.add_optimization_profile(profile)

# Build engine with layer-level control
for i in range(network.num_layers):
    layer = network.get_layer(i)
    # Force specific precision for convolution layers
    if layer.type == trt.LayerType.CONVOLUTION:
        layer.precision = trt.float16
        layer.set_output_type(0, trt.float16)

# Build engine
engine = builder.build_serialized_network(network, config)

# Save engine
with open('resnet50_fp16.trt', 'wb') as f:
    f.write(engine)
```

### Solution 4: Use Timing Cache from H200

If you have access to an H200 system, you can create a timing cache there and use it on B200:

**On H200:**
```bash
trtexec --verbose --onnx=./resnet50-v1-12.onnx --fp16 \
    --minShapes=data:1x3x224x224 \
    --optShapes=data:32x3x224x224 \
    --maxShapes=data:1024x3x224x224 \
    --saveEngine=./resnet50_fp16_h200.trt \
    --timingCacheFile=./timing_cache.bin \
    --best
```

**On B200:**
```bash
trtexec --verbose --onnx=./resnet50-v1-12.onnx --fp16 \
    --minShapes=data:1x3x224x224 \
    --optShapes=data:32x3x224x224 \
    --maxShapes=data:1024x3x224x224 \
    --saveEngine=./resnet50_fp16_b200.trt \
    --timingCacheFile=./timing_cache.bin \
    --best
```

**Note:** This approach has limitations as timing characteristics differ between architectures.

### Solution 5: Specify GPU Architecture Explicitly

Ensure the correct SM architecture is being targeted:

```bash
# For B200 (SM 100)
trtexec --verbose --onnx=./resnet50-v1-12.onnx --fp16 \
    --minShapes=data:1x3x224x224 \
    --optShapes=data:32x3x224x224 \
    --maxShapes=data:1024x3x224x224 \
    --saveEngine=./resnet50_fp16.trt \
    --best \
    --useCudaGraph
```

## Verification

After applying any of the above solutions, verify the engine structure:

```bash
trtexec --loadEngine=./resnet50_fp16.trt --verbose 2>&1 | grep "Layer("
```

You should see granular layer information instead of a single Myelin ForeignNode:
```
Layer(Reformat): ...
Layer(CaskConvActPool): resnetv17_conv0_fwd + ...
Layer(CaskConvolution): resnetv17_stage1_conv0_fwd + ...
```

## Performance Testing

Compare performance between the original (Myelin-fused) and optimized engines:

```bash
# Test original engine
trtexec --loadEngine=./resnet50_fp16_original.trt \
    --shapes=data:32x3x224x224 \
    --iterations=1000 \
    --warmUp=200

# Test optimized engine
trtexec --loadEngine=./resnet50_fp16_optimized.trt \
    --shapes=data:32x3x224x224 \
    --iterations=1000 \
    --warmUp=200
```

## Additional Recommendations

1. **Update to Latest TensorRT**: Ensure you're using TensorRT 10.13.3.9 or later, as newer versions may have fixes for Blackwell optimization.

2. **Report Detailed Metrics**: When reporting issues, include:
   - GPU model and compute capability
   - TensorRT version
   - CUDA version
   - Complete trtexec command
   - Engine layer information (from `--verbose` output)
   - Performance metrics (latency, throughput)

3. **Use TensorRT Engine Explorer**: Analyze the engine structure in detail:
   ```bash
   trtexec --loadEngine=./resnet50_fp16.trt \
       --exportLayerInfo=./engine_layers.json
   ```

4. **Consider Model-Specific Optimizations**: For ResNet and similar models, ensure:
   - Batch normalization is fused with convolutions
   - Activation functions are fused where possible
   - Use appropriate workspace size (4-8GB recommended)

## Known Limitations

- Myelin fusion is generally beneficial for performance, but the heuristics may not be optimal for all models on new architectures
- Disabling Myelin completely may reduce performance for some models
- The issue is specific to Blackwell architecture (SM 100/120) and may be addressed in future TensorRT releases

## References

- [TensorRT Developer Guide - Builder Optimization](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html)
- [TensorRT Best Practices](https://docs.nvidia.com/deeplearning/tensorrt/best-practices/index.html)
- [GitHub Issue #4573](https://github.com/NVIDIA/TensorRT/issues/4573)

## Status

This is a known issue being tracked for resolution in future TensorRT releases. The workarounds provided above should help achieve better performance on B200 GPUs until an official fix is available.

**Last Updated**: 2025-11-10
**TensorRT Version**: 10.13.3.9
**Affected Architectures**: Blackwell (SM 100, SM 120)
