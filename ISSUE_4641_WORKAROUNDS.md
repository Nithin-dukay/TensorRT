# Issue #4641 Workarounds: Cask Convolution Dynamic Shape Failure

## Problem Description

TensorRT fails to build engines with dynamic shapes for Conv2d layers with specific configurations (kernel_size=4, stride=4, padding=0). The error message is:

```
Error[2]: [convBaseBuilder.cpp::...::createConvolution::259] 
Error Code 2: Internal Error (Assertion isOpConsistent(convolution.get()) failed. 
Cask convolution isConsistent check failed.)
```

## Workaround 1: Use Static Shapes (Recommended for Production)

Instead of using dynamic shapes, build separate engines for each input size you need:

### Python Example:
```python
import tensorrt as trt

def build_engine_for_size(onnx_path, height, width):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    
    # Parse ONNX
    with open(onnx_path, 'rb') as f:
        parser.parse(f.read())
    
    config = builder.create_builder_config()
    
    # Create profile with fixed size
    profile = builder.create_optimization_profile()
    profile.set_shape("left_image", (1, 3, height, width), (1, 3, height, width), (1, 3, height, width))
    profile.set_shape("right_image", (1, 3, height, width), (1, 3, height, width), (1, 3, height, width))
    config.add_optimization_profile(profile)
    
    # Build engine
    serialized_engine = builder.build_serialized_network(network, config)
    return serialized_engine

# Build engines for different sizes
engine_320 = build_engine_for_size("model.onnx", 320, 320)
engine_256 = build_engine_for_size("model.onnx", 256, 320)
engine_480 = build_engine_for_size("model.onnx", 480, 640)
```

### trtexec Example:
```bash
# Build separate engines for each size
trtexec --onnx=model.onnx \
        --shapes=left_image:1x3x320x320,right_image:1x3x320x320 \
        --saveEngine=engine_320x320.trt

trtexec --onnx=model.onnx \
        --shapes=left_image:1x3x256x320,right_image:1x3x256x320 \
        --saveEngine=engine_256x320.trt

trtexec --onnx=model.onnx \
        --shapes=left_image:1x3x480x640,right_image:1x3x480x640 \
        --saveEngine=engine_480x640.trt
```

## Workaround 2: Disable CaskConvolution Tactics

Disable the problematic CaskConvolution implementation by excluding JIT_CONVOLUTIONS:

### Python Example:
```python
import tensorrt as trt

logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
parser = trt.OnnxParser(network, logger)

with open("model.onnx", 'rb') as f:
    parser.parse(f.read())

config = builder.create_builder_config()

# Disable JIT_CONVOLUTIONS (which includes CaskConvolution)
config.set_tactic_sources(
    trt.TacticSource.CUBLAS |
    trt.TacticSource.CUBLAS_LT |
    trt.TacticSource.EDGE_MASK_CONVOLUTIONS
)

# Now add dynamic shape profile
profile = builder.create_optimization_profile()
profile.set_shape("left_image", (1, 3, 32, 320), (1, 3, 320, 320), (1, 3, 480, 640))
profile.set_shape("right_image", (1, 3, 32, 320), (1, 3, 320, 320), (1, 3, 480, 640))
config.add_optimization_profile(profile)

serialized_engine = builder.build_serialized_network(network, config)
```

### trtexec Example:
```bash
trtexec --onnx=model.onnx \
        --minShapes=left_image:1x3x32x320,right_image:1x3x32x320 \
        --optShapes=left_image:1x3x320x320,right_image:1x3x320x320 \
        --maxShapes=left_image:1x3x480x640,right_image:1x3x480x640 \
        --tacticSources=-JIT_CONVOLUTIONS \
        --saveEngine=engine_dynamic.trt
```

## Workaround 3: Limit Dynamic Range

Use a more conservative dynamic range with dimensions that are multiples of 16:

### Python Example:
```python
# Instead of wide range (32 to 480), use narrower range
profile = builder.create_optimization_profile()

# Use multiples of 16 and limit the range
profile.set_shape("left_image", 
                 (1, 3, 64, 320),    # min: 64 instead of 32
                 (1, 3, 320, 320),   # opt
                 (1, 3, 384, 640))   # max: 384 instead of 480

profile.set_shape("right_image",
                 (1, 3, 64, 320),
                 (1, 3, 320, 320),
                 (1, 3, 384, 640))

config.add_optimization_profile(profile)
```

### trtexec Example:
```bash
trtexec --onnx=model.onnx \
        --minShapes=left_image:1x3x64x320,right_image:1x3x64x320 \
        --optShapes=left_image:1x3x320x320,right_image:1x3x320x320 \
        --maxShapes=left_image:1x3x384x640,right_image:1x3x384x640 \
        --saveEngine=engine_limited_dynamic.trt
```

## Workaround 4: Multiple Optimization Profiles

Create multiple optimization profiles instead of one wide dynamic range:

### Python Example:
```python
config = builder.create_builder_config()

# Profile 1: Small sizes
profile1 = builder.create_optimization_profile()
profile1.set_shape("left_image", (1, 3, 32, 320), (1, 3, 128, 320), (1, 3, 256, 320))
profile1.set_shape("right_image", (1, 3, 32, 320), (1, 3, 128, 320), (1, 3, 256, 320))
config.add_optimization_profile(profile1)

# Profile 2: Medium sizes
profile2 = builder.create_optimization_profile()
profile2.set_shape("left_image", (1, 3, 256, 320), (1, 3, 320, 320), (1, 3, 384, 640))
profile2.set_shape("right_image", (1, 3, 256, 320), (1, 3, 320, 320), (1, 3, 384, 640))
config.add_optimization_profile(profile2)

# Profile 3: Large sizes
profile3 = builder.create_optimization_profile()
profile3.set_shape("left_image", (1, 3, 384, 640), (1, 3, 480, 640), (1, 3, 480, 640))
profile3.set_shape("right_image", (1, 3, 384, 640), (1, 3, 480, 640), (1, 3, 480, 640))
config.add_optimization_profile(profile3)

serialized_engine = builder.build_serialized_network(network, config)
```

## Workaround 5: Modify ONNX Model

If you have access to the model source, consider changing the convolution parameters:

### PyTorch Example:
```python
# Original (problematic)
self.depth_feature_down = nn.Conv2d(depth_feature_dim, dim, kernel_size=4, stride=4, padding=0)

# Alternative 1: Use stride=2 with two layers
self.depth_feature_down = nn.Sequential(
    nn.Conv2d(depth_feature_dim, depth_feature_dim, kernel_size=3, stride=2, padding=1),
    nn.Conv2d(depth_feature_dim, dim, kernel_size=3, stride=2, padding=1)
)

# Alternative 2: Use MaxPool + Conv
self.depth_feature_down = nn.Sequential(
    nn.Conv2d(depth_feature_dim, dim, kernel_size=1, stride=1, padding=0),
    nn.MaxPool2d(kernel_size=4, stride=4)
)

# Alternative 3: Use PixelUnshuffle (if available)
self.depth_feature_down = nn.Sequential(
    nn.PixelUnshuffle(4),
    nn.Conv2d(depth_feature_dim * 16, dim, kernel_size=1, stride=1, padding=0)
)
```

## Performance Comparison

| Workaround | Performance Impact | Flexibility | Ease of Implementation |
|------------|-------------------|-------------|----------------------|
| Static Shapes | Best (optimal for each size) | Low | Easy |
| Disable CaskConvolution | Moderate (may be slower) | High | Easy |
| Limited Range | Good | Medium | Easy |
| Multiple Profiles | Good | High | Medium |
| Modify Model | Best | High | Hard |

## Recommendations

1. **For Production**: Use **Workaround 1 (Static Shapes)** if you know your input sizes in advance. This gives the best performance.

2. **For Development/Testing**: Use **Workaround 2 (Disable CaskConvolution)** to quickly test with dynamic shapes.

3. **For Deployment with Variable Sizes**: Use **Workaround 4 (Multiple Profiles)** to cover different size ranges efficiently.

4. **Long-term Solution**: Wait for TensorRT team to fix the issue in a future release, or use **Workaround 5 (Modify Model)** if you have control over the model architecture.

## Verification

After applying a workaround, verify the engine works correctly:

```python
import tensorrt as trt
import numpy as np

# Load engine
with open("engine.trt", "rb") as f:
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(f.read())

# Create execution context
context = engine.create_execution_context()

# Test with different input sizes (if using dynamic shapes)
for height in [32, 128, 256, 320, 480]:
    context.set_input_shape("left_image", (1, 3, height, 320))
    context.set_input_shape("right_image", (1, 3, height, 320))
    
    # Verify shapes are valid
    if context.all_binding_shapes_specified:
        print(f"✓ Shape {height}x320 is valid")
    else:
        print(f"✗ Shape {height}x320 is invalid")
```

## Reporting Issues

If none of these workarounds help, please report to TensorRT team with:
1. ONNX model or minimal reproduction case
2. TensorRT version
3. CUDA version
4. GPU model
5. Complete error log with `--verbose` flag
