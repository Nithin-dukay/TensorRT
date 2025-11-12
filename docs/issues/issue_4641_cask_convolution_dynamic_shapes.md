# Issue #4641: Cask Convolution isConsistent Check Failed with Dynamic Shapes

## Problem Description

When building TensorRT engines with dynamic input shapes, users may encounter the following error:

```
[E] Error[2]: [convBaseBuilder.cpp::nvinfer1::builder::CaskConvBaseBuilder<class nvinfer1::rt::task::CaskConvolutionRunner,-2147483639>::createConvolution::259] 
Error Code 2: Internal Error (Assertion isOpConsistent(convolution.get()) failed. Cask convolution isConsistent check failed.)
```

## Affected Configuration

- **TensorRT Versions**: 10.3, 10.13
- **GPU**: RTX 2000 Ada
- **CUDA**: 11.8
- **Layer Type**: Conv2d with kernel_size=4, stride=4, padding=0
- **Input**: Dynamic height dimension

## Symptoms

1. **Static shapes work fine**: Building engines with fixed input shapes (e.g., [1,3,320,320], [1,3,256,320], [1,3,128,320], [1,3,32,320]) succeeds
2. **Dynamic shapes fail**: Building with dynamic shape profiles fails:
   ```
   --trt-min-shapes left_image:[1,3,32,320] right_image:[1,3,32,320]
   --trt-opt-shapes left_image:[1,3,320,320] right_image:[1,3,320,320]
   --trt-max-shapes left_image:[1,3,480,640] right_image:[1,3,480,640]
   ```

## Root Cause

This is an internal TensorRT issue in the Cask convolution kernel implementation. The Cask convolution optimizer fails to generate valid tactics for certain convolution configurations when the input dimensions are dynamic, particularly when:

- Stride equals kernel size (stride=4, kernel=4)
- Padding is 0
- Height dimension varies significantly in the dynamic range

The issue appears to be related to how TensorRT's Cask convolution builder validates the consistency of generated convolution operations across different input dimensions in the dynamic range.

## Workarounds

### 1. Use Multiple Static Engines (Recommended)

Build separate engines for different input sizes:

```python
# Build separate engines for common input sizes
input_sizes = [
    (32, 320),
    (128, 320),
    (256, 320),
    (320, 320),
    (480, 640)
]

for h, w in input_sizes:
    engine = build_engine(
        onnx_path,
        input_shapes={'left_image': [1, 3, h, w], 'right_image': [1, 3, h, w]}
    )
    save_engine(engine, f'engine_{h}x{w}.trt')
```

### 2. Modify Network Architecture

If possible, modify the problematic convolution layer:

```python
# Original (problematic with dynamic shapes)
self.depth_feature_down = nn.Conv2d(depth_feature_dim, dim, kernel_size=4, stride=4, padding=0)

# Alternative 1: Use MaxPool + Conv
self.depth_feature_down = nn.Sequential(
    nn.MaxPool2d(kernel_size=2, stride=2),
    nn.Conv2d(depth_feature_dim, dim, kernel_size=2, stride=2, padding=0)
)

# Alternative 2: Use strided conv with different parameters
self.depth_feature_down = nn.Conv2d(depth_feature_dim, dim, kernel_size=3, stride=4, padding=1)

# Alternative 3: Use two sequential convolutions
self.depth_feature_down = nn.Sequential(
    nn.Conv2d(depth_feature_dim, depth_feature_dim, kernel_size=2, stride=2, padding=0),
    nn.Conv2d(depth_feature_dim, dim, kernel_size=2, stride=2, padding=0)
)
```

### 3. Limit Dynamic Range

Reduce the dynamic range to avoid the problematic dimension calculations:

```python
# Instead of wide range [32, 480]
--trt-min-shapes left_image:[1,3,32,320] right_image:[1,3,32,320]
--trt-max-shapes left_image:[1,3,480,640] right_image:[1,3,480,640]

# Use narrower ranges
--trt-min-shapes left_image:[1,3,256,320] right_image:[1,3,256,320]
--trt-max-shapes left_image:[1,3,384,480] right_image:[1,3,384,480]
```

### 4. Disable Cask Convolution Tactics

Use builder configuration to exclude problematic tactics:

```python
import tensorrt as trt

config = builder.create_builder_config()
config.set_tactic_sources(
    trt.TacticSource.CUBLAS | 
    trt.TacticSource.CUBLAS_LT | 
    trt.TacticSource.CUDNN
)
# Exclude EDGE_MASK_CONVOLUTIONS which includes Cask
```

### 5. Use Explicit Batch Dimensions

Ensure the ONNX model uses explicit batch dimensions:

```python
import torch.onnx

torch.onnx.export(
    model,
    (left_input, right_input),
    "model.onnx",
    input_names=['left_image', 'right_image'],
    output_names=['disparity'],
    dynamic_axes={
        'left_image': {0: 'batch', 2: 'height', 3: 'width'},
        'right_image': {0: 'batch', 2: 'height', 3: 'width'},
        'disparity': {0: 'batch', 1: 'height', 2: 'width'}
    },
    opset_version=17
)
```

## Debugging Steps

1. **Verify ONNX model**:
   ```bash
   polygraphy run model.onnx --onnxrt --input-shapes left_image:[1,3,320,320] right_image:[1,3,320,320]
   ```

2. **Test with static shapes**:
   ```bash
   polygraphy run model.onnx --trt --input-shapes left_image:[1,3,320,320] right_image:[1,3,320,320]
   ```

3. **Enable verbose logging**:
   ```bash
   trtexec --onnx=model.onnx \
           --minShapes=left_image:1x3x32x320,right_image:1x3x32x320 \
           --optShapes=left_image:1x3x320x320,right_image:1x3x320x320 \
           --maxShapes=left_image:1x3x480x640,right_image:1x3x480x640 \
           --verbose \
           --dumpLayerInfo
   ```

4. **Check layer-by-layer**:
   Use Polygraphy to isolate the problematic layer:
   ```bash
   polygraphy surgeon sanitize model.onnx --fold-constants -o model_folded.onnx
   ```

## Expected Behavior

TensorRT should be able to build engines with dynamic shapes for all valid convolution configurations, including stride=kernel_size cases.

## Reporting to NVIDIA

If you encounter this issue, please report it to NVIDIA with:

1. ONNX model file (or minimal reproduction)
2. TensorRT version and GPU information
3. Exact command or code used
4. Full error log with `--verbose` flag

## Related Issues

- This issue is specific to Cask convolution implementation
- Similar issues may occur with other specialized kernels when using dynamic shapes
- The issue does not affect CUDNN or standard convolution implementations

## Status

This is a known issue in TensorRT 10.x series. NVIDIA is investigating the root cause in the Cask convolution kernel builder.

## Additional Resources

- [TensorRT Dynamic Shapes Documentation](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#work_dynamic_shapes)
- [TensorRT Best Practices](https://docs.nvidia.com/deeplearning/tensorrt/best-practices/index.html)
- [Polygraphy Documentation](https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy)
