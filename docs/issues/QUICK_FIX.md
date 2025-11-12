# Quick Fix for Issue #4641: Cask Convolution Dynamic Shapes Error

## The Problem

You're getting this error when building TensorRT engines with dynamic shapes:

```
Error Code 2: Internal Error (Assertion isOpConsistent(convolution.get()) failed. 
Cask convolution isConsistent check failed.)
```

## Quick Fix #1: Build Multiple Static Engines (5 minutes)

**Best for**: Production use, no model changes needed

Instead of one dynamic engine, build separate engines for each input size:

```bash
# Build engine for 320x320
trtexec --onnx=model.onnx \
        --shapes=left_image:1x3x320x320,right_image:1x3x320x320 \
        --saveEngine=engine_320x320.trt

# Build engine for 256x320
trtexec --onnx=model.onnx \
        --shapes=left_image:1x3x256x320,right_image:1x3x256x320 \
        --saveEngine=engine_256x320.trt

# Build engine for 128x320
trtexec --onnx=model.onnx \
        --shapes=left_image:1x3x128x320,right_image:1x3x128x320 \
        --saveEngine=engine_128x320.trt
```

Then in your code, select the appropriate engine based on input size.

## Quick Fix #2: Modify Your Model (30 minutes)

**Best for**: Long-term solution, single dynamic engine

Find this line in your PyTorch model:

```python
self.depth_feature_down = nn.Conv2d(depth_feature_dim, dim, kernel_size=4, stride=4, padding=0)
```

Replace it with:

```python
self.depth_feature_down = nn.Sequential(
    nn.MaxPool2d(kernel_size=2, stride=2),
    nn.Conv2d(depth_feature_dim, dim, kernel_size=2, stride=2, padding=0)
)
```

Then:
1. Retrain your model (or fine-tune if needed)
2. Export to ONNX
3. Build dynamic TensorRT engine (will work now)

## Quick Fix #3: Narrow Your Dynamic Range (2 minutes)

**Best for**: Quick test, limited flexibility

Instead of a wide range like `[32, 480]`, use a narrower range:

```bash
trtexec --onnx=model.onnx \
        --minShapes=left_image:1x3x256x320,right_image:1x3x256x320 \
        --optShapes=left_image:1x3x320x320,right_image:1x3x320x320 \
        --maxShapes=left_image:1x3x384x480,right_image:1x3x384x480 \
        --saveEngine=engine_dynamic.trt
```

## Quick Fix #4: Disable Cask Tactics (Python only)

**Best for**: Python API users

Add this to your engine building code:

```python
import tensorrt as trt

config = builder.create_builder_config()

# Exclude Cask convolution tactics
config.set_tactic_sources(
    trt.TacticSource.CUBLAS | 
    trt.TacticSource.CUBLAS_LT | 
    trt.TacticSource.CUDNN
)

# Continue with normal engine building...
```

## Which Fix Should I Use?

| Situation | Recommended Fix | Time | Effort |
|-----------|----------------|------|--------|
| Need it working NOW | Fix #1 (Multiple Static) | 5 min | Low |
| Production deployment | Fix #1 (Multiple Static) | 5 min | Low |
| Want single dynamic engine | Fix #2 (Modify Model) | 30 min | Medium |
| Just testing/prototyping | Fix #3 (Narrow Range) | 2 min | Very Low |
| Using Python API | Fix #4 (Disable Cask) | 5 min | Low |

## Verification

After applying a fix, verify it works:

```bash
# Test with polygraphy
polygraphy run model.onnx --trt \
    --trt-min-shapes left_image:[1,3,32,320],right_image:[1,3,32,320] \
    --trt-opt-shapes left_image:[1,3,320,320],right_image:[1,3,320,320] \
    --trt-max-shapes left_image:[1,3,480,640],right_image:[1,3,480,640]
```

If it completes without the "isConsistent" error, you're good!

## Need More Details?

See the full documentation:
- [Detailed Documentation](issue_4641_cask_convolution_dynamic_shapes.md)
- [Code Examples](issue_4641_workaround_example.py)
- [Overview](README.md)

## Still Having Issues?

1. Check that your ONNX model is valid:
   ```bash
   polygraphy run model.onnx --onnxrt
   ```

2. Try with verbose logging:
   ```bash
   trtexec --onnx=model.onnx --verbose --dumpLayerInfo
   ```

3. Report to NVIDIA with:
   - Your ONNX model
   - TensorRT version
   - GPU model
   - Full error log

## Why Does This Happen?

This is a bug in TensorRT's Cask convolution implementation when:
- Using dynamic input shapes
- Convolution has `stride == kernel_size` (e.g., 4x4 kernel with stride 4)
- Padding is 0

The bug is in TensorRT's internal code, not your model. The workarounds above avoid triggering the bug.
