# GridSample Plugin - Quick Start Guide

## For Users on TensorRT 8.2.x (Jetson/Embedded Platforms)

If you're getting errors converting ONNX models with GridSample to TensorRT 8.2.x, this plugin solves your problem.

## Quick Setup (3 Steps)

### 1. Build the Plugin

```bash
# Clone and build TensorRT OSS
git clone -b main https://github.com/nvidia/TensorRT TensorRT
cd TensorRT
git submodule update --init --recursive
mkdir -p build && cd build

# Configure for your TensorRT installation
cmake .. -DTRT_LIB_DIR=/usr/lib/aarch64-linux-gnu -DTRT_OUT_DIR=`pwd`/out

# Build
make -j$(nproc)
```

The plugin will be in: `build/out/libnvinfer_plugin.so`

### 2. Convert Your Model

```bash
trtexec \
    --onnx=your_model.onnx \
    --saveEngine=your_model.trt \
    --plugins=/path/to/build/out/libnvinfer_plugin.so
```

### 3. Use in Your Application

**Python:**
```python
import tensorrt as trt

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
trt.init_libnvinfer_plugins(TRT_LOGGER, '')

# Now load and use your engine as normal
with open('your_model.trt', 'rb') as f:
    engine = trt.Runtime(TRT_LOGGER).deserialize_cuda_engine(f.read())
```

**C++:**
```cpp
#include "NvInferPlugin.h"

initLibNvInferPlugins(&gLogger, "");
// Now load and use your engine as normal
```

## Common Issues

### "Plugin not found"
Make sure to load the plugin library:
```bash
export LD_LIBRARY_PATH=/path/to/build/out:$LD_LIBRARY_PATH
```

### Build fails
- Check CUDA version: `nvcc --version`
- Check TensorRT path is correct
- Ensure you have CMake 3.13+

### Model conversion fails
- Verify ONNX model is valid: `python -m onnx.checker your_model.onnx`
- Check ONNX opset version (should be 16+)
- Ensure GridSample inputs are 4D tensors

## Supported Features

✅ Bilinear interpolation  
✅ Nearest neighbor interpolation  
✅ Zeros padding  
✅ Border/clamp padding  
✅ Reflection padding  
✅ Align corners (true/false)  
✅ FP32 and FP16  
✅ Dynamic shapes  

## Need Help?

See the full [README.md](README.md) for detailed documentation and examples.
