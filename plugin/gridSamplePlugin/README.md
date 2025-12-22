# GridSample Plugin for TensorRT 8.2.x

## Overview

This plugin provides GridSample functionality for TensorRT versions that don't have native GridSample support (specifically TensorRT 8.2.x and earlier). GridSample was introduced as a native TensorRT layer in version 8.5 GA.

## Problem Statement

When converting ONNX models containing GridSample operations to TensorRT 8.2.x, the conversion fails because the older TensorRT version doesn't support the GridSample operator. This plugin solves that issue by providing a custom implementation.

## Features

- **Interpolation Modes**: Supports bilinear and nearest neighbor interpolation
- **Padding Modes**: Supports zeros, border, and reflection padding
- **Align Corners**: Configurable corner alignment
- **Data Types**: Supports FP32 and FP16 precision
- **Dynamic Shapes**: Full support for dynamic input shapes

## Building the Plugin

### Prerequisites

- TensorRT 8.2.x
- CUDA 10.2 or later
- CMake 3.13 or later
- C++14 compatible compiler

### Build Instructions

1. Clone the TensorRT OSS repository:
```bash
git clone -b main https://github.com/nvidia/TensorRT TensorRT
cd TensorRT
git submodule update --init --recursive
```

2. Build the plugin:
```bash
mkdir -p build && cd build
cmake .. -DTRT_LIB_DIR=/path/to/TensorRT-8.2.1.8 -DTRT_OUT_DIR=`pwd`/out
make -j$(nproc)
```

The plugin library will be built as part of `libnvinfer_plugin.so`.

## Usage

### Method 1: Using with trtexec

When converting an ONNX model with GridSample operations:

```bash
trtexec --onnx=model.onnx \
        --saveEngine=model.trt \
        --plugins=/path/to/libnvinfer_plugin.so
```

### Method 2: Using in Python

```python
import tensorrt as trt
import numpy as np

# Load the plugin library
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
trt.init_libnvinfer_plugins(TRT_LOGGER, '')

# Create builder and network
builder = trt.Builder(TRT_LOGGER)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))

# Parse ONNX model
parser = trt.OnnxParser(network, TRT_LOGGER)
with open('model.onnx', 'rb') as f:
    if not parser.parse(f.read()):
        for error in range(parser.num_errors):
            print(parser.get_error(error))

# Build engine
config = builder.create_builder_config()
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1GB
engine = builder.build_serialized_network(network, config)

# Save engine
with open('model.trt', 'wb') as f:
    f.write(engine)
```

### Method 3: Using in C++

```cpp
#include "NvInfer.h"
#include "NvInferPlugin.h"

// Initialize plugin library
initLibNvInferPlugins(&gLogger, "");

// Create builder and network
auto builder = nvinfer1::createInferBuilder(gLogger);
auto network = builder->createNetworkV2(1U << static_cast<uint32_t>(
    nvinfer1::NetworkDefinitionCreationFlag::kEXPLICIT_BATCH));

// Parse ONNX model
auto parser = nvonnxparser::createParser(*network, gLogger);
parser->parseFromFile("model.onnx", 
    static_cast<int>(nvinfer1::ILogger::Severity::kWARNING));

// Build engine
auto config = builder->createBuilderConfig();
config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 1U << 30);
auto engine = builder->buildEngineWithConfig(*network, *config);
```

## Plugin Parameters

The GridSample plugin accepts the following parameters:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `interpolation_mode` | int32 | 0 | Interpolation mode: 0=bilinear, 1=nearest, 2=bicubic (bicubic not yet implemented) |
| `padding_mode` | int32 | 0 | Padding mode: 0=zeros, 1=border, 2=reflection |
| `align_corners` | int32 | 0 | Whether to align corners: 0=false, 1=true |

## ONNX GridSample Mapping

The plugin automatically maps ONNX GridSample attributes:

| ONNX Attribute | Plugin Parameter | Mapping |
|----------------|------------------|---------|
| `mode="bilinear"` | `interpolation_mode=0` | Bilinear interpolation |
| `mode="nearest"` | `interpolation_mode=1` | Nearest neighbor |
| `padding_mode="zeros"` | `padding_mode=0` | Zero padding |
| `padding_mode="border"` | `padding_mode=1` | Border/clamp padding |
| `padding_mode="reflection"` | `padding_mode=2` | Reflection padding |
| `align_corners=0` | `align_corners=0` | Don't align corners |
| `align_corners=1` | `align_corners=1` | Align corners |

## Input/Output Specifications

### Inputs

1. **Input Tensor**: Shape `[N, C, H_in, W_in]`
   - N: Batch size
   - C: Number of channels
   - H_in: Input height
   - W_in: Input width
   - Data type: FP32 or FP16

2. **Grid Tensor**: Shape `[N, H_out, W_out, 2]`
   - N: Batch size (must match input)
   - H_out: Output height
   - W_out: Output width
   - 2: (x, y) coordinates in normalized space [-1, 1]
   - Data type: Must match input tensor

### Output

**Output Tensor**: Shape `[N, C, H_out, W_out]`
- N: Batch size
- C: Number of channels (same as input)
- H_out: Output height (from grid)
- W_out: Output width (from grid)
- Data type: Same as input

## Troubleshooting

### Issue: Plugin not found

**Error**: `Could not find plugin: GridSample_TRT`

**Solution**: Ensure the plugin library is loaded:
```bash
# For trtexec
trtexec --plugins=/path/to/libnvinfer_plugin.so ...

# For Python
import tensorrt as trt
trt.init_libnvinfer_plugins(TRT_LOGGER, '')
```

### Issue: Unsupported data type

**Error**: `Unsupported data type for GridSample`

**Solution**: The plugin only supports FP32 and FP16. Ensure your input tensors are in one of these formats.

### Issue: Shape mismatch

**Error**: `Grid and input batch sizes don't match`

**Solution**: Ensure the batch size (N) is the same for both input and grid tensors.

## Performance Considerations

- **FP16 vs FP32**: FP16 provides approximately 2x speedup on modern GPUs with Tensor Cores
- **Interpolation Mode**: Nearest neighbor is faster than bilinear interpolation
- **Grid Size**: Larger output grids will take proportionally more time

## Limitations

- Bicubic interpolation is not yet implemented (will be added in future versions)
- Only 4D tensors are supported (batch, channel, height, width)
- Grid coordinates must be in normalized space [-1, 1]

## Compatibility

- **TensorRT**: 8.2.x (tested on 8.2.1.8)
- **CUDA**: 10.2 or later
- **Compute Capability**: SM 5.0 or later
- **Operating Systems**: Linux (Ubuntu, CentOS), Jetson platforms

## Example: Complete Workflow

Here's a complete example of converting a PyTorch model with GridSample to TensorRT:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

# Define a model with GridSample
class ModelWithGridSample(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 64, 3, padding=1)
    
    def forward(self, x, grid):
        x = self.conv(x)
        x = F.grid_sample(x, grid, mode='bilinear', 
                         padding_mode='zeros', align_corners=False)
        return x

# Export to ONNX
model = ModelWithGridSample()
dummy_input = torch.randn(1, 3, 224, 224)
dummy_grid = torch.randn(1, 112, 112, 2)

torch.onnx.export(
    model,
    (dummy_input, dummy_grid),
    "model_with_gridsample.onnx",
    input_names=['input', 'grid'],
    output_names=['output'],
    dynamic_axes={
        'input': {0: 'batch'},
        'grid': {0: 'batch'},
        'output': {0: 'batch'}
    }
)

# Convert to TensorRT using trtexec
# trtexec --onnx=model_with_gridsample.onnx \
#         --saveEngine=model.trt \
#         --plugins=/path/to/libnvinfer_plugin.so \
#         --fp16  # Optional: enable FP16
```

## References

- [ONNX GridSample Operator](https://github.com/onnx/onnx/blob/main/docs/Operators.md#GridSample)
- [TensorRT Plugin API](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#extending)
- [GitHub Issue #4666](https://github.com/NVIDIA/TensorRT/issues/4666)

## License

This plugin is part of TensorRT OSS and is licensed under Apache 2.0.
