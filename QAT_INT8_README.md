# YOLOv8 QAT INT8 TensorRT Engine Builder - Fix for Issue #4532

This directory contains the solution for GitHub Issue #4532: "build yolov8 QAT model int8 engine failed"

## Problem

When building a TensorRT INT8 engine from a YOLOv8 QAT (Quantization-Aware Training) model, users encountered:
- `Error Code 2: Internal Error (Impossible to reformat.)`
- `Error Code 1: Cuda Driver (an illegal memory access was encountered)`

## Solution Files

### 1. `onnx2trt_qat_fixed.py` - Fixed Converter Script
The main script that correctly builds INT8 QAT engines with:
- Modern TensorRT API (`build_serialized_network`)
- Comprehensive dynamic range handling
- Proper builder flags for INT8
- Extensive error handling and validation

### 2. `ISSUE_4532_SOLUTION.md` - Detailed Documentation
Complete documentation including:
- Root cause analysis
- Detailed explanation of fixes
- Usage instructions
- Troubleshooting guide
- Best practices

### 3. `example_usage.py` - Usage Examples
Practical examples demonstrating:
- FP32 engine building
- FP16 engine building
- INT8 QAT engine building
- Error handling patterns

## Quick Start

### Installation

Ensure you have the required dependencies:
```bash
pip install tensorrt onnx numpy pycuda
```

### Basic Usage

```bash
# Build INT8 QAT engine
python onnx2trt_qat_fixed.py \
    deploy_model.onnx \
    output.engine \
    --mode int8 \
    --dynamic-range dynamic_range.json \
    --workspace 4096
```

### Command-Line Options

```
usage: onnx2trt_qat_fixed.py [-h] [--batch-size BATCH_SIZE]
                              [--mode {fp32,fp16,int8}]
                              [--dynamic-range DYNAMIC_RANGE]
                              [--workspace WORKSPACE] [--device DEVICE]
                              [--verbose]
                              onnx_model trt_path

positional arguments:
  onnx_model            Path to ONNX model file
  trt_path              Output path for TensorRT engine

optional arguments:
  -h, --help            show this help message and exit
  --batch-size BATCH_SIZE
                        Maximum batch size (default: 1)
  --mode {fp32,fp16,int8}
                        Precision mode (default: fp32)
  --dynamic-range DYNAMIC_RANGE
                        Path to dynamic range JSON file (required for int8)
  --workspace WORKSPACE
                        Maximum workspace size in MB (default: 1024)
  --device DEVICE       CUDA device ID (default: 0)
  --verbose             Enable verbose logging
```

## Key Fixes

### 1. Use Modern TensorRT API
```python
# OLD (deprecated)
serialized_engine = builder.build_engine(network, config)

# NEW (correct)
serialized_engine = builder.build_serialized_network(network, config)
```

### 2. Set Dynamic Ranges for ALL Tensors
```python
# Set for all network inputs
for input_index in range(network.num_inputs):
    input_tensor = network.get_input(input_index)
    if input_tensor.name in dynamic_range:
        amax = float(dynamic_range[input_tensor.name])
        input_tensor.dynamic_range = (-amax, amax)

# Set for ALL layer outputs
for layer_index in range(network.num_layers):
    layer = network.get_layer(layer_index)
    for output_index in range(layer.num_outputs):
        output_tensor = layer.get_output(output_index)
        if output_tensor.name in dynamic_range:
            amax = float(dynamic_range[output_tensor.name])
            output_tensor.dynamic_range = (-amax, amax)
```

### 3. Add Essential Builder Flags
```python
config.set_flag(trt.BuilderFlag.INT8)
config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
config.set_flag(trt.BuilderFlag.DIRECT_IO)
```

## Dynamic Range JSON Format

Your `dynamic_range.json` file should follow this structure:

```json
{
  "tensorrt": {
    "blob_range": {
      "input_tensor_name": 1.0,
      "layer1_output": 2.5,
      "layer2_output": 3.2,
      ...
    }
  }
}
```

This file is typically generated during QAT training using:
- Ultralytics YOLOv8 framework with INT8 export
- NVIDIA PyTorch Quantization toolkit
- Custom QAT training scripts

## Workflow

### Step 1: Train QAT Model
```python
from ultralytics import YOLO

# Train with QAT
model = YOLO('yolov8n.pt')
model.train(data='coco.yaml', epochs=100, int8=True)
```

### Step 2: Export to ONNX with Quantization Info
```python
# Export with quantization
model.export(format='onnx', int8=True, dynamic=False)
# This generates: model.onnx and dynamic_range.json
```

### Step 3: Build TensorRT Engine
```bash
python onnx2trt_qat_fixed.py \
    model.onnx \
    model_int8.engine \
    --mode int8 \
    --dynamic-range dynamic_range.json \
    --workspace 4096 \
    --verbose
```

### Step 4: Verify Engine
```python
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit

# Load engine
with open('model_int8.engine', 'rb') as f:
    runtime = trt.Runtime(trt.Logger(trt.Logger.INFO))
    engine = runtime.deserialize_cuda_engine(f.read())

# Run inference and verify accuracy
# ... (your inference code)
```

## Troubleshooting

### Error: "Impossible to reformat"

**Symptoms:**
```
[TRT] [E] 2: Impossible to reformat.
```

**Solutions:**
1. Ensure ALL tensors have dynamic ranges in JSON file
2. Verify amax values are positive and non-zero
3. Use `DIRECT_IO` flag (already included in fixed script)
4. Check ONNX model compatibility with TensorRT

### Error: "Illegal memory access"

**Symptoms:**
```
[TRT] [E] 1: [cudaDriverHelpers.cpp::operator()::94] Error Code 1: Cuda Driver (an illegal memory access was encountered)
```

**Solutions:**
1. Validate dynamic range values (no NaN, Inf, or extreme values)
2. Verify ONNX model is correctly exported
3. Check CUDA and TensorRT version compatibility
4. Try with smaller workspace size first

### Warning: "Tensors without dynamic range"

**Symptoms:**
```
Warning: X tensors without dynamic range
```

**Solutions:**
1. Re-export ONNX model with complete quantization info
2. Ensure QAT training properly annotated all layers
3. Check dynamic_range.json completeness
4. May need to add missing ranges manually

## Performance Tips

1. **Workspace Size**: Start with 4GB for YOLOv8 models
   ```bash
   --workspace 4096  # 4GB in MB
   ```

2. **Batch Size**: Use batch size 1 for initial testing
   ```bash
   --batch-size 1
   ```

3. **Validation**: Always test FP16 first before INT8
   ```bash
   # Test FP16 first
   python onnx2trt_qat_fixed.py model.onnx model_fp16.engine --mode fp16
   
   # Then try INT8
   python onnx2trt_qat_fixed.py model.onnx model_int8.engine --mode int8 --dynamic-range dynamic_range.json
   ```

4. **Verbose Logging**: Use `--verbose` for debugging
   ```bash
   python onnx2trt_qat_fixed.py ... --verbose
   ```

## Comparison: Original vs Fixed

| Aspect | Original Code | Fixed Code |
|--------|--------------|------------|
| API | `build_engine()` ❌ | `build_serialized_network()` ✅ |
| Dynamic Ranges | Partial coverage | Complete coverage ✅ |
| Builder Flags | Only INT8 | INT8 + PREFER_PRECISION_CONSTRAINTS + DIRECT_IO ✅ |
| Error Handling | Minimal | Comprehensive ✅ |
| Validation | None | Extensive checks ✅ |
| Logging | Basic | Detailed progress ✅ |

## System Requirements

- **TensorRT**: 8.6.x or later (tested with 8.6, 10.x compatible)
- **CUDA**: 11.4 or later
- **Python**: 3.8 or later
- **GPU**: NVIDIA GPU with INT8 support (Turing, Ampere, Ada, Hopper)

## Additional Resources

- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [TensorRT Python API](https://docs.nvidia.com/deeplearning/tensorrt/api/python_api/)
- [NVIDIA PyTorch Quantization](https://github.com/NVIDIA/TensorRT/tree/main/tools/pytorch-quantization)
- [Ultralytics YOLOv8](https://docs.ultralytics.com/)

## Support

For issues or questions:
1. Check `ISSUE_4532_SOLUTION.md` for detailed troubleshooting
2. Run with `--verbose` flag and examine logs
3. Verify dynamic_range.json completeness
4. Test with FP16 mode first
5. Report issues with full error logs

## License

Apache 2.0 License - consistent with TensorRT OSS repository

## Contributing

Contributions are welcome! Please:
1. Test with various YOLOv8 model sizes
2. Report compatibility issues
3. Suggest improvements
4. Share successful configurations

---

**Note**: This solution addresses the specific issue #4532 but the principles apply to any QAT model conversion to TensorRT INT8 engines.
