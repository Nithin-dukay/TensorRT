# Solution for GitHub Issue #4532: Build YOLOv8 QAT Model INT8 Engine Failed

## Issue Summary

**Problem**: Building a TensorRT INT8 engine from a YOLOv8 QAT (Quantization-Aware Training) model fails with errors:
- `Error Code 2: Internal Error (Impossible to reformat.)`
- `Error Code 1: Cuda Driver (an illegal memory access was encountered)`

**Environment**: TensorRT 8.6, CUDA 11.4

## Root Causes

The original code had several issues that caused the engine build to fail:

### 1. **Deprecated API Usage**
```python
# WRONG (deprecated in TensorRT 8.0+)
serialized_engine = builder.build_engine(network, config)

# CORRECT
serialized_engine = builder.build_serialized_network(network, config)
```

### 2. **Incomplete Dynamic Range Setting**
The original code only set dynamic ranges for inputs and layer outputs, but didn't:
- Validate that all tensors have dynamic ranges
- Handle missing dynamic ranges gracefully
- Ensure amax values are valid (positive, non-zero)

### 3. **Missing Builder Flags for INT8 QAT**
For INT8 QAT models, additional builder flags are needed to avoid format conversion issues:
- `PREFER_PRECISION_CONSTRAINTS`: Ensures precision requirements are met
- `DIRECT_IO`: Avoids unnecessary reformatting at network boundaries

### 4. **Incorrect Dynamic Range Application**
The dynamic range should be applied to ALL layer outputs, not just some of them. Missing dynamic ranges can cause TensorRT to fail during format selection.

## Solution

### Fixed Script: `onnx2trt_qat_fixed.py`

The corrected script includes:

1. **Modern TensorRT API**
   - Uses `build_serialized_network()` instead of deprecated `build_engine()`
   - Properly handles EXPLICIT_BATCH mode

2. **Comprehensive Dynamic Range Handling**
   ```python
   # Set dynamic ranges for all network inputs
   for input_index in range(network.num_inputs):
       input_tensor = network.get_input(input_index)
       if input_tensor.name in dynamic_range:
           amax = float(dynamic_range[input_tensor.name])
           input_tensor.dynamic_range = (-amax, amax)
   
   # Set dynamic ranges for ALL layer outputs
   for layer_index in range(network.num_layers):
       layer = network.get_layer(layer_index)
       for output_index in range(layer.num_outputs):
           output_tensor = layer.get_output(output_index)
           if output_tensor.name in dynamic_range:
               amax = float(dynamic_range[output_tensor.name])
               output_tensor.dynamic_range = (-amax, amax)
   ```

3. **Essential Builder Flags for INT8**
   ```python
   config.set_flag(trt.BuilderFlag.INT8)
   config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
   config.set_flag(trt.BuilderFlag.DIRECT_IO)
   ```

4. **Validation and Error Handling**
   - Validates dynamic range file exists
   - Checks for missing dynamic ranges
   - Validates amax values are positive
   - Provides detailed error messages

## Usage

### Basic Usage

```bash
# Build INT8 QAT engine
python onnx2trt_qat_fixed.py \
    deploy_model.onnx \
    output.engine \
    --mode int8 \
    --dynamic-range dynamic_range.json \
    --workspace 2048
```

### Command-Line Options

```
positional arguments:
  onnx_model            Path to ONNX model file
  trt_path              Output path for TensorRT engine

optional arguments:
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

### Dynamic Range JSON Format

The dynamic range JSON file should follow this structure:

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

Or simplified format:
```json
{
  "blob_range": {
    "input_tensor_name": 1.0,
    "layer1_output": 2.5,
    ...
  }
}
```

## Key Differences from Original Code

| Aspect | Original Code | Fixed Code |
|--------|--------------|------------|
| API | `build_engine()` (deprecated) | `build_serialized_network()` |
| Dynamic Range Coverage | Partial | Complete (all inputs + all layer outputs) |
| Builder Flags | Only INT8 flag | INT8 + PREFER_PRECISION_CONSTRAINTS + DIRECT_IO |
| Error Handling | Minimal | Comprehensive validation and error messages |
| Validation | None | Checks for missing ranges, invalid values |
| Logging | Basic | Detailed progress and summary |

## Troubleshooting

### Issue: "Impossible to reformat" Error

**Causes:**
1. Missing dynamic ranges for some tensors
2. Incompatible tensor formats in INT8 mode
3. Invalid amax values (zero or negative)

**Solutions:**
1. Ensure ALL tensors in the network have dynamic ranges in the JSON file
2. Use `DIRECT_IO` flag to avoid unnecessary reformatting
3. Validate all amax values are positive and non-zero
4. Try using `PREFER_PRECISION_CONSTRAINTS` flag

### Issue: "Illegal memory access" Error

**Causes:**
1. Misaligned memory access in INT8 kernels
2. Invalid tensor dimensions
3. Corrupted dynamic range values

**Solutions:**
1. Verify the ONNX model is valid and compatible with TensorRT
2. Check that dynamic range values are reasonable (not NaN, Inf, or extreme values)
3. Ensure CUDA and TensorRT versions are compatible
4. Try reducing workspace size if memory issues occur

### Issue: Missing Dynamic Ranges

If you see warnings about missing dynamic ranges:

```
Warning: X tensors without dynamic range
```

**Solutions:**
1. Re-export the ONNX model with complete quantization information
2. Ensure the QAT training properly annotated all layers
3. Check that the dynamic_range.json file is complete
4. For missing ranges, you may need to add them manually or retrain

## Best Practices for YOLOv8 QAT

1. **Export ONNX with Explicit Quantization**
   ```python
   # In Ultralytics framework
   model.export(format='onnx', int8=True, dynamic=False)
   ```

2. **Verify Dynamic Range Coverage**
   - Ensure all conv, linear, and activation layers have dynamic ranges
   - Pay special attention to detection head outputs

3. **Use Appropriate Workspace Size**
   - YOLOv8 models typically need 2-4 GB workspace
   - Increase if you see "out of memory" errors

4. **Test with FP16 First**
   - Build an FP16 engine first to verify the ONNX model is valid
   - Then proceed to INT8 if FP16 works

5. **Validate Engine Output**
   - After building, run inference and compare with PyTorch/ONNX outputs
   - Check for accuracy degradation

## Additional Resources

- [TensorRT Developer Guide - INT8 Calibration](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#working-with-int8)
- [TensorRT Python API Documentation](https://docs.nvidia.com/deeplearning/tensorrt/api/python_api/)
- [NVIDIA PyTorch Quantization Toolkit](https://github.com/NVIDIA/TensorRT/tree/main/tools/pytorch-quantization)
- [Ultralytics YOLOv8 Documentation](https://docs.ultralytics.com/)

## Version Compatibility

This solution is tested with:
- TensorRT 8.6.x and later
- CUDA 11.4 and later
- Python 3.8+
- ONNX 1.12+

For TensorRT 10.x, the API remains compatible, but you may want to use newer features like:
- `IQuantizeLayer` and `IDequantizeLayer` for explicit quantization
- Enhanced INT8 support for newer GPU architectures

## Contributing

If you encounter issues with this solution:
1. Check TensorRT logs with `--verbose` flag
2. Verify your dynamic_range.json file is complete
3. Test with a simpler model first
4. Report issues with full error logs and model details

## License

This solution is provided under the Apache 2.0 License, consistent with the TensorRT OSS repository.
