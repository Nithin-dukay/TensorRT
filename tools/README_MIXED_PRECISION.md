# Mixed Precision Tools for TensorRT

This directory contains utilities for building TensorRT engines with fine-grained mixed precision control.

## Problem Statement

When building TensorRT engines for precision-sensitive applications (e.g., image restoration, medical imaging), you may need:
- **FP32 as the default precision** for accuracy
- **Selective FP16 layers** for performance
- **Full control** over which layers use which precision

The standard `trtexec` tool has limitations:
- `--fp16` enables FP16 globally, changing builder behavior
- `--layerPrecisions="*:fp32"` doesn't guarantee pure FP32 behavior
- Cannot build FP32-default engines with selective FP16

## Solution: Mixed Precision Builder

The `mixed_precision_builder.py` script provides a Python-based solution with full precision control.

## Quick Start

### 1. List Layers in Your Model

```bash
python mixed_precision_builder.py --onnx model.onnx --list-layers
```

This will:
- Display all layers in the model
- Save layer information to `model.layers.json`
- Help you identify which layers to optimize

### 2. Create Configuration File

Copy and edit the example configuration:

```bash
cp mixed_precision_config_example.yaml my_config.yaml
# Edit my_config.yaml to specify FP16 layers
```

Example configuration:

```yaml
default_precision: fp32
fp16_layers:
  - /reconstruction/main/conv1/Conv
  - /reconstruction/main/conv2/Conv
workspace_size: 4
enable_tf32: false
precision_constraints: obey
```

### 3. Build Mixed Precision Engine

```bash
python mixed_precision_builder.py \
    --onnx model.onnx \
    --output model_mixed.trt \
    --config my_config.yaml \
    --verbose
```

## Usage Examples

### Example 1: FP32 Default with Selective FP16

```bash
# Build engine with FP32 default, specific layers in FP16
python mixed_precision_builder.py \
    --onnx model.onnx \
    --output model.trt \
    --default-precision fp32 \
    --fp16-layers "layer1,layer2,layer3" \
    --precision-constraints obey
```

### Example 2: Using Configuration File

```bash
# Build from YAML config
python mixed_precision_builder.py \
    --onnx model.onnx \
    --output model.trt \
    --config config.yaml
```

### Example 3: List All Layers

```bash
# Get layer information
python mixed_precision_builder.py \
    --onnx model.onnx \
    --list-layers > layers.txt
```

## Configuration File Format

```yaml
# Default precision for unlisted layers
default_precision: fp32  # or fp16

# Layers to run in FP16 (for performance)
fp16_layers:
  - /path/to/layer1
  - /path/to/layer2

# Layers to explicitly keep in FP32 (for accuracy)
fp32_layers:
  - /path/to/sensitive_layer1
  - /path/to/sensitive_layer2

# Builder configuration
workspace_size: 4  # GB
enable_tf32: false
precision_constraints: obey  # obey, prefer, or none

# Optional: Dynamic shapes
# dynamic_shapes:
#   input_name:
#     min: [1, 3, 256, 256]
#     opt: [1, 3, 512, 512]
#     max: [1, 3, 1024, 1024]
```

## Command-Line Options

```
usage: mixed_precision_builder.py [-h] --onnx ONNX [--output OUTPUT]
                                   [--config CONFIG] [--list-layers]
                                   [--default-precision {fp32,fp16}]
                                   [--fp16-layers FP16_LAYERS]
                                   [--fp32-layers FP32_LAYERS]
                                   [--workspace-size WORKSPACE_SIZE]
                                   [--enable-tf32]
                                   [--precision-constraints {obey,prefer,none}]
                                   [--verbose]

Build TensorRT engines with mixed precision control

optional arguments:
  -h, --help            show this help message and exit
  --onnx ONNX           Path to ONNX model
  --output OUTPUT       Path to output engine file
  --config CONFIG       Path to YAML config file
  --list-layers         List all layers and exit
  --default-precision {fp32,fp16}
                        Default precision for layers
  --fp16-layers FP16_LAYERS
                        Comma-separated list of FP16 layer names
  --fp32-layers FP32_LAYERS
                        Comma-separated list of FP32 layer names
  --workspace-size WORKSPACE_SIZE
                        Workspace size in GB
  --enable-tf32         Enable TF32 precision
  --precision-constraints {obey,prefer,none}
                        Precision constraint mode
  --verbose             Enable verbose logging
```

## Workflow for Image Restoration Models

### Step 1: Build Baseline Engines

```bash
# Pure FP32 baseline
python mixed_precision_builder.py \
    --onnx model.onnx \
    --output model_fp32.trt \
    --default-precision fp32

# Pure FP16 for comparison
python mixed_precision_builder.py \
    --onnx model.onnx \
    --output model_fp16.trt \
    --default-precision fp16
```

### Step 2: Test and Identify Sensitive Layers

Run both engines on test images and compare outputs:

```python
import numpy as np
from PIL import Image

# Load test image
img = Image.open("test.png")
input_data = np.array(img).astype(np.float32) / 255.0

# Run both engines
output_fp32 = run_engine("model_fp32.trt", input_data)
output_fp16 = run_engine("model_fp16.trt", input_data)

# Compare
diff = np.abs(output_fp32 - output_fp16)
print(f"Max difference: {diff.max()}")
print(f"Mean difference: {diff.mean()}")

# Visualize
Image.fromarray((diff * 255).astype(np.uint8)).save("diff.png")
```

### Step 3: Iteratively Build Mixed Precision

Start with FP32 default and gradually add FP16 layers:

```yaml
# Iteration 1: Conservative (only early layers in FP16)
default_precision: fp32
fp16_layers:
  - /model/conv1/Conv
  - /model/conv2/Conv

# Iteration 2: Moderate (more layers in FP16)
default_precision: fp32
fp16_layers:
  - /model/conv1/Conv
  - /model/conv2/Conv
  - /model/conv3/Conv
  - /model/conv4/Conv

# Iteration 3: Aggressive (most layers in FP16)
default_precision: fp32
fp32_layers:  # Specify only sensitive layers
  - /model/output/Conv
  - /model/attention/MatMul
```

### Step 4: Validate Each Iteration

```bash
# Build engine
python mixed_precision_builder.py \
    --onnx model.onnx \
    --output model_iter1.trt \
    --config config_iter1.yaml

# Test quality
python test_engine.py model_iter1.trt test_images/

# Benchmark performance
trtexec --loadEngine=model_iter1.trt --iterations=100
```

## Best Practices

### 1. Layer Selection Guidelines

**Keep in FP32** (sensitive layers):
- Output/reconstruction layers
- Attention mechanisms
- Normalization layers (if sensitive)
- Upsampling layers
- Layers with small activation ranges

**Safe for FP16** (performance layers):
- Early convolution layers
- Downsampling layers
- Most activation functions
- Pooling layers
- Layers with large activation ranges

### 2. Validation Metrics

For image restoration, check:
- **PSNR** (Peak Signal-to-Noise Ratio): > 40 dB is good
- **SSIM** (Structural Similarity): > 0.95 is good
- **Visual inspection**: No visible artifacts
- **Max pixel difference**: < 5/255 is acceptable

### 3. Performance Targets

Aim for:
- **70-90% of layers in FP16** for good speedup
- **Compute-intensive layers in FP16** (convolutions, matmuls)
- **Critical path layers in FP32** (output, attention)

### 4. Debugging Tips

If results differ from FP32:
1. Check layer-by-layer outputs
2. Verify precision constraints are obeyed
3. Disable TF32 (`enable_tf32: false`)
4. Use `--verbose` to see layer assignments
5. Compare with pure FP32 engine

## Troubleshooting

### Issue: "No implementation found for layer X"

**Solution**: Some layers may not support FP16 on your GPU. Use `prefer` instead of `obey`:

```yaml
precision_constraints: prefer
```

### Issue: No performance improvement

**Solution**: Ensure enough compute-intensive layers are in FP16:

```bash
# Check layer precisions in built engine
trtexec --loadEngine=model.trt --profilingVerbosity=detailed
```

### Issue: Results differ from FP32

**Solution**: Add more layers to `fp32_layers` list:

```yaml
fp32_layers:
  - /model/output/Conv
  - /model/attention/MatMul
  - /model/norm/InstanceNormalization
```

## Requirements

```bash
pip install tensorrt numpy pyyaml
```

## Related Documentation

- [Mixed Precision Guide](../documents/mixed_precision_guide.md) - Comprehensive guide
- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [TensorRT Python API](https://docs.nvidia.com/deeplearning/tensorrt/api/python_api/)

## Support

For issues related to this tool:
1. Check the [Mixed Precision Guide](../documents/mixed_precision_guide.md)
2. Review [TensorRT documentation](https://docs.nvidia.com/deeplearning/tensorrt/)
3. Open an issue on [TensorRT GitHub](https://github.com/NVIDIA/TensorRT/issues)

## License

Apache 2.0 - See [LICENSE](../LICENSE) file for details.
