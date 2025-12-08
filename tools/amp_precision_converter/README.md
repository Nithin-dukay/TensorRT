# AMP-Aware TensorRT FP16 Converter

**Solution for GitHub Issue [#4662](https://github.com/NVIDIA/TensorRT/issues/4662)**

A tool to safely convert ONNX FP32 models to TensorRT FP16 engines by analyzing PyTorch AMP (Automatic Mixed Precision) training patterns and applying appropriate precision constraints to prevent numerical overflow.

## Table of Contents

- [Problem Statement](#problem-statement)
- [Solution Overview](#solution-overview)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Usage](#usage)
  - [Command-Line Interface](#command-line-interface)
  - [Python API](#python-api)
- [How It Works](#how-it-works)
- [Examples](#examples)
- [Best Practices](#best-practices)
- [Troubleshooting](#troubleshooting)
- [FAQ](#faq)

## Problem Statement

When converting ONNX FP32 models to TensorRT FP16 engines, numerical overflow can occur during inference, especially for models trained using PyTorch's Automatic Mixed Precision (AMP). This happens because:

1. **During AMP training**, PyTorch automatically keeps certain operations in FP32 for numerical stability (e.g., LayerNorm, Softmax, exponentials)
2. **During TensorRT FP16 conversion**, all operations are converted to FP16 by default for performance
3. **The mismatch** causes operations that were FP32 during training to overflow in FP16 during inference

Simply keeping classical layers like Softmax, LayerNorm, and Sigmoid in FP32 may not be sufficient, as the specific operations requiring FP32 depend on your model architecture and training configuration.

## Solution Overview

This tool provides an **automated way** to:

1. ✅ Analyze ONNX models to identify precision-sensitive operations
2. ✅ Generate TensorRT network postprocessing scripts with appropriate precision constraints
3. ✅ Ensure operations that were FP32 during AMP training remain FP32 in TensorRT
4. ✅ Maintain performance by allowing safe operations to use FP16
5. ✅ Provide detailed reports on precision assignments

## Installation

### Prerequisites

```bash
# Required
pip install onnx tensorrt

# For examples and validation
pip install torch polygraphy --extra-index-url https://pypi.ngc.nvidia.com
```

### Install the Tool

```bash
cd tools/amp_precision_converter
chmod +x amp_to_trt_precision.py
```

## Quick Start

### 1. Analyze Your ONNX Model

```bash
python amp_to_trt_precision.py \
    --onnx-model your_model.onnx \
    --output-script trt_precision_constraints.py \
    --report precision_report.json
```

This generates:
- `trt_precision_constraints.py`: TensorRT network postprocessing script
- `precision_report.json`: Detailed analysis of precision assignments

### 2. Build TensorRT FP16 Engine with Constraints

```bash
polygraphy run your_model.onnx \
    --trt --fp16 \
    --precision-constraints obey \
    --trt-network-postprocess-script trt_precision_constraints.py \
    --save-engine model_fp16.engine
```

### 3. Validate Accuracy

```bash
polygraphy run your_model.onnx \
    --onnxrt \
    --trt --fp16 \
    --precision-constraints obey \
    --trt-network-postprocess-script trt_precision_constraints.py \
    --atol 1e-2 --rtol 1e-2
```

## Usage

### Command-Line Interface

#### Basic Usage

```bash
python amp_to_trt_precision.py \
    --onnx-model MODEL.onnx \
    --output-script SCRIPT.py
```

#### Advanced Options

```bash
python amp_to_trt_precision.py \
    --onnx-model model.onnx \
    --output-script trt_precision.py \
    --precision-constraints obey \
    --report precision_report.json \
    --add-fp32-ops Gelu Swish Mish \
    --remove-fp32-ops Sigmoid
```

**Arguments:**

- `--onnx-model`: Path to ONNX model file (required)
- `--output-script`: Path to save TensorRT network postprocessing script (required)
- `--precision-constraints`: Constraint mode - `obey` (strict), `prefer` (best effort), or `none` (default: `obey`)
- `--report`: Path to save detailed precision analysis report (JSON)
- `--add-fp32-ops`: Additional operation types to keep in FP32
- `--remove-fp32-ops`: Operation types to allow in FP16 (use with caution!)
- `--pytorch-trace`: Path to PyTorch AMP trace file (alternative to ONNX analysis)

### Python API

#### Basic Usage

```python
from amp_to_trt_precision import AMPPrecisionAnalyzer

# Create analyzer
analyzer = AMPPrecisionAnalyzer()

# Analyze ONNX model
precision_map = analyzer.analyze_onnx_model("model.onnx")

# Generate TensorRT network script
analyzer.generate_trt_network_script(
    "trt_precision.py",
    precision_constraints='obey'
)

# Generate detailed report
analyzer.generate_precision_report("report.json")
```

#### Custom Operations

```python
from amp_to_trt_precision import AMPPrecisionAnalyzer

analyzer = AMPPrecisionAnalyzer()

# Add custom operations to FP32 list
analyzer.add_custom_fp32_ops(['Gelu', 'Swish', 'Mish'])

# Remove operations from FP32 list (if safe for your model)
analyzer.remove_fp32_ops(['Sigmoid'])

# Analyze and generate
analyzer.analyze_onnx_model("model.onnx")
analyzer.generate_trt_network_script("trt_precision.py")
```

## How It Works

### 1. Default FP32 Operations

The tool automatically keeps these operation types in FP32 by default:

**Normalization Operations:**
- LayerNorm, BatchNorm, InstanceNorm, GroupNorm

**Activation Functions with Exponentials:**
- Softmax, LogSoftmax, Sigmoid, Tanh

**Mathematical Operations (prone to overflow/underflow):**
- Exp, Log, Sqrt, Pow, Reciprocal

**Reduction Operations:**
- ReduceSum, ReduceMean, ReduceL2

**Attention Operations:**
- Attention, MultiHeadAttention

### 2. Analysis Process

```
ONNX Model → Analyze Operations → Identify Precision-Sensitive Ops
                                          ↓
                                  Generate Constraints
                                          ↓
                          TensorRT Network Script
                                          ↓
                          Apply During Engine Build
```

### 3. TensorRT Integration

The generated script is used with Polygraphy's `--trt-network-postprocess-script` option:

```python
def postprocess(network):
    """Apply precision constraints to TensorRT network."""
    for layer in network:
        if layer.name in fp32_layers:
            layer.precision = trt.float32
            layer.set_output_type(0, trt.float32)
```

### 4. Precision Constraint Modes

- **`obey`** (Recommended): TensorRT must respect precision constraints
- **`prefer`**: TensorRT prefers constraints but may ignore if no implementation exists
- **`none`**: Constraints are hints only

## Examples

### Example 1: Complete Workflow

See [`examples/complete_example.py`](examples/complete_example.py) for a full end-to-end example including:
- PyTorch model definition with precision-sensitive operations
- ONNX export
- Precision analysis
- TensorRT engine building
- Accuracy validation

Run it:
```bash
cd examples
python complete_example.py
```

### Example 2: Quick Start API

See [`examples/quick_start.py`](examples/quick_start.py) for quick API usage examples.

Run it:
```bash
cd examples
python quick_start.py
```

## Best Practices

### 1. Start with Default Settings

The default FP32 operation list covers most common cases:

```bash
python amp_to_trt_precision.py \
    --onnx-model model.onnx \
    --output-script trt_precision.py
```

### 2. Validate Accuracy

Always compare TensorRT FP16 output against ONNX Runtime FP32:

```bash
polygraphy run model.onnx --onnxrt --trt --fp16 \
    --precision-constraints obey \
    --trt-network-postprocess-script trt_precision.py \
    --atol 1e-2 --rtol 1e-2
```

### 3. Iterative Refinement

If accuracy is still insufficient:

1. **Check the precision report** to see which operations are FP16
2. **Add specific operations** to the FP32 list:
   ```bash
   --add-fp32-ops Gelu Swish Add
   ```
3. **Re-validate** accuracy

### 4. Performance Optimization

If performance is critical and accuracy is acceptable:

1. **Identify safe operations** that can use FP16
2. **Remove them from FP32 list** (carefully!):
   ```bash
   --remove-fp32-ops Sigmoid Tanh
   ```
3. **Re-validate** accuracy

### 5. Use Precision Constraints

Always use `--precision-constraints obey` to ensure constraints are respected:

```bash
polygraphy run model.onnx --trt --fp16 \
    --precision-constraints obey \
    --trt-network-postprocess-script trt_precision.py
```

## Troubleshooting

### Issue: Numerical Overflow Still Occurs

**Solution:**
1. Check the precision report to identify FP16 operations
2. Add more operations to the FP32 list:
   ```bash
   --add-fp32-ops Add Sub Mul Div
   ```
3. Consider using `--precision-constraints obey` instead of `prefer`

### Issue: Poor Performance

**Solution:**
1. Review the precision report to see how many layers are FP32
2. Profile your model to identify performance bottlenecks
3. Carefully remove non-critical operations from FP32 list
4. Validate accuracy after each change

### Issue: TensorRT Build Fails

**Solution:**
1. Verify ONNX model is valid: `polygraphy inspect model model.onnx`
2. Try `--precision-constraints prefer` instead of `obey`
3. Check TensorRT version compatibility
4. Review TensorRT logs for specific layer issues

### Issue: Accuracy Validation Fails

**Solution:**
1. Increase tolerance: `--atol 1e-1 --rtol 1e-1`
2. Add more operations to FP32 list
3. Check if model has custom operations requiring special handling
4. Compare layer-by-layer outputs to identify problematic layers

## FAQ

### Q: Which operations should always be FP32?

**A:** Generally, these operations are sensitive to precision:
- Normalization layers (LayerNorm, BatchNorm)
- Softmax and LogSoftmax
- Exponential and logarithm operations
- Operations that accumulate values (ReduceSum, ReduceMean)

### Q: Can I use this with models not trained with AMP?

**A:** Yes! The tool identifies precision-sensitive operations regardless of training method. However, it's especially useful for AMP-trained models where the precision mismatch is most problematic.

### Q: What's the performance impact of FP32 constraints?

**A:** The impact depends on your model:
- **Minimal impact**: If only a few operations are FP32 (e.g., LayerNorm, Softmax)
- **Moderate impact**: If many operations are FP32
- **Best practice**: Start with safety (more FP32), then optimize

### Q: How do I know if my model needs this tool?

**A:** You need this tool if:
- ✅ Your model was trained with PyTorch AMP
- ✅ You're converting to TensorRT FP16
- ✅ You're experiencing numerical issues or accuracy degradation
- ✅ You want to ensure safe FP16 conversion

### Q: Can I manually edit the generated script?

**A:** Yes! The generated script is human-readable Python. You can:
- Add/remove layers from the FP32 list
- Add custom logic for specific layers
- Modify precision constraints dynamically

### Q: What if my model has custom operations?

**A:** Use `--add-fp32-ops` to specify custom operation types:
```bash
--add-fp32-ops MyCustomOp AnotherCustomOp
```

## Related Resources

- [TensorRT Developer Guide - Reduced Precision](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#reduced-precision)
- [Polygraphy - Adding Precision Constraints](../Polygraphy/examples/cli/run/08_adding_precision_constraints/)
- [PyTorch AMP Documentation](https://pytorch.org/docs/stable/amp.html)
- [GitHub Issue #4662](https://github.com/NVIDIA/TensorRT/issues/4662)

## Contributing

Contributions are welcome! Please see [CONTRIBUTING.md](../../CONTRIBUTING.md) for guidelines.

## License

This tool is part of TensorRT OSS and is licensed under Apache 2.0. See [LICENSE](../../LICENSE) for details.

## Support

For issues and questions:
- Open an issue on [GitHub](https://github.com/NVIDIA/TensorRT/issues)
- Refer to [TensorRT Documentation](https://docs.nvidia.com/deeplearning/tensorrt/)
- Join the [TensorRT Discussion Forum](https://devtalk.nvidia.com/default/board/304/tensorrt/)
