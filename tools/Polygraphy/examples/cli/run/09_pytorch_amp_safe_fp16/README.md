# Safe TensorRT FP16 Conversion Based on PyTorch AMP Training

## Introduction

When converting ONNX models trained with PyTorch Automatic Mixed Precision (AMP) to TensorRT with FP16 optimizations, numerical overflow can occur if certain operations that ran in FP32 during training are executed in FP16 during inference. This example demonstrates how to safely convert such models by preserving the precision constraints learned during AMP training.

### The Problem

PyTorch AMP automatically determines which operations should run in FP32 vs FP16 based on numerical stability requirements. However, when you export the model to ONNX (which is typically FP32) and then convert to TensorRT with `--fp16`, TensorRT has no knowledge of which operations were kept in FP32 during AMP training. This can lead to:

- **Numerical overflow**: Operations that produce large intermediate values (e.g., attention scores, normalization statistics) may overflow the FP16 range (max ~65,504)
- **Accuracy degradation**: Operations sensitive to precision (e.g., Softmax, LayerNorm, Exp, Log) may produce incorrect results
- **NaN/Inf values**: Extreme cases can result in NaN or infinity values propagating through the network

### The Solution

This example provides tools to:

1. **Extract precision information** from PyTorch models trained with AMP
2. **Apply precision constraints** to TensorRT networks based on this information
3. **Ensure safe FP16 conversion** while maintaining the accuracy of AMP training

## Files in This Example

- **`extract_amp_precision.py`**: Utility to trace PyTorch model execution with AMP and extract which operations should run in FP32
- **`apply_amp_constraints.py`**: TensorRT network postprocessing script that applies precision constraints
- **`example_model.py`**: Sample PyTorch models demonstrating precision-sensitive operations
- **`run_example.sh`**: Complete end-to-end example script
- **`README.md`**: This documentation

## Quick Start

### Prerequisites

```bash
# Install required packages
pip install torch onnx tensorrt polygraphy
```

### Running the Complete Example

```bash
# Run the automated example
./run_example.sh
```

This will:
1. Create a sample PyTorch model with precision-sensitive operations
2. Export it to ONNX
3. Extract AMP precision constraints
4. Compare TensorRT FP16 with and without constraints
5. Demonstrate the accuracy improvement

## Step-by-Step Usage

### Step 1: Train Your Model with PyTorch AMP

```python
import torch
from torch.cuda.amp import autocast, GradScaler

model = YourModel()
optimizer = torch.optim.Adam(model.parameters())
scaler = GradScaler()

for data, target in dataloader:
    optimizer.zero_grad()
    
    # Use autocast for mixed precision training
    with autocast():
        output = model(data)
        loss = criterion(output, target)
    
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
```

### Step 2: Export Your Model to ONNX

```python
import torch

model.eval()
dummy_input = torch.randn(1, 3, 224, 224)

torch.onnx.export(
    model,
    dummy_input,
    "model.onnx",
    opset_version=13,
    input_names=['input'],
    output_names=['output']
)
```

### Step 3: Extract AMP Precision Constraints

Create a Python script that defines your model (e.g., `my_model.py`):

```python
import torch
import torch.nn as nn

def create_model():
    # Return your model instance
    return YourModel()
```

Then extract the precision constraints:

```bash
python3 extract_amp_precision.py \
    --model my_model.py \
    --onnx model.onnx \
    --output amp_precision_constraints.json \
    --input-shape 1 3 224 224
```

This will create `amp_precision_constraints.json` containing information about which operations should run in FP32.

### Step 4: Convert to TensorRT with Constraints

#### Option A: Using Polygraphy CLI

```bash
polygraphy run model.onnx \
    --trt --fp16 \
    --precision-constraints obey \
    --trt-network-postprocess-script apply_amp_constraints.py \
    --onnxrt \
    --atol 1e-3 --rtol 1e-3
```

#### Option B: Using Polygraphy Python API

```python
from polygraphy.backend.trt import (
    CreateConfig,
    TrtRunner,
    engine_from_network,
    network_from_onnx_path,
    NetworkFromOnnxPath
)

# Import the postprocessing function
from apply_amp_constraints import postprocess

# Build engine with constraints
engine = engine_from_network(
    NetworkFromOnnxPath("model.onnx", strongly_typed=False),
    config=CreateConfig(
        fp16=True,
        precision_constraints="obey"
    ),
    network_postprocess=postprocess
)

# Run inference
with TrtRunner(engine) as runner:
    outputs = runner.infer({"input": input_data})
```

#### Option C: Manual TensorRT Python API

```python
import tensorrt as trt
from apply_amp_constraints import postprocess

# Create builder and network
builder = trt.Builder(trt.Logger(trt.Logger.WARNING))
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
parser = trt.OnnxParser(network, trt.Logger(trt.Logger.WARNING))

# Parse ONNX
with open("model.onnx", "rb") as f:
    parser.parse(f.read())

# Apply AMP-based constraints
postprocess(network, "amp_precision_constraints.json")

# Build engine
config = builder.create_builder_config()
config.set_flag(trt.BuilderFlag.FP16)
config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)

engine = builder.build_serialized_network(network, config)
```

## Understanding the Precision Constraints File

The `amp_precision_constraints.json` file has the following structure:

```json
{
  "node_constraints": {
    "specific_node_name": "fp32"
  },
  "op_type_constraints": {
    "Softmax": "fp32",
    "ReduceMean": "fp32",
    "Sqrt": "fp32",
    "Div": "fp32"
  },
  "pytorch_op_map": {
    "LayerNorm": "fp32",
    "Softmax": "fp32"
  }
}
```

- **`node_constraints`**: Constraints for specific nodes by name
- **`op_type_constraints`**: Constraints for all nodes of a given ONNX operation type
- **`pytorch_op_map`**: Original PyTorch operation types and their required precision

## Common Operations That Need FP32

Based on PyTorch AMP's default behavior and numerical stability requirements, the following operations commonly need FP32 precision:

### Normalization Operations
- **LayerNorm**: Involves mean, variance, sqrt, and division operations
- **BatchNorm**: Similar numerical sensitivity
- **GroupNorm**: Similar to LayerNorm
- **InstanceNorm**: Similar to LayerNorm

### Softmax and Related
- **Softmax**: Exponentials can overflow in FP16
- **LogSoftmax**: Combines log and softmax, both sensitive
- **Exp**: Can easily overflow FP16 range
- **Log**: Sensitive to small values

### Reduction Operations
- **ReduceMean**: Accumulation can lose precision
- **ReduceSum**: Can overflow with many elements
- **ReduceProd**: Can overflow or underflow

### Mathematical Operations
- **Sqrt**: Sensitive to precision
- **Div**: Division by small numbers can be unstable
- **Pow**: Can produce very large or small values
- **Reciprocal**: Sensitive to small values

### Attention Mechanisms
- **Scaled Dot-Product Attention**: Combines matmul, division, and softmax
- **Query-Key multiplication**: Can produce large values
- **Attention score computation**: Softmax over potentially large values

## Troubleshooting

### Issue: Accuracy still degraded after applying constraints

**Solution 1**: Check if all sensitive operations are constrained

```bash
# Inspect the TensorRT network to see which layers are using FP16
polygraphy inspect model model.onnx --mode=full
```

**Solution 2**: Manually add more operations to the constraints

Edit `amp_precision_constraints.json` and add more operation types:

```json
{
  "op_type_constraints": {
    "Softmax": "fp32",
    "ReduceMean": "fp32",
    "Sqrt": "fp32",
    "Div": "fp32",
    "Add": "fp32",  // Add more as needed
    "Mul": "fp32"
  }
}
```

**Solution 3**: Use the precision debugging tool

```bash
polygraphy debug precision model.onnx \
    --fp16 \
    --check polygraphy run model.onnx --onnxrt
```

This will automatically find which layers need FP32 precision.

### Issue: Model runs slower than expected

**Possible cause**: Too many operations constrained to FP32

**Solution**: Review the constraints and remove operations that don't need FP32:

1. Start with minimal constraints (only Softmax, LayerNorm, etc.)
2. Gradually add more if accuracy is insufficient
3. Use `--precision-constraints prefer` instead of `obey` to allow TensorRT more flexibility

### Issue: NaN or Inf values in output

**Possible cause**: Some operations still overflowing in FP16

**Solution**: Check for NaN/Inf in intermediate outputs:

```bash
polygraphy run model.onnx \
    --trt --fp16 \
    --precision-constraints obey \
    --trt-network-postprocess-script apply_amp_constraints.py \
    --onnx-outputs mark all \
    --validate
```

This will check all intermediate outputs for NaN/Inf values.

### Issue: Extract script doesn't capture all AMP behavior

**Possible cause**: The tracing approach may not capture all dynamic behavior

**Solution**: Manually specify known sensitive operations:

```python
# In apply_amp_constraints.py, modify get_default_constraints()
def get_default_constraints():
    return {
        "op_type_constraints": {
            # Add your known sensitive operations
            "Softmax": "fp32",
            "LayerNorm": "fp32",
            # ... add more
        }
    }
```

## Advanced Usage

### Custom Precision Constraints

You can manually create or modify the constraints file:

```python
import json

constraints = {
    "op_type_constraints": {
        "Softmax": "fp32",
        "LayerNorm": "fp32",
        # Add custom constraints
        "MyCustomOp": "fp32"
    },
    "node_constraints": {
        # Constrain specific nodes by name
        "attention_layer_1": "fp32",
        "output_projection": "fp32"
    }
}

with open("custom_constraints.json", "w") as f:
    json.dump(constraints, f, indent=2)
```

### Using with Different Precision Modes

```bash
# Prefer constraints but allow TensorRT to override if necessary
polygraphy run model.onnx --trt --fp16 \
    --precision-constraints prefer \
    --trt-network-postprocess-script apply_amp_constraints.py

# Strictly obey constraints (recommended for accuracy)
polygraphy run model.onnx --trt --fp16 \
    --precision-constraints obey \
    --trt-network-postprocess-script apply_amp_constraints.py
```

### Combining with INT8 Quantization

```bash
# Use FP16 with AMP constraints and INT8 for other layers
polygraphy run model.onnx --trt --fp16 --int8 \
    --precision-constraints obey \
    --trt-network-postprocess-script apply_amp_constraints.py \
    --calibration-cache calibration.cache
```

## Performance Considerations

### Impact on Performance

- **FP32 operations**: ~2x slower than FP16 on modern GPUs
- **Memory bandwidth**: FP32 uses 2x the memory bandwidth of FP16
- **Typical overhead**: 10-30% performance reduction compared to full FP16

### Optimization Tips

1. **Minimize FP32 operations**: Only constrain operations that truly need it
2. **Use layer fusion**: TensorRT can fuse FP32 and FP16 operations efficiently
3. **Profile your model**: Use `trtexec` or `nsys` to identify bottlenecks
4. **Consider INT8**: For less sensitive operations, INT8 can be faster than FP16

### Benchmarking

```bash
# Benchmark full FP16 (may have accuracy issues)
trtexec --onnx=model.onnx --fp16 --avgRuns=100

# Benchmark FP16 with AMP constraints (recommended)
polygraphy run model.onnx --trt --fp16 \
    --precision-constraints obey \
    --trt-network-postprocess-script apply_amp_constraints.py \
    --save-engine model_amp.engine

trtexec --loadEngine=model_amp.engine --avgRuns=100
```

## Related Resources

- [PyTorch Automatic Mixed Precision](https://pytorch.org/docs/stable/amp.html)
- [TensorRT Reduced Precision](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#reduced-precision)
- [Polygraphy Precision Debugging](../../how-to/work_with_reduced_precision.md)
- [TensorRT Python API](https://docs.nvidia.com/deeplearning/tensorrt/api/python_api/)

## See Also

- [Adding Precision Constraints](../08_adding_precision_constraints/) - Manual precision constraint examples
- [Debugging TensorRT Accuracy](../../../../how-to/debug_accuracy.md) - General accuracy debugging guide
- [Working with Reduced Precision](../../../../how-to/work_with_reduced_precision.md) - Comprehensive precision guide

## Contributing

If you find issues or have improvements for this example, please contribute to the TensorRT repository:
- [TensorRT GitHub](https://github.com/NVIDIA/TensorRT)
- [Contributing Guide](../../../../../../CONTRIBUTING.md)
