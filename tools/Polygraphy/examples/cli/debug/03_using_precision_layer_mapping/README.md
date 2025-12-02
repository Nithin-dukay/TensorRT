# Using Layer Mapping with `debug precision`

## Introduction

This example demonstrates how to use the enhanced `polygraphy debug precision` tool to identify which layers need higher precision and map them to ONNX nodes.

## Running the Example

### Step 1: Run Debug Precision with Layer Mapping

```bash
polygraphy debug precision model.onnx \
    --mode bisect \
    --fp16 \
    --save-layer-info layer_mapping.json \
    --check polygraphy run polygraphy_debug.engine \
        --trt \
        --load-inputs inputs.json \
        --load-outputs expected_outputs.json \
        --atol 1e-3 \
        --rtol 1e-3
```

### Step 2: Review the Output

The tool will display detailed information about layers that need higher precision:

```
[I] To achieve acceptable accuracy, try running the first 1301 layer(s) in higher precision

================================================================================
LAYER DETAILS - Layers that need higher precision:
================================================================================

Layer 0: Conv_0
  Type: LayerType.CONVOLUTION
  Inputs: 1 tensor(s)
    - input (1, 3, 224, 224) [DataType.FLOAT]
  Outputs: 1 tensor(s)
    - conv_output (1, 64, 112, 112) [DataType.FLOAT]

Layer 1: Relu_1
  Type: LayerType.ACTIVATION
  Inputs: 1 tensor(s)
    - conv_output (1, 64, 112, 112) [DataType.FLOAT]
  Outputs: 1 tensor(s)
    - relu_output (1, 64, 112, 112) [DataType.FLOAT]

... (more layers)

================================================================================
Complete layer information saved to: layer_mapping.json
================================================================================
```

### Step 3: Use the Layer Mapping

The `layer_mapping.json` file contains complete information about all layers:

```json
{
  "total_layers": 1500,
  "layers": [
    {
      "index": 0,
      "name": "Conv_0",
      "type": "LayerType.CONVOLUTION",
      "inputs": [
        {
          "name": "input",
          "shape": "(1, 3, 224, 224)",
          "dtype": "DataType.FLOAT"
        }
      ],
      "outputs": [
        {
          "name": "conv_output",
          "shape": "(1, 64, 112, 112)",
          "dtype": "DataType.FLOAT"
        }
      ]
    }
  ]
}
```

## Using the Layer Information in Your Code

### Example 1: Configure Specific Layers by Name

```python
import tensorrt as trt
import json

# Load layer mapping
with open('layer_mapping.json', 'r') as f:
    layer_info = json.load(f)

# Get layers that need higher precision (e.g., first 1301)
layers_needing_fp32 = layer_info['layers'][:1301]
layer_names_fp32 = [layer['name'] for layer in layers_needing_fp32]

# Configure TensorRT network
builder = trt.Builder(trt.Logger(trt.Logger.WARNING))
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
parser = trt.OnnxParser(network, trt.Logger(trt.Logger.WARNING))

# Parse ONNX model
with open('model.onnx', 'rb') as model:
    parser.parse(model.read())

# Set layer precisions based on the mapping
for layer in network:
    if layer.name in layer_names_fp32:
        layer.precision = trt.float32
        # Optionally set output types
        for i in range(layer.num_outputs):
            layer.set_output_type(i, trt.float32)
        print(f"Set layer {layer.name} to FP32")
```

### Example 2: Configure Layers by Index

```python
import tensorrt as trt

# Based on the output: "first 1301 layers need higher precision"
num_layers_fp32 = 1301

# Configure TensorRT network
for i in range(num_layers_fp32):
    layer = network.get_layer(i)
    layer.precision = trt.float32
    print(f"Set layer {i}: {layer.name} to FP32")
```

### Example 3: Filter Layers by Type

```python
import json

# Load layer mapping
with open('layer_mapping.json', 'r') as f:
    layer_info = json.load(f)

# Find all convolution layers that need higher precision
conv_layers = [
    layer for layer in layer_info['layers'][:1301]
    if 'CONVOLUTION' in layer['type']
]

print(f"Found {len(conv_layers)} convolution layers needing FP32:")
for layer in conv_layers:
    print(f"  Layer {layer['index']}: {layer['name']}")
```

## Understanding the Output

### Layer Names and ONNX Nodes

The layer names in the output typically correspond to ONNX node names:
- `Conv_0` → ONNX Convolution node
- `Relu_1` → ONNX ReLU activation node
- `MatMul_45` → ONNX MatMul node

### Layer Types

Common layer types you'll see:
- `LayerType.CONVOLUTION` - Convolution operations
- `LayerType.ACTIVATION` - Activation functions (ReLU, Sigmoid, etc.)
- `LayerType.MATRIX_MULTIPLY` - Matrix multiplication
- `LayerType.ELEMENTWISE` - Element-wise operations (Add, Mul, etc.)
- `LayerType.POOLING` - Pooling operations
- `LayerType.SCALE` - Scaling operations

### Tensor Information

Each layer shows:
- **Input tensors**: Name, shape, and data type
- **Output tensors**: Name, shape, and data type

This helps you understand the data flow and identify specific operations.

## Tips and Best Practices

1. **Start with bisect mode**: It's faster than linear mode for large networks
2. **Save layer info**: Always use `--save-layer-info` for easy reference
3. **Review layer types**: Focus on operations known to be precision-sensitive (e.g., convolutions, matrix multiplications)
4. **Use tensor names**: If layer names don't match, use input/output tensor names to trace back to ONNX nodes
5. **Automate configuration**: Use the JSON file to generate configuration scripts

## Common Issues and Solutions

### Issue: Too many layers need higher precision

**Solution**: This might indicate a fundamental precision issue. Consider:
- Using a different quantization approach
- Checking if the model is suitable for lower precision
- Reviewing the tolerance thresholds (--atol, --rtol)

### Issue: Layer names are generic (e.g., "Layer_0")

**Solution**: Some ONNX models don't have meaningful node names. Use:
- Tensor names to identify operations
- Layer types to understand what each layer does
- ONNX visualization tools (like Netron) to map layers

### Issue: Cannot find corresponding ONNX node

**Solution**: 
- TensorRT may fuse multiple ONNX nodes into one layer
- Check the input/output tensor names to identify the operation
- Use `--onnx-outputs` to mark intermediate outputs for better tracking

## Further Reading

- [Polygraphy Debug Tool Documentation](../../README.md)
- [TensorRT Layer Precision API](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#layer-precision)
- [Mixed Precision in TensorRT](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#mixed-precision)
