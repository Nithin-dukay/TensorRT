# Solution for GitHub Issue #4616: How to Use Polygraphy Debug Precision

## Problem Statement

When using Polygraphy to debug mixed precision with the command:
```bash
polygraphy debug precision model.onnx --mode bisect --fp16 --no-remove-intermediate \
  --check polygraphy run polygraphy_debug.engine --trt --load-inputs net_input.json \
  --load-outputs onnx_res.json --atol 1e-3 --rtol 1e-3
```

The tool outputs:
```
[I] To achieve acceptable accuracy, try running the first 1301 layer(s) in higher precision
```

However, users cannot determine:
1. Which specific layers these are
2. How to map them to ONNX nodes
3. What layer names and types need higher precision

## Solution Overview

The enhanced `polygraphy debug precision` tool now provides:

1. **Detailed layer information display** - Shows layer names, types, and tensor information
2. **Layer mapping JSON file** - Complete layer details saved for easy reference
3. **ONNX node mapping** - Layer names correspond to ONNX node names
4. **Enhanced logging** - Better visibility during the debug process

## New Features

### 1. Automatic Layer Information File

A JSON file (`layer_info.json` by default) is automatically created containing:
- Complete list of all layers in the network
- Layer index, name, type
- Input/output tensor names, shapes, and data types
- Precision settings

### 2. Enhanced Output Display

After finding the optimal configuration, the tool displays:
- Summary of layers needing higher precision
- First 10 layers with detailed information (name, type, inputs, outputs)
- Reference to the saved layer info file

### 3. New Command-Line Option

```bash
--save-layer-info <path>
```
Specify a custom path for the layer information JSON file (default: `layer_info.json`)

## Usage Examples

### Basic Usage (Same as Before)

```bash
polygraphy debug precision model.onnx --mode bisect --fp16 \
  --check polygraphy run polygraphy_debug.engine --trt \
  --load-inputs net_input.json --load-outputs onnx_res.json \
  --atol 1e-3 --rtol 1e-3
```

**New Output:**
```
[I] To achieve acceptable accuracy, try running the first 1301 layer(s) in higher precision

================================================================================
Layer Details (showing first 10 layers that need higher precision):
================================================================================

[1] Layer Index: 0
    Name: Conv_0
    Type: LayerType.CONVOLUTION
    Inputs: input
    Outputs: Conv_0_output

[2] Layer Index: 1
    Name: Relu_1
    Type: LayerType.ACTIVATION
    Inputs: Conv_0_output
    Outputs: Relu_1_output

[3] Layer Index: 2
    Name: Conv_2
    Type: LayerType.CONVOLUTION
    Inputs: Relu_1_output
    Outputs: Conv_2_output

... and 1298 more layer(s)
================================================================================

Complete layer mapping saved to: layer_info.json
Use this file to identify ONNX nodes and configure layer precisions.
```

### Custom Layer Info Path

```bash
polygraphy debug precision model.onnx --mode bisect --fp16 \
  --save-layer-info my_layers.json \
  --check polygraphy run polygraphy_debug.engine --trt \
  --load-inputs net_input.json --load-outputs onnx_res.json \
  --atol 1e-3 --rtol 1e-3
```

## Layer Information JSON Format

The generated JSON file has the following structure:

```json
{
  "total_layers": 1500,
  "usage_note": "Use 'name' field to map TensorRT layers to ONNX nodes. Layer names typically correspond to ONNX node names or output tensor names.",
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
          "name": "Conv_0_output",
          "shape": "(1, 64, 112, 112)",
          "dtype": "DataType.FLOAT"
        }
      ],
      "precision_is_set": false,
      "precision": "default"
    },
    {
      "index": 1,
      "name": "Relu_1",
      "type": "LayerType.ACTIVATION",
      "inputs": [
        {
          "name": "Conv_0_output",
          "shape": "(1, 64, 112, 112)",
          "dtype": "DataType.FLOAT"
        }
      ],
      "outputs": [
        {
          "name": "Relu_1_output",
          "shape": "(1, 64, 112, 112)",
          "dtype": "DataType.FLOAT"
        }
      ],
      "precision_is_set": false,
      "precision": "default"
    }
  ]
}
```

## How to Map TensorRT Layers to ONNX Nodes

### Method 1: Using Layer Names

1. Open the generated `layer_info.json` file
2. Look at the `name` field for each layer
3. The layer name typically corresponds to:
   - ONNX node name (e.g., "Conv_0", "Relu_1")
   - ONNX output tensor name
   - Custom names set during model export

### Method 2: Using Tensor Names

1. Check the `inputs` and `outputs` fields in the JSON
2. Match tensor names with your ONNX model's intermediate tensors
3. Use tools like Netron to visualize ONNX model and find matching tensors

### Method 3: Using Layer Types and Sequence

1. Note the `type` field (e.g., "LayerType.CONVOLUTION")
2. Match the sequence of operations with your ONNX model
3. Use the layer index to track position in the network

## Applying the Results

Once you've identified which layers need higher precision:

### Option 1: Using TensorRT API

```python
import tensorrt as trt

# During network construction
for layer_idx in range(1301):  # First 1301 layers
    layer = network.get_layer(layer_idx)
    layer.precision = trt.float32
    layer.set_output_type(0, trt.float32)
```

### Option 2: Using Polygraphy's SetLayerPrecisions

```python
from polygraphy.backend.trt import SetLayerPrecisions

# Create a dictionary mapping layer names to precisions
layer_precisions = {}
for layer_idx in range(1301):
    layer_name = f"layer_{layer_idx}"  # Use actual names from layer_info.json
    layer_precisions[layer_name] = trt.float32

# Apply during engine building
network = SetLayerPrecisions(network, layer_precisions)
```

### Option 3: Modify ONNX Model

Use the layer names to identify corresponding ONNX nodes and:
1. Add precision hints in the ONNX model
2. Use ONNX GraphSurgeon to modify node attributes
3. Export with specific precision settings

## Tips and Best Practices

1. **Start with the JSON file**: Always review `layer_info.json` first to understand your network structure

2. **Use verbose logging**: Add `-v` or `-vv` flags to see more details during debugging:
   ```bash
   polygraphy debug precision model.onnx --mode bisect --fp16 -v \
     --check ...
   ```

3. **Visualize your ONNX model**: Use Netron (https://netron.app) to visualize the ONNX model and match layer names

4. **Check tensor names**: If layer names are unclear, use input/output tensor names to identify layers

5. **Iterate if needed**: If the suggested layers don't fully resolve the issue, try:
   - Running a few more layers in higher precision
   - Using `--mode linear` for more granular control
   - Checking specific layer types that are precision-sensitive

## Troubleshooting

### Layer names are `<unnamed_layer_X>`

Some models don't have explicit layer names. In this case:
- Use the layer index and type to identify layers
- Match the sequence of operations with your model architecture
- Use tensor names (inputs/outputs) for identification

### Cannot find corresponding ONNX nodes

- Check if layer names match ONNX output tensor names instead of node names
- Use the layer type and position to manually map layers
- Consider that TensorRT may fuse or optimize layers differently than ONNX

### Too many layers need higher precision

- Review the layer types - some operations are more precision-sensitive
- Consider using mixed precision more selectively
- Check if the accuracy requirements (atol/rtol) are too strict

## Version Information

- **TensorRT Version**: 8.5.1 and later
- **Polygraphy Version**: 0.49.0 and later
- **Enhancement**: Added in response to GitHub Issue #4616

## Additional Resources

- [Polygraphy Documentation](https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy)
- [TensorRT Mixed Precision Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#mixed-precision)
- [ONNX Model Visualization with Netron](https://netron.app)
