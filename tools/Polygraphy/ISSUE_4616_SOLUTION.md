# Solution for GitHub Issue #4616: Layer Mapping in Polygraphy Debug Precision

## Problem Statement

When using `polygraphy debug precision` to identify layers that need higher precision (e.g., float32), the tool only outputs layer indices (e.g., "first 1301 layers") without providing:
- Layer names that correspond to ONNX nodes
- Layer types and operations
- Input/output tensor information

This makes it difficult for users to:
1. Identify which specific ONNX nodes correspond to the TensorRT layers
2. Configure layer precisions accurately in their models
3. Understand which operations need precision adjustments

## Solution Overview

The enhanced `polygraphy debug precision` tool now provides:

1. **Detailed Layer Information Display**: Shows layer names, types, and input tensors in the console output
2. **JSON Export Option**: Saves complete layer mapping to a file for easy reference
3. **ONNX Node Mapping**: Layer names typically correspond to ONNX node names, making it easy to identify nodes

## New Features

### 1. Enhanced Console Output

When the debug process completes, the tool now displays:
- The first 10 layers that need higher precision (as examples)
- Layer index, name, type, and input tensor names
- Total count of layers requiring higher precision

Example output:
```
[I] To achieve acceptable accuracy, try running the first 1301 layer(s) in higher precision

[I] Layers that need higher precision (showing first 10 of 1301):
[I]   [0] input_layer | Type: LayerType.INPUT | Inputs: 
[I]   [1] conv1 | Type: LayerType.CONVOLUTION | Inputs: input, conv1_weights
[I]   [2] relu1 | Type: LayerType.ACTIVATION | Inputs: conv1_output
[I]   [3] conv2 | Type: LayerType.CONVOLUTION | Inputs: relu1_output, conv2_weights
[I]   [4] batch_norm1 | Type: LayerType.SCALE | Inputs: conv2_output, bn_scale
[I]   [5] add1 | Type: LayerType.ELEMENTWISE | Inputs: batch_norm1_output, residual
[I]   [6] relu2 | Type: LayerType.ACTIVATION | Inputs: add1_output
[I]   [7] pool1 | Type: LayerType.POOLING | Inputs: relu2_output
[I]   [8] conv3 | Type: LayerType.CONVOLUTION | Inputs: pool1_output, conv3_weights
[I]   [9] relu3 | Type: LayerType.ACTIVATION | Inputs: conv3_output
[I]   ... and 1291 more layer(s)
```

### 2. JSON Layer Information Export

Use the `--save-layer-info` option to save detailed layer information to a JSON file:

```bash
polygraphy debug precision model.onnx \
    --mode bisect \
    --fp16 \
    --save-layer-info layer_info.json \
    --check polygraphy run polygraphy_debug.engine \
        --trt \
        --load-inputs net_input.json \
        --load-outputs onnx_res.json \
        --atol 1e-3 \
        --rtol 1e-3
```

The JSON file contains:
```json
{
  "total_layers": 2000,
  "usage_note": "Use the 'index' field to identify layers. The 'name' field often corresponds to ONNX node names.",
  "layers": [
    {
      "index": 0,
      "name": "input_layer",
      "type": "LayerType.INPUT",
      "input_names": [],
      "input_shapes": [],
      "input_dtypes": [],
      "output_names": ["input"],
      "output_shapes": ["(1, 3, 224, 224)"],
      "output_dtypes": ["DataType.FLOAT"]
    },
    {
      "index": 1,
      "name": "conv1",
      "type": "LayerType.CONVOLUTION",
      "input_names": ["input", "conv1_weights"],
      "input_shapes": ["(1, 3, 224, 224)", "(64, 3, 7, 7)"],
      "input_dtypes": ["DataType.FLOAT", "DataType.FLOAT"],
      "output_names": ["conv1_output"],
      "output_shapes": ["(1, 64, 112, 112)"],
      "output_dtypes": ["DataType.FLOAT"]
    }
  ]
}
```

## Usage Examples

### Basic Usage (Original Command)

```bash
polygraphy debug precision model.onnx \
    --mode bisect \
    --fp16 \
    --no-remove-intermediate \
    --check polygraphy run polygraphy_debug.engine \
        --trt \
        --load-inputs net_input.json \
        --load-outputs onnx_res.json \
        --atol 1e-3 \
        --rtol 1e-3
```

**Output**: Now includes detailed layer information in the console

### With Layer Information Export

```bash
polygraphy debug precision model.onnx \
    --mode bisect \
    --fp16 \
    --save-layer-info layer_mapping.json \
    --check polygraphy run polygraphy_debug.engine \
        --trt \
        --load-inputs net_input.json \
        --load-outputs onnx_res.json \
        --atol 1e-3 \
        --rtol 1e-3
```

**Output**: 
- Detailed layer information in console
- Complete layer mapping saved to `layer_mapping.json`
- Message indicating where the file was saved

### Using Linear Mode

```bash
polygraphy debug precision model.onnx \
    --mode linear \
    --fp16 \
    --save-layer-info layer_info.json \
    --check polygraphy run polygraphy_debug.engine \
        --trt \
        --load-inputs net_input.json \
        --load-outputs onnx_res.json \
        --atol 1e-3 \
        --rtol 1e-3
```

## How to Use the Layer Information

### 1. Identify Layers from Console Output

The console output shows the first 10 layers that need higher precision. Use the layer names to identify corresponding ONNX nodes.

### 2. Use the JSON File for Complete Mapping

Open the JSON file to see all layers. The layer names typically match ONNX node names, making it easy to:
- Identify which ONNX operations need higher precision
- Configure layer-specific precision settings
- Debug specific problematic layers

### 3. Configure Layer Precisions in TensorRT

Use the layer information to configure precisions in your TensorRT application:

```python
import tensorrt as trt

# Load the layer info JSON
import json
with open('layer_info.json', 'r') as f:
    layer_data = json.load(f)

# During network building
for layer_info in layer_data['layers'][:1301]:  # First 1301 layers
    layer_name = layer_info['name']
    # Find and configure the layer
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        if layer.name == layer_name:
            layer.precision = trt.float32
            layer.set_output_type(0, trt.float32)
```

### 4. Map to ONNX Nodes

The layer names in the JSON file correspond to ONNX node names. You can:
- Open your ONNX model with Netron (https://netron.app/)
- Search for the layer names to visualize the operations
- Understand the data flow and identify precision-sensitive operations

## Command-Line Options

### New Option: `--save-layer-info`

```
--save-layer-info PATH
```

**Description**: Path to save detailed layer information as JSON. This file will contain layer names, types, and tensor information to help identify which ONNX nodes correspond to the layers that need higher precision.

**Type**: String (file path)

**Default**: None (layer info is not saved to file)

**Example**:
```bash
--save-layer-info /path/to/layer_mapping.json
```

## Benefits

1. **Easy ONNX Node Identification**: Layer names directly correspond to ONNX node names
2. **Complete Layer Information**: Access to all layer details including inputs, outputs, shapes, and types
3. **Reproducible Configuration**: JSON file can be version-controlled and shared
4. **Better Debugging**: Understand which operations are causing precision issues
5. **Automated Processing**: JSON format allows for automated scripts to configure precisions

## Backward Compatibility

All existing functionality is preserved:
- Original command-line options work as before
- Console output includes the original summary message
- No breaking changes to the API

The new features are opt-in:
- Enhanced console output is always shown (non-breaking addition)
- JSON export only happens when `--save-layer-info` is specified

## Technical Details

### Implementation Changes

Modified file: `tools/Polygraphy/polygraphy/tools/debug/subtool/precision.py`

Key changes:
1. Added `--save-layer-info` command-line argument
2. Created `_extract_layer_info()` method to gather layer details
3. Created `_save_layer_info()` method to export to JSON
4. Enhanced `success_message()` to display layer details
5. Updated `step()` methods to pass layer information

### Layer Information Extracted

For each layer, the following information is captured:
- **index**: Layer index in the network (0-based)
- **name**: Layer name (often matches ONNX node name)
- **type**: Layer type (e.g., CONVOLUTION, ACTIVATION, POOLING)
- **input_names**: Names of input tensors
- **input_shapes**: Shapes of input tensors
- **input_dtypes**: Data types of input tensors
- **output_names**: Names of output tensors
- **output_shapes**: Shapes of output tensors
- **output_dtypes**: Data types of output tensors

## Testing

To test the implementation:

1. **Basic functionality test**:
   ```bash
   polygraphy debug precision model.onnx --mode bisect --fp16 \
       --check polygraphy run polygraphy_debug.engine --trt
   ```

2. **With layer info export**:
   ```bash
   polygraphy debug precision model.onnx --mode bisect --fp16 \
       --save-layer-info layers.json \
       --check polygraphy run polygraphy_debug.engine --trt
   ```

3. **Verify JSON output**:
   ```bash
   cat layers.json | python -m json.tool | head -50
   ```

## Troubleshooting

### Issue: Layer names don't match ONNX nodes exactly

**Solution**: TensorRT may modify layer names during parsing. Use the tensor names (input_names, output_names) to trace back to ONNX nodes. The tensor names are more stable and directly correspond to ONNX tensor names.

### Issue: JSON file is very large

**Solution**: This is expected for large models. The file contains complete information for all layers. You can:
- Use a JSON viewer/editor that handles large files
- Write a script to filter only the layers you need
- Use command-line tools like `jq` to query specific layers

Example with `jq`:
```bash
# Get layers 0-1300
jq '.layers[0:1301]' layer_info.json

# Get only layer names and types
jq '.layers[] | {index, name, type}' layer_info.json
```

### Issue: Cannot find corresponding ONNX node

**Solution**: 
1. Check the tensor names (input_names, output_names) - these are more reliable
2. Use Netron to visualize the ONNX model and search for tensor names
3. Some layers may be added by TensorRT during optimization (e.g., reformatting layers)

## Future Enhancements

Potential improvements for future versions:
1. Add option to export only the layers that need higher precision
2. Include layer attributes in the JSON output
3. Add direct ONNX node mapping by parsing the ONNX model
4. Generate a visual report showing which layers need higher precision
5. Add option to automatically generate TensorRT configuration code

## References

- TensorRT Documentation: https://docs.nvidia.com/deeplearning/tensorrt/
- Polygraphy Documentation: https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy
- ONNX Format: https://onnx.ai/
- Netron (ONNX Visualizer): https://netron.app/
