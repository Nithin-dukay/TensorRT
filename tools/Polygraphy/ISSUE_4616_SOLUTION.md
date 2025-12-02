# Solution for GitHub Issue #4616: Layer Mapping in Polygraphy Debug Precision

## Problem Statement

When using `polygraphy debug precision` to identify layers that need higher precision (e.g., float32), the tool only outputs layer indices (e.g., "first 1301 layers") without providing:
- Layer names that map to ONNX nodes
- Layer types and operations
- Input/output tensor information

This makes it difficult for users to:
1. Identify which specific ONNX nodes correspond to TensorRT layers
2. Configure layer precisions accurately in their models
3. Understand which operations need precision adjustments

## Solution Overview

The enhanced `polygraphy debug precision` tool now provides:

1. **Detailed Layer Information Display**: Shows layer names, types, and tensor information
2. **ONNX Node Mapping**: Layer names typically correspond to ONNX node names
3. **JSON Export Option**: Save complete layer mapping to a file for easy reference
4. **Enhanced Logging**: Better visibility into which layers are being marked

## New Features

### 1. Enhanced Output Display

After completing the precision debugging, the tool now displays:

```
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

... (showing first 10 and last 10 layers if there are many)
```

### 2. JSON Layer Mapping Export

Use the `--save-layer-info` option to save complete layer information:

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

The generated JSON file contains:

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
    },
    ...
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

**New Output:**
```
[I] To achieve acceptable accuracy, try running the first 1301 layer(s) in higher precision

================================================================================
LAYER DETAILS - Layers that need higher precision:
================================================================================

Layer 0: Conv_0
  Type: LayerType.CONVOLUTION
  ...

[Shows detailed information for layers 0-1300]
```

### With Layer Mapping Export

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

**Benefits:**
- Complete layer information saved to `layer_mapping.json`
- Easy to search and reference specific layers
- Can be used for automated configuration scripts

### Using Linear Mode

```bash
polygraphy debug precision model.onnx \
    --mode linear \
    --fp16 \
    --save-layer-info layer_mapping.json \
    --check polygraphy run polygraphy_debug.engine \
        --trt \
        --load-inputs net_input.json \
        --load-outputs onnx_res.json \
        --atol 1e-3 \
        --rtol 1e-3
```

## How to Use the Layer Information

### 1. Identify ONNX Nodes

The layer names in the output typically correspond to ONNX node names. For example:
- `Conv_0` → ONNX Convolution node named "Conv_0"
- `Relu_1` → ONNX Relu node named "Relu_1"
- `MatMul_45` → ONNX MatMul node named "MatMul_45"

### 2. Configure Layer Precisions in TensorRT

Use the layer information to configure specific layers to run in higher precision:

```python
import tensorrt as trt

# After parsing your ONNX model
for layer in network:
    # Check if this layer needs higher precision based on the output
    if layer.name in ["Conv_0", "Relu_1", "MatMul_45", ...]:
        layer.precision = trt.float32
        layer.set_output_type(0, trt.float32)
```

### 3. Use with TensorRT Layer Precision API

```python
# Using the layer indices from the output
for i in range(1301):  # First 1301 layers need higher precision
    layer = network.get_layer(i)
    layer.precision = trt.float32
```

### 4. Parse JSON for Automated Configuration

```python
import json

with open('layer_mapping.json', 'r') as f:
    layer_info = json.load(f)

# Get layers that need higher precision (e.g., first 1301)
layers_to_configure = layer_info['layers'][:1301]

for layer_data in layers_to_configure:
    print(f"Configure layer {layer_data['index']}: {layer_data['name']} ({layer_data['type']})")
```

## Command-Line Options

### New Option: `--save-layer-info`

```
--save-layer-info PATH
    Path to save detailed layer information to a JSON file.
    This file will contain the mapping between layer indices and ONNX node names,
    along with layer types, inputs, and outputs for easy reference.
```

### Existing Options (Still Available)

- `--mode {bisect,linear}`: How layers are selected (default: bisect)
- `--dir/--direction {forward,reverse}`: Order of layer marking (default: forward)
- `-p/--precision {float32,float16}`: Higher precision to use (default: float32)

## Benefits of This Solution

1. **Clear Layer Identification**: Users can now see exactly which layers (by name and type) need higher precision
2. **ONNX Node Mapping**: Layer names provide direct mapping to ONNX nodes
3. **Easy Configuration**: Layer information can be used directly in TensorRT configuration code
4. **Automated Workflows**: JSON export enables scripting and automation
5. **Better Debugging**: Detailed tensor information helps understand precision issues
6. **Backward Compatible**: All existing functionality remains unchanged

## Technical Details

### Implementation Changes

Modified file: `/vercel/sandbox/tools/Polygraphy/polygraphy/tools/debug/subtool/precision.py`

Key changes:
1. Added `json` import for JSON export functionality
2. Enhanced `BaseMarker` class with:
   - `set_network()`: Store network reference
   - `get_layer_info()`: Extract detailed layer information
   - Enhanced `success_message()`: Display layer details
3. Updated `BisectMarker` and `LinearMarker` to support layer info path
4. Added `--save-layer-info` CLI argument
5. Added `save_layer_mapping()` method to export layer information
6. Enhanced logging in `mark_layers()` to show layer names

### Layer Information Structure

Each layer entry contains:
- `index`: Layer index in the network
- `name`: Layer name (typically matches ONNX node name)
- `type`: Layer type (e.g., CONVOLUTION, ACTIVATION, MATMUL)
- `inputs`: List of input tensors with name, shape, and dtype
- `outputs`: List of output tensors with name, shape, and dtype

## Testing

To test the implementation:

1. **Basic functionality test**:
   ```bash
   polygraphy debug precision model.onnx --mode bisect --fp16 --check <your_check_command>
   ```
   Verify that layer details are displayed after completion.

2. **JSON export test**:
   ```bash
   polygraphy debug precision model.onnx --mode bisect --fp16 --save-layer-info layers.json --check <your_check_command>
   ```
   Verify that `layers.json` is created with correct structure.

3. **Verify layer information**:
   - Check that layer names match ONNX node names
   - Verify layer types are correct
   - Confirm tensor shapes and dtypes are accurate

## Troubleshooting

### Issue: Layer names don't match ONNX nodes

**Solution**: Some ONNX parsers may rename layers. Use the tensor names (inputs/outputs) to trace back to ONNX nodes.

### Issue: JSON file is very large

**Solution**: This is expected for large networks. The file contains complete information for all layers. You can parse it programmatically to extract only the layers you need.

### Issue: Some layers are excluded from marking

**Solution**: Certain layer types (like CONSTANT) are automatically excluded. This is by design to avoid errors in TensorRT.

## Conclusion

This enhancement significantly improves the usability of `polygraphy debug precision` by providing clear, actionable information about which layers need higher precision. Users can now easily map TensorRT layers to ONNX nodes and configure their models accordingly.

For the original issue (#4616), users can now:
1. Run the command with `--save-layer-info layer_mapping.json`
2. Review the detailed output showing layer names and types
3. Use the JSON file to identify exact ONNX nodes
4. Configure layer precisions in their TensorRT implementation

## Example Workflow

```bash
# Step 1: Run debug precision with layer info export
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

# Step 2: Review the output
# Output shows: "To achieve acceptable accuracy, try running the first 1301 layer(s) in higher precision"
# Plus detailed layer information

# Step 3: Extract layer names from JSON
python -c "
import json
with open('layer_mapping.json') as f:
    data = json.load(f)
    for layer in data['layers'][:1301]:
        print(f\"{layer['index']}: {layer['name']} ({layer['type']})\")
"

# Step 4: Configure your TensorRT model with the identified layers
```
