# Fix for GitHub Issue #4616: How to use polygraphy debug precision?

## Problem Statement

When using `polygraphy debug precision` to debug mixed precision issues, the tool would only output:
```
[I] To achieve acceptable accuracy, try running the first 1301 layer(s) in higher precision
```

This left users unable to:
1. Identify which specific layers (by name) need higher precision
2. Map TensorRT layers to corresponding ONNX nodes
3. Apply the findings to their models

## Solution Overview

The fix enhances the `polygraphy debug precision` tool to provide detailed layer information and generate configuration files that can be directly used to set layer precisions.

## Changes Made

### 1. Enhanced Output (`precision.py`)

Modified the `BaseMarker` class to output detailed layer information including:
- Layer index
- Layer name
- Layer type
- Input tensor names
- Output tensor names

### 2. JSON Export

The tool now generates two JSON files:

#### `polygraphy_precision_layers.json`
Contains detailed information about all layers that need higher precision:
```json
[
  {
    "index": 0,
    "name": "layer_name",
    "type": "LayerType.CONVOLUTION",
    "inputs": ["input_tensor_1", "input_tensor_2"],
    "outputs": ["output_tensor_1"]
  },
  ...
]
```

#### `polygraphy_layer_precisions.json`
A ready-to-use configuration file for the `--layer-precisions` flag:
```json
{
  "layer_name_1": "DataType.FLOAT32",
  "layer_name_2": "DataType.FLOAT32",
  ...
}
```

## Usage

### Running the debug precision tool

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

### Enhanced Output

After completion, you'll see:
```
[I] To achieve acceptable accuracy, try running the first 1301 layer(s) in higher precision

================================================================================
DETAILED LAYER INFORMATION
================================================================================
The following 1301 layer(s) should be set to higher precision:

Layer    0: conv1
            Type: LayerType.CONVOLUTION
            Inputs: input_image
            Outputs: conv1_output

Layer    1: relu1
            Type: LayerType.ACTIVATION
            Inputs: conv1_output
            Outputs: relu1_output

...

================================================================================
Layer information saved to: polygraphy_precision_layers.json
Layer precisions configuration saved to: polygraphy_layer_precisions.json

To use this configuration, run:
  polygraphy run model.onnx --trt --layer-precisions polygraphy_layer_precisions.json
================================================================================
```

### Using the Generated Configuration

Apply the layer precisions to your model:

```bash
polygraphy run model.onnx \
    --trt \
    --layer-precisions polygraphy_layer_precisions.json \
    --fp16
```

Or when building an engine:

```bash
polygraphy convert model.onnx \
    --trt \
    --layer-precisions polygraphy_layer_precisions.json \
    --fp16 \
    -o optimized_engine.engine
```

## Mapping to ONNX Nodes

### Understanding Layer Names

TensorRT layer names are typically derived from ONNX node names during parsing. The layer names in the output correspond to:

1. **Direct ONNX Node Names**: When an ONNX node directly maps to a TensorRT layer, the layer name is usually the ONNX node name.

2. **Tensor Names**: You can use the input/output tensor names to trace back to ONNX nodes by:
   - Inspecting your ONNX model with `polygraphy inspect model model.onnx --show-layers`
   - Using tools like Netron to visualize the ONNX graph
   - Matching tensor names between TensorRT layers and ONNX nodes

### Example: Finding ONNX Nodes

1. **Inspect your ONNX model**:
```bash
polygraphy inspect model model.onnx --show-layers > onnx_layers.txt
```

2. **Compare with TensorRT layers**:
Look at the `polygraphy_precision_layers.json` file and match:
- Layer names
- Input/output tensor names

3. **Use Netron for visualization**:
```bash
# Install netron
pip install netron

# Visualize your model
netron model.onnx
```

Search for the layer names or tensor names from the JSON file in Netron to locate the corresponding ONNX nodes.

## Benefits

1. **Clear Identification**: Know exactly which layers need higher precision
2. **Easy Application**: Use generated JSON files directly with Polygraphy
3. **Debugging Aid**: Trace issues back to specific ONNX nodes using tensor names
4. **Reproducibility**: Save and share layer precision configurations

## Technical Details

### Modified Files
- `tools/Polygraphy/polygraphy/tools/debug/subtool/precision.py`

### Key Changes
1. Added `_output_layer_details()` method to `BaseMarker` class
2. Modified `success_message()` to accept network and precision parameters
3. Added `set_network_info()` method to `BisectMarker` and `LinearMarker` classes
4. Updated `Precision.setup()` to pass network information to markers
5. Added JSON export functionality for layer information and configurations

## Compatibility

- Works with TensorRT 8.5.1+ (as mentioned in the issue)
- Compatible with Polygraphy 0.49+
- No breaking changes to existing functionality

## Example Workflow

```bash
# Step 1: Run debug precision
polygraphy debug precision model.onnx --mode bisect --fp16 \
    --check polygraphy run polygraphy_debug.engine --trt \
    --load-inputs inputs.json --load-outputs expected_outputs.json \
    --atol 1e-3 --rtol 1e-3

# Step 2: Review generated files
cat polygraphy_precision_layers.json
cat polygraphy_layer_precisions.json

# Step 3: Inspect ONNX model to map layers
polygraphy inspect model model.onnx --show-layers

# Step 4: Apply the configuration
polygraphy run model.onnx --trt --fp16 \
    --layer-precisions polygraphy_layer_precisions.json

# Step 5: Build optimized engine
polygraphy convert model.onnx --trt --fp16 \
    --layer-precisions polygraphy_layer_precisions.json \
    -o optimized.engine
```

## Notes

- The layer indices are 0-based and correspond to the order in the TensorRT network
- Layer names may be empty for some layers; in such cases, use tensor names for identification
- The `--direction` flag (forward/reverse) affects which layers are selected but doesn't change the output format
- Both `--mode bisect` and `--mode linear` are supported with the enhanced output

## Future Enhancements

Potential improvements for future versions:
1. Direct ONNX node name mapping in the output
2. Visual graph highlighting of layers needing higher precision
3. Automatic ONNX model modification to set layer precisions
4. Integration with ONNX Runtime for cross-validation
