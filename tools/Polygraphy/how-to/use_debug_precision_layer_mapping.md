# Using Layer Mapping in Debug Precision

## Overview

When using `polygraphy debug precision` to identify layers that need higher precision, it's important to understand which specific layers are being marked and how to apply the precision constraints to your model.

This guide explains how to use the enhanced layer mapping features in `debug precision` to:
1. Identify specific layers by name and type
2. Map TensorRT layer indices to ONNX nodes
3. Apply precision constraints to the identified layers

## Problem Statement

When `debug precision` completes, it outputs a message like:

```
[I] To achieve acceptable accuracy, try running the first 1301 layer(s) in higher precision
```

However, this doesn't tell you:
- Which specific layers these are
- What their names are in the ONNX model
- How to configure these layers for higher precision

## Solution: Enhanced Layer Mapping

The enhanced `debug precision` tool now provides detailed layer information to help you identify and configure layers.

### Basic Usage

Run `debug precision` as usual:

```bash
polygraphy debug precision model.onnx \
    --mode bisect \
    --fp16 \
    --check polygraphy run polygraphy_debug.engine \
        --trt \
        --load-inputs input.json \
        --load-outputs reference.json \
        --atol 1e-3 \
        --rtol 1e-3
```

### New Features

#### 1. Layer Mapping File

By default, a file named `precision_layer_mapping.json` is created at the start of the debug session. This file contains:

```json
{
  "total_layers": 2048,
  "layers": [
    {
      "index": 0,
      "name": "Conv_0",
      "type": "CONVOLUTION",
      "inputs": ["input"],
      "outputs": ["conv_output_0"]
    },
    {
      "index": 1,
      "name": "Relu_1",
      "type": "ACTIVATION",
      "inputs": ["conv_output_0"],
      "outputs": ["relu_output_1"]
    },
    ...
  ]
}
```

You can specify a custom path for this file:

```bash
polygraphy debug precision model.onnx \
    --fp16 \
    --save-layer-info my_layer_mapping.json \
    ...
```

#### 2. Detailed Progress Logging

During each iteration, the tool now shows which layers are being marked:

```
[I] Selecting first 1024 layer(s) to run in higher precision
[I] Marked 1024 layer(s) to run in float32 precision
[I] Marked layers (showing first 5 and last 5 of 1024):
[I]   [   0] Conv_0
[I]   [   1] Relu_1
[I]   [   2] Conv_2
[I]   [   3] Relu_3
[I]   [   4] MaxPool_4
[I]   ... (1014 more layers) ...
[I]   [1019] Conv_1019
[I]   [1020] Relu_1020
[I]   [1021] Conv_1021
[I]   [1022] Relu_1022
[I]   [1023] Add_1023
```

#### 3. Comprehensive Final Report

When the debug session completes successfully, you'll see a detailed report:

```
[I] ================================================================================
[I] LAYER MAPPING INFORMATION
[I] ================================================================================
[I] 
[I] Layers that need higher precision (total: 1301 layers):
[I] 
[I]   [   0] Conv_0                                             | Type: CONVOLUTION
[I]   [   1] Relu_1                                             | Type: ACTIVATION
[I]   [   2] Conv_2                                             | Type: CONVOLUTION
[I]   ...
[I]   [1300] Add_1300                                           | Type: ELEMENTWISE
[I] 
[I] ================================================================================
[I] HOW TO APPLY THESE PRECISION CONSTRAINTS
[I] ================================================================================
[I] 
[I] Option 1: Use --layer-precisions flag with layer names:
[I] 
[I]   polygraphy run model.onnx --trt --fp16 \
[I]     --layer-precisions \
[I]     "Conv_0:float32" \
[I]     "Relu_1:float32" \
[I]     "Conv_2:float32" \
[I]     "Relu_3:float32" \
[I]     "MaxPool_4:float32"
[I]     ... (and 1296 more layers)
[I] 
[I] Option 2: Save layer names to a file and use it:
[I] 
[I]   # Layer names have been saved to 'precision_layer_mapping.json'
[I]   # You can extract layer names and use them with --layer-precisions
[I] 
[I] ================================================================================
```

## Applying Precision Constraints

### Method 1: Using --layer-precisions

Extract the layer names from the mapping file and use them with `--layer-precisions`:

```bash
polygraphy run model.onnx --trt --fp16 \
    --layer-precisions \
    "Conv_0:float32" \
    "Relu_1:float32" \
    "Conv_2:float32" \
    ...
```

### Method 2: Using a Python Script

For many layers, you can write a script to extract layer names from the JSON file:

```python
import json

# Load the layer mapping
with open('precision_layer_mapping.json', 'r') as f:
    data = json.load(f)

# Extract the first N layers (as determined by debug precision)
num_layers_to_mark = 1301
layers_to_mark = data['layers'][:num_layers_to_mark]

# Generate layer precision arguments
layer_precisions = [f"{layer['name']}:float32" for layer in layers_to_mark]

# Save to a file for easy use
with open('layer_precisions.txt', 'w') as f:
    for lp in layer_precisions:
        f.write(f'"{lp}"\n')

print(f"Generated precision constraints for {len(layer_precisions)} layers")
```

Then use the generated file:

```bash
# Read layer precisions from file and pass to polygraphy
polygraphy run model.onnx --trt --fp16 \
    --layer-precisions $(cat layer_precisions.txt | tr '\n' ' ')
```

### Method 3: Using TensorRT API Directly

For programmatic control, you can use the TensorRT Python API:

```python
import tensorrt as trt
import json

# Load layer mapping
with open('precision_layer_mapping.json', 'r') as f:
    data = json.load(f)

# In your network modification callback
def set_layer_precisions(network):
    num_layers_to_mark = 1301
    layers_to_mark = data['layers'][:num_layers_to_mark]
    layer_names_to_mark = {layer['name'] for layer in layers_to_mark}
    
    for layer in network:
        if layer.name in layer_names_to_mark:
            layer.precision = trt.float32
            layer.set_output_type(0, trt.float32)

# Use with Polygraphy's PostprocessNetwork
from polygraphy.backend.trt import CreateNetwork, PostprocessNetwork

network_loader = PostprocessNetwork(
    CreateNetwork(...),
    func=set_layer_precisions
)
```

## Understanding the Layer Mapping

### Layer Index
The position of the layer in the TensorRT network (0-indexed).

### Layer Name
The name assigned to the layer, typically derived from the ONNX node name. If the ONNX node has no name, TensorRT may assign a default name like `onnx_graphsurgeon_node_X`.

### Layer Type
The TensorRT layer type (e.g., CONVOLUTION, ACTIVATION, POOLING, ELEMENTWISE).

### Inputs/Outputs
The names of input and output tensors for the layer, which can help you trace data flow through the network.

## Tips and Best Practices

1. **Start with the mapping file**: Always check `precision_layer_mapping.json` first to understand your network structure.

2. **Verify layer names**: Some ONNX models may have unnamed nodes. The mapping file will show you the actual names TensorRT uses.

3. **Use verbose logging**: Add `-v` or `-vv` flags to see more detailed information during the debug process.

4. **Iterate if needed**: If marking the suggested layers doesn't fully resolve accuracy issues, you may need to mark additional layers or investigate other causes.

5. **Consider performance**: Marking many layers for higher precision will impact performance. Try to find the minimum set of layers needed for acceptable accuracy.

## Troubleshooting

### Layer names don't match ONNX nodes

TensorRT may rename or fuse layers during optimization. Use the input/output tensor names in the mapping file to trace back to the original ONNX nodes.

### Too many layers need higher precision

This might indicate:
- The model is inherently sensitive to reduced precision
- The accuracy thresholds are too strict
- There may be other issues beyond precision (e.g., incorrect input preprocessing)

### Cannot find layer by name

Ensure you're using the exact layer name from the mapping file, including any prefixes or suffixes added by TensorRT.

## Related Resources

- [Working With Reduced Precision](work_with_reduced_precision.md)
- [Debugging TensorRT Accuracy Issues](debug_accuracy.md)
- [Adding Precision Constraints Example](../examples/cli/run/08_adding_precision_constraints/)
