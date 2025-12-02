# Usage Example: Enhanced Polygraphy Debug Precision

This document provides practical examples of using the enhanced `polygraphy debug precision` tool to identify and map layers that need higher precision.

## Quick Start

### Basic Usage (Enhanced Output)

The tool now automatically displays detailed layer information when it completes:

```bash
polygraphy debug precision model.onnx \
    --mode bisect \
    --fp16 \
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

[I] Layers that need higher precision (showing first 10 of 1301):
[I]   [0] input_layer | Type: LayerType.INPUT | Inputs: 
[I]   [1] Conv_0 | Type: LayerType.CONVOLUTION | Inputs: input, conv1.weight
[I]   [2] Relu_1 | Type: LayerType.ACTIVATION | Inputs: 140
[I]   [3] Conv_2 | Type: LayerType.CONVOLUTION | Inputs: 141, conv2.weight
[I]   [4] BatchNormalization_3 | Type: LayerType.SCALE | Inputs: 142, bn1.scale
[I]   [5] Add_4 | Type: LayerType.ELEMENTWISE | Inputs: 143, 144
[I]   [6] Relu_5 | Type: LayerType.ACTIVATION | Inputs: 145
[I]   [7] MaxPool_6 | Type: LayerType.POOLING | Inputs: 146
[I]   [8] Conv_7 | Type: LayerType.CONVOLUTION | Inputs: 147, conv3.weight
[I]   [9] Relu_8 | Type: LayerType.ACTIVATION | Inputs: 148
[I]   ... and 1291 more layer(s)
```

### With Layer Information Export

Save complete layer details to a JSON file for reference:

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

**Additional Output:**
```
[I] Layer information saved to: layer_mapping.json
[I] 
[I] Detailed layer information has been saved to: layer_mapping.json
[I] Use this file to identify the exact ONNX nodes that need higher precision.
```

## Understanding the JSON Output

The `layer_mapping.json` file contains detailed information about all layers:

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
      "name": "Conv_0",
      "type": "LayerType.CONVOLUTION",
      "input_names": ["input", "conv1.weight"],
      "input_shapes": ["(1, 3, 224, 224)", "(64, 3, 7, 7)"],
      "input_dtypes": ["DataType.FLOAT", "DataType.FLOAT"],
      "output_names": ["140"],
      "output_shapes": ["(1, 64, 112, 112)"],
      "output_dtypes": ["DataType.FLOAT"]
    }
  ]
}
```

## Practical Workflow

### Step 1: Run Debug Precision with Layer Info Export

```bash
polygraphy debug precision resnet50.onnx \
    --mode bisect \
    --fp16 \
    --save-layer-info resnet50_layers.json \
    --check polygraphy run polygraphy_debug.engine \
        --trt \
        --load-inputs inputs.json \
        --load-outputs reference_outputs.json \
        --atol 1e-3 \
        --rtol 1e-3
```

### Step 2: Examine the Results

The tool identifies that the first 1301 layers need higher precision. Check the console output for a preview of these layers.

### Step 3: Analyze the JSON File

Use command-line tools to explore the layer information:

```bash
# View the first 10 layers that need higher precision
jq '.layers[0:10]' resnet50_layers.json

# Extract just layer names and types
jq '.layers[] | {index, name, type}' resnet50_layers.json | head -50

# Find a specific layer by name
jq '.layers[] | select(.name == "Conv_0")' resnet50_layers.json

# Count layers by type
jq '[.layers[].type] | group_by(.) | map({type: .[0], count: length})' resnet50_layers.json
```

### Step 4: Map to ONNX Nodes

The layer names in the JSON typically correspond to ONNX node names. You can:

1. **Use Netron to visualize**: Open your ONNX model in [Netron](https://netron.app/) and search for the layer names
2. **Use onnx Python package**:

```python
import onnx
import json

# Load the ONNX model
model = onnx.load("resnet50.onnx")

# Load the layer info
with open("resnet50_layers.json", "r") as f:
    layer_data = json.load(f)

# Get layers that need higher precision (first 1301)
layers_needing_fp32 = layer_data["layers"][:1301]

# Find corresponding ONNX nodes
onnx_nodes_map = {}
for node in model.graph.node:
    onnx_nodes_map[node.name] = node

# Match TensorRT layers to ONNX nodes
for layer in layers_needing_fp32[:10]:  # Show first 10
    layer_name = layer["name"]
    if layer_name in onnx_nodes_map:
        onnx_node = onnx_nodes_map[layer_name]
        print(f"Layer {layer['index']}: {layer_name}")
        print(f"  ONNX Op: {onnx_node.op_type}")
        print(f"  Inputs: {list(onnx_node.input)}")
        print(f"  Outputs: {list(onnx_node.output)}")
        print()
```

### Step 5: Configure Layer Precisions in TensorRT

Use the layer information to configure precisions in your TensorRT application:

```python
import tensorrt as trt
import json

# Load layer information
with open("resnet50_layers.json", "r") as f:
    layer_data = json.load(f)

# Layers that need FP32 (first 1301 based on debug results)
layers_needing_fp32 = layer_data["layers"][:1301]
fp32_layer_names = {layer["name"] for layer in layers_needing_fp32}

# During network building
builder = trt.Builder(logger)
network = builder.create_network(...)
config = builder.create_builder_config()

# Enable FP16
config.set_flag(trt.BuilderFlag.FP16)

# Parse ONNX model
parser = trt.OnnxParser(network, logger)
with open("resnet50.onnx", "rb") as f:
    parser.parse(f.read())

# Set layer precisions based on debug results
for i in range(network.num_layers):
    layer = network.get_layer(i)
    if layer.name in fp32_layer_names:
        layer.precision = trt.float32
        # Optionally set output types
        for j in range(layer.num_outputs):
            layer.set_output_type(j, trt.float32)
        print(f"Set layer {i} ({layer.name}) to FP32")

# Build engine
engine = builder.build_serialized_network(network, config)
```

## Advanced Usage

### Using Linear Mode

Linear mode tests layers one by one, which is slower but more precise:

```bash
polygraphy debug precision model.onnx \
    --mode linear \
    --direction forward \
    --fp16 \
    --save-layer-info layers_linear.json \
    --check polygraphy run polygraphy_debug.engine \
        --trt \
        --load-inputs inputs.json \
        --load-outputs reference_outputs.json \
        --atol 1e-3 \
        --rtol 1e-3
```

### Reverse Direction

Start from network outputs instead of inputs:

```bash
polygraphy debug precision model.onnx \
    --mode bisect \
    --direction reverse \
    --fp16 \
    --save-layer-info layers_reverse.json \
    --check polygraphy run polygraphy_debug.engine \
        --trt \
        --load-inputs inputs.json \
        --load-outputs reference_outputs.json \
        --atol 1e-3 \
        --rtol 1e-3
```

### Using with INT8

Debug precision issues when using INT8 quantization:

```bash
polygraphy debug precision model.onnx \
    --mode bisect \
    --int8 \
    --precision float16 \
    --save-layer-info layers_int8.json \
    --check polygraphy run polygraphy_debug.engine \
        --trt \
        --load-inputs inputs.json \
        --load-outputs reference_outputs.json \
        --atol 1e-3 \
        --rtol 1e-3
```

## Analyzing Results

### Python Script to Analyze Layer Types

```python
import json
from collections import Counter

# Load layer information
with open("layer_mapping.json", "r") as f:
    data = json.load(f)

# Assume first 1301 layers need FP32
layers_needing_fp32 = data["layers"][:1301]

# Analyze layer types
layer_types = [layer["type"] for layer in layers_needing_fp32]
type_counts = Counter(layer_types)

print("Layer types that need higher precision:")
for layer_type, count in type_counts.most_common():
    print(f"  {layer_type}: {count} layers")

# Find patterns in layer names
print("\nLayer name patterns:")
name_prefixes = Counter([layer["name"].split("_")[0] for layer in layers_needing_fp32 if "_" in layer["name"]])
for prefix, count in name_prefixes.most_common(10):
    print(f"  {prefix}_*: {count} layers")
```

### Visualize Layer Distribution

```python
import json
import matplotlib.pyplot as plt
from collections import Counter

# Load layer information
with open("layer_mapping.json", "r") as f:
    data = json.load(f)

layers_needing_fp32 = data["layers"][:1301]

# Count layer types
layer_types = [layer["type"].replace("LayerType.", "") for layer in layers_needing_fp32]
type_counts = Counter(layer_types)

# Create bar chart
plt.figure(figsize=(12, 6))
types, counts = zip(*type_counts.most_common())
plt.bar(types, counts)
plt.xlabel("Layer Type")
plt.ylabel("Count")
plt.title("Distribution of Layer Types Needing Higher Precision")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("layer_type_distribution.png")
print("Saved visualization to layer_type_distribution.png")
```

## Troubleshooting

### Layer Names Don't Match ONNX Nodes

If layer names don't exactly match ONNX node names, use tensor names instead:

```python
import json
import onnx

# Load ONNX model and layer info
model = onnx.load("model.onnx")
with open("layer_mapping.json", "r") as f:
    layer_data = json.load(f)

# Create mapping from tensor names to ONNX nodes
tensor_to_node = {}
for node in model.graph.node:
    for output in node.output:
        tensor_to_node[output] = node

# Match layers by output tensor names
layers_needing_fp32 = layer_data["layers"][:1301]
for layer in layers_needing_fp32[:10]:
    output_names = layer["output_names"]
    if output_names:
        tensor_name = output_names[0]
        if tensor_name in tensor_to_node:
            node = tensor_to_node[tensor_name]
            print(f"Layer {layer['index']} ({layer['name']}) -> ONNX node: {node.name} ({node.op_type})")
```

### Large JSON Files

For very large models, the JSON file can be several MB. Use streaming or filtering:

```bash
# Extract only layers 0-1300 (those needing FP32)
jq '{total_layers: .total_layers, usage_note: .usage_note, layers: .layers[0:1301]}' \
    layer_mapping.json > layers_fp32_only.json

# Get a summary without full details
jq '{total_layers, layer_count: (.layers | length), 
     first_10: .layers[0:10] | map({index, name, type})}' \
    layer_mapping.json > layer_summary.json
```

## Best Practices

1. **Always save layer info**: Use `--save-layer-info` to create a permanent record
2. **Version control**: Commit the JSON file with your model configuration
3. **Document findings**: Note which layer types are problematic for your model
4. **Iterate**: Use the layer information to understand patterns and optimize further
5. **Validate**: After applying precision settings, verify accuracy improvements

## Integration with CI/CD

```bash
#!/bin/bash
# Script to run precision debugging and save results

MODEL=$1
OUTPUT_DIR="precision_debug_results"

mkdir -p $OUTPUT_DIR

# Run precision debugging
polygraphy debug precision $MODEL \
    --mode bisect \
    --fp16 \
    --save-layer-info $OUTPUT_DIR/layer_info.json \
    --check polygraphy run polygraphy_debug.engine \
        --trt \
        --load-inputs inputs.json \
        --load-outputs reference_outputs.json \
        --atol 1e-3 \
        --rtol 1e-3 \
    2>&1 | tee $OUTPUT_DIR/debug_log.txt

# Extract summary
echo "Precision Debug Summary" > $OUTPUT_DIR/summary.txt
grep "To achieve acceptable accuracy" $OUTPUT_DIR/debug_log.txt >> $OUTPUT_DIR/summary.txt
grep "Layers that need higher precision" $OUTPUT_DIR/debug_log.txt >> $OUTPUT_DIR/summary.txt

# Generate report
python3 generate_precision_report.py \
    --layer-info $OUTPUT_DIR/layer_info.json \
    --output $OUTPUT_DIR/report.html

echo "Results saved to $OUTPUT_DIR/"
```

## Summary

The enhanced `polygraphy debug precision` tool now provides:

- ✅ Detailed layer information in console output
- ✅ Complete layer mapping in JSON format
- ✅ Easy identification of ONNX nodes
- ✅ Programmatic access to layer details
- ✅ Better debugging and configuration workflow

Use `--save-layer-info` to get the most out of the tool and streamline your precision debugging process!
