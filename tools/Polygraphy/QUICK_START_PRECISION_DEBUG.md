# Quick Start: Debugging Precision with Layer Mapping

## TL;DR

When `polygraphy debug precision` tells you "run the first N layers in higher precision", you can now see exactly which layers those are and map them to your ONNX model.

## Quick Example

```bash
# Run debug precision (same as before, but now with layer info)
polygraphy debug precision model.onnx --mode bisect --fp16 \
  --check polygraphy run polygraphy_debug.engine --trt \
  --load-inputs input.json --load-outputs expected.json \
  --atol 1e-3 --rtol 1e-3

# You'll now see:
# 1. Layer details in the output
# 2. A layer_info.json file with complete mapping
```

## What You Get

### 1. Console Output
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
    ...
```

### 2. JSON File (layer_info.json)
Complete layer information for all layers in your network:
- Layer names (match ONNX node names)
- Layer types
- Input/output tensor names and shapes
- Data types
- Precision settings

## How to Use the Results

### Option 1: Quick Python Script
```python
import json
import tensorrt as trt

# Load the layer info
with open('layer_info.json', 'r') as f:
    info = json.load(f)

# Apply FP32 to first N layers (from debug output)
num_fp32_layers = 1301  # From debug precision output

for i in range(num_fp32_layers):
    layer = network.get_layer(i)
    layer.precision = trt.float32
    for j in range(layer.num_outputs):
        layer.set_output_type(j, trt.float32)
```

### Option 2: Use Layer Names
```python
# Get layer names from JSON
with open('layer_info.json', 'r') as f:
    info = json.load(f)

layer_names = [
    layer['name'] 
    for layer in info['layers'][:1301]
]

# Apply by name
for i in range(network.num_layers):
    layer = network.get_layer(i)
    if layer.name in layer_names:
        layer.precision = trt.float32
```

## Command-Line Options

### Basic Usage
```bash
polygraphy debug precision model.onnx --fp16 \
  --check polygraphy run polygraphy_debug.engine --trt \
  --load-inputs input.json --load-outputs expected.json
```

### Custom Layer Info Path
```bash
polygraphy debug precision model.onnx --fp16 \
  --save-layer-info my_layers.json \
  --check ...
```

### Verbose Mode (See More Details)
```bash
polygraphy debug precision model.onnx --fp16 -v \
  --check ...
```

### Linear Mode (More Granular)
```bash
polygraphy debug precision model.onnx --fp16 \
  --mode linear \
  --check ...
```

## Mapping to ONNX Nodes

### Method 1: Direct Name Match
Layer names in `layer_info.json` typically match ONNX node names:
- `Conv_0` → ONNX node "Conv_0"
- `Relu_1` → ONNX node "Relu_1"

### Method 2: Tensor Name Match
Use input/output tensor names to find corresponding ONNX nodes:
- Check `inputs` and `outputs` fields in JSON
- Match with ONNX intermediate tensors

### Method 3: Visualize with Netron
```bash
# Open your ONNX model in Netron
netron model.onnx

# Match layer names and tensor names from layer_info.json
```

## Common Scenarios

### Scenario 1: "I need to know which Conv layers need FP32"
```python
import json

with open('layer_info.json', 'r') as f:
    info = json.load(f)

# Filter Conv layers from first N layers
num_fp32 = 1301
conv_layers = [
    layer for layer in info['layers'][:num_fp32]
    if 'CONVOLUTION' in layer['type']
]

print(f"Conv layers needing FP32: {len(conv_layers)}")
for layer in conv_layers:
    print(f"  {layer['name']} (index: {layer['index']})")
```

### Scenario 2: "I want to see all layer types that need FP32"
```python
import json
from collections import Counter

with open('layer_info.json', 'r') as f:
    info = json.load(f)

num_fp32 = 1301
types = [layer['type'] for layer in info['layers'][:num_fp32]]
type_counts = Counter(types)

print("Layer types needing FP32:")
for layer_type, count in type_counts.most_common():
    print(f"  {layer_type}: {count}")
```

### Scenario 3: "I need to modify my ONNX model"
```python
import json
import onnx
from onnx import helper

# Load layer info
with open('layer_info.json', 'r') as f:
    info = json.load(f)

# Get layer names needing FP32
num_fp32 = 1301
fp32_layers = [layer['name'] for layer in info['layers'][:num_fp32]]

# Load ONNX model
model = onnx.load('model.onnx')

# Add precision hints or modify nodes as needed
# (Implementation depends on your specific requirements)
```

## Tips

1. **Always check the JSON file first** - It has complete information
2. **Use verbose mode** (`-v`) to see more details during debugging
3. **Visualize your model** with Netron to understand the structure
4. **Start with bisect mode** for efficiency
5. **Layer names usually match ONNX node names** - This is your primary mapping

## Troubleshooting

### "Layer names are `<unnamed_layer_X>`"
- Use layer index and type to identify layers
- Check input/output tensor names
- Match with ONNX model structure

### "Can't find corresponding ONNX nodes"
- Layer names might match output tensor names instead
- TensorRT may fuse layers differently than ONNX
- Use layer type and sequence to manually map

### "Too many layers need FP32"
- Review layer types - some are more precision-sensitive
- Check if accuracy requirements are too strict
- Consider selective precision for specific layer types

## More Information

- Full documentation: `ISSUE_4616_SOLUTION.md`
- Example usage: `examples/cli/debug/03_debugging_precision_with_layer_mapping/`
- Polygraphy docs: https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy

## Support

For issues or questions:
- GitHub Issues: https://github.com/NVIDIA/TensorRT/issues
- TensorRT Forums: https://forums.developer.nvidia.com/c/ai/tensorrt/
