# Quick Start Guide - Layer Mapping with Debug Precision

## TL;DR

```bash
# Run with layer mapping export
polygraphy debug precision model.onnx \
    --mode bisect \
    --fp16 \
    --save-layer-info layer_mapping.json \
    --check polygraphy run polygraphy_debug.engine --trt \
        --load-inputs inputs.json \
        --load-outputs outputs.json \
        --atol 1e-3 --rtol 1e-3

# View layer details
python parse_layer_mapping.py layer_mapping.json --list --end 1301

# Generate TensorRT config code
python parse_layer_mapping.py layer_mapping.json --generate-code --end 1301
```

## What's New?

The `polygraphy debug precision` tool now shows:
- ✅ Layer names (map to ONNX nodes)
- ✅ Layer types (CONVOLUTION, ACTIVATION, etc.)
- ✅ Input/output tensor information
- ✅ Complete layer mapping in JSON format

## Example Output

**Before:**
```
[I] To achieve acceptable accuracy, try running the first 1301 layer(s) in higher precision
```

**After:**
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
  ...
```

## Using the Layer Information

### Option 1: Configure by Layer Name

```python
import tensorrt as trt
import json

with open('layer_mapping.json') as f:
    data = json.load(f)

# Get layers needing FP32 (e.g., first 1301)
layers_fp32 = [layer['name'] for layer in data['layers'][:1301]]

# Configure network
for layer in network:
    if layer.name in layers_fp32:
        layer.precision = trt.float32
```

### Option 2: Configure by Layer Index

```python
import tensorrt as trt

# Based on output: "first 1301 layers"
for i in range(1301):
    layer = network.get_layer(i)
    layer.precision = trt.float32
```

## Utility Script Commands

```bash
# List all layers
python parse_layer_mapping.py layer_mapping.json --list

# List specific range
python parse_layer_mapping.py layer_mapping.json --list --start 0 --end 100

# Filter by type
python parse_layer_mapping.py layer_mapping.json --list --type CONVOLUTION

# Show statistics
python parse_layer_mapping.py layer_mapping.json --stats

# Generate TensorRT code
python parse_layer_mapping.py layer_mapping.json --generate-code --end 1301

# Export layer names
python parse_layer_mapping.py layer_mapping.json --names --end 1301 > layers.txt
```

## JSON Structure

```json
{
  "total_layers": 1500,
  "layers": [
    {
      "index": 0,
      "name": "Conv_0",           // ← Maps to ONNX node name
      "type": "LayerType.CONVOLUTION",
      "inputs": [
        {
          "name": "input",
          "shape": "(1, 3, 224, 224)",
          "dtype": "DataType.FLOAT"
        }
      ],
      "outputs": [...]
    }
  ]
}
```

## Common Use Cases

### 1. Identify Problematic Layers
```bash
# Run debug precision
polygraphy debug precision model.onnx --mode bisect --fp16 \
    --save-layer-info layers.json \
    --check <your_check_command>

# Review output to see which layers need FP32
```

### 2. Configure TensorRT Model
```python
# Use layer names from the output
import json
with open('layers.json') as f:
    data = json.load(f)
    
# Configure first N layers to FP32
for layer in data['layers'][:1301]:
    print(f"Set {layer['name']} to FP32")
```

### 3. Analyze Layer Types
```bash
# See which types of layers need higher precision
python parse_layer_mapping.py layers.json --stats
```

### 4. Generate Configuration Script
```bash
# Auto-generate TensorRT configuration code
python parse_layer_mapping.py layers.json --generate-code --end 1301 > config.py
```

## Tips

1. **Always use `--save-layer-info`** - It's invaluable for reference
2. **Layer names = ONNX node names** - Direct mapping in most cases
3. **Use the utility script** - Saves time parsing JSON manually
4. **Check layer types** - Focus on precision-sensitive operations
5. **Start with bisect mode** - Faster than linear for large networks

## Need Help?

- Full documentation: [README.md](./README.md)
- Detailed solution: [ISSUE_4616_SOLUTION.md](../../ISSUE_4616_SOLUTION.md)
- Utility script help: `python parse_layer_mapping.py --help`

## Example Workflow

```bash
# 1. Run debug precision
polygraphy debug precision model.onnx --mode bisect --fp16 \
    --save-layer-info layers.json \
    --check polygraphy run polygraphy_debug.engine --trt \
        --load-inputs inputs.json --load-outputs outputs.json \
        --atol 1e-3 --rtol 1e-3

# 2. Review output (shows layer details)

# 3. Generate config code
python parse_layer_mapping.py layers.json --generate-code --end 1301 > trt_config.py

# 4. Use in your TensorRT application
# Copy code from trt_config.py to your application
```

That's it! You now have complete visibility into which layers need higher precision and how they map to your ONNX model.
