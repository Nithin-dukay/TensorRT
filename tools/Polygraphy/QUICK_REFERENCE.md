# Quick Reference: Enhanced Polygraphy Debug Precision

## TL;DR

The `polygraphy debug precision` tool now shows you **which layers need higher precision** with their names, types, and can save all details to a JSON file.

## Basic Command

```bash
polygraphy debug precision model.onnx \
    --mode bisect \
    --fp16 \
    --save-layer-info layers.json \
    --check polygraphy run polygraphy_debug.engine \
        --trt \
        --load-inputs inputs.json \
        --load-outputs reference.json \
        --atol 1e-3 \
        --rtol 1e-3
```

## What's New?

### 1. Console Output Shows Layer Details
**Before:**
```
[I] To achieve acceptable accuracy, try running the first 1301 layer(s) in higher precision
```

**After:**
```
[I] To achieve acceptable accuracy, try running the first 1301 layer(s) in higher precision

[I] Layers that need higher precision (showing first 10 of 1301):
[I]   [0] input_layer | Type: LayerType.INPUT | Inputs: 
[I]   [1] Conv_0 | Type: LayerType.CONVOLUTION | Inputs: input, conv1.weight
[I]   [2] Relu_1 | Type: LayerType.ACTIVATION | Inputs: 140
...
```

### 2. Save Complete Layer Info to JSON
Use `--save-layer-info layers.json` to get a file with all layer details:
- Layer names (match ONNX node names)
- Layer types (CONVOLUTION, ACTIVATION, etc.)
- Input/output tensor names and shapes
- Data types

## Quick Examples

### Example 1: Basic Usage
```bash
polygraphy debug precision resnet50.onnx --mode bisect --fp16 \
    --check polygraphy run polygraphy_debug.engine --trt
```
**Result**: See layer details in console

### Example 2: Save Layer Info
```bash
polygraphy debug precision resnet50.onnx --mode bisect --fp16 \
    --save-layer-info resnet50_layers.json \
    --check polygraphy run polygraphy_debug.engine --trt
```
**Result**: Console output + JSON file with all layer details

### Example 3: Linear Mode
```bash
polygraphy debug precision model.onnx --mode linear --fp16 \
    --save-layer-info layers.json \
    --check polygraphy run polygraphy_debug.engine --trt
```
**Result**: More precise layer identification (slower)

## Using the JSON File

### View First 10 Layers
```bash
jq '.layers[0:10]' layers.json
```

### Find a Specific Layer
```bash
jq '.layers[] | select(.name == "Conv_0")' layers.json
```

### Count Layer Types
```bash
jq '[.layers[].type] | group_by(.) | map({type: .[0], count: length})' layers.json
```

### Extract Layer Names Only
```bash
jq '.layers[].name' layers.json
```

## Map to ONNX Nodes

### Method 1: Use Netron
1. Open your ONNX model in [Netron](https://netron.app/)
2. Search for layer names from the output
3. View the corresponding ONNX nodes

### Method 2: Python Script
```python
import json

# Load layer info
with open("layers.json", "r") as f:
    data = json.load(f)

# Get layers needing FP32 (e.g., first 1301)
layers_needing_fp32 = data["layers"][:1301]

# Print layer names
for layer in layers_needing_fp32[:10]:
    print(f"{layer['index']}: {layer['name']} ({layer['type']})")
```

## Configure TensorRT

```python
import tensorrt as trt
import json

# Load layer info
with open("layers.json", "r") as f:
    layer_data = json.load(f)

# Get layers needing FP32
layers_needing_fp32 = layer_data["layers"][:1301]
fp32_layer_names = {layer["name"] for layer in layers_needing_fp32}

# Set precisions during network building
for i in range(network.num_layers):
    layer = network.get_layer(i)
    if layer.name in fp32_layer_names:
        layer.precision = trt.float32
```

## Command-Line Options

| Option | Description | Example |
|--------|-------------|---------|
| `--mode` | Search mode: `bisect` (fast) or `linear` (precise) | `--mode bisect` |
| `--direction` | Direction: `forward` (from inputs) or `reverse` (from outputs) | `--direction forward` |
| `--precision` | Higher precision to use: `float32` or `float16` | `--precision float32` |
| `--save-layer-info` | **NEW**: Path to save layer info JSON | `--save-layer-info layers.json` |

## Common Workflows

### Workflow 1: Quick Debug
```bash
# Run debug
polygraphy debug precision model.onnx --mode bisect --fp16 \
    --check polygraphy run polygraphy_debug.engine --trt

# Check console output for layer names
```

### Workflow 2: Detailed Analysis
```bash
# Run debug with JSON export
polygraphy debug precision model.onnx --mode bisect --fp16 \
    --save-layer-info layers.json \
    --check polygraphy run polygraphy_debug.engine --trt

# Analyze JSON file
jq '.layers[0:1301] | map({index, name, type})' layers.json > fp32_layers.json

# Use in your application
```

### Workflow 3: Iterative Refinement
```bash
# First pass: bisect mode
polygraphy debug precision model.onnx --mode bisect --fp16 \
    --save-layer-info layers_bisect.json \
    --check polygraphy run polygraphy_debug.engine --trt

# Second pass: linear mode for precision
polygraphy debug precision model.onnx --mode linear --fp16 \
    --save-layer-info layers_linear.json \
    --check polygraphy run polygraphy_debug.engine --trt

# Compare results
```

## Tips

1. **Always use `--save-layer-info`**: Creates a permanent record
2. **Layer names = ONNX node names**: Usually match directly
3. **Use tensor names**: More reliable for mapping if layer names differ
4. **Check layer types**: Identify patterns (e.g., all CONVOLUTIONs need FP32)
5. **Version control**: Commit the JSON file with your model config

## Troubleshooting

### Q: Layer names don't match ONNX nodes?
**A**: Use tensor names (input_names, output_names) instead - they're more reliable

### Q: JSON file is too large?
**A**: Filter to only layers needing FP32:
```bash
jq '{layers: .layers[0:1301]}' layers.json > layers_fp32.json
```

### Q: How do I know which layers need FP32?
**A**: The tool tells you! Look for "first N layers" in the output

### Q: Can I use this with INT8?
**A**: Yes! Use `--int8 --precision float16` to debug INT8 issues

## More Information

- **Full Documentation**: See `ISSUE_4616_SOLUTION.md`
- **Usage Examples**: See `USAGE_EXAMPLE.md`
- **Changes**: See `CHANGES.md`

## Support

For issues or questions:
1. Check the documentation files
2. Review the console output carefully
3. Examine the JSON file structure
4. Report issues on GitHub

---

**Remember**: The layer names in the output typically correspond to ONNX node names, making it easy to identify which operations need higher precision!
