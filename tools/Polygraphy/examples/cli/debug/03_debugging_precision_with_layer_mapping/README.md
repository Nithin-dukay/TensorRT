# Debugging Mixed Precision with Layer Mapping

## Introduction

This example demonstrates how to use `polygraphy debug precision` to identify which layers need higher precision and how to map TensorRT layers to ONNX nodes.

## Background

When running models in mixed precision (e.g., FP16), some layers may need to run in higher precision (FP32) to maintain accuracy. The `debug precision` tool helps identify these layers through binary search or linear iteration.

**Enhancement (Issue #4616)**: The tool now provides detailed layer information and saves a JSON file mapping TensorRT layers to ONNX nodes, making it easy to identify and configure layer precisions.

## Running the Example

### Step 1: Prepare Your Model and Data

You'll need:
- An ONNX model (`model.onnx`)
- Input data (`net_input.json`)
- Expected outputs from a reference implementation (`onnx_res.json`)

### Step 2: Run Debug Precision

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

### Step 3: Review the Output

The tool will output something like:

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

... and 1298 more layer(s)
================================================================================

Complete layer mapping saved to: layer_mapping.json
```

### Step 4: Examine the Layer Mapping File

Open `layer_mapping.json` to see complete details:

```json
{
  "total_layers": 1500,
  "usage_note": "Use 'name' field to map TensorRT layers to ONNX nodes...",
  "layers": [
    {
      "index": 0,
      "name": "Conv_0",
      "type": "LayerType.CONVOLUTION",
      "inputs": [...],
      "outputs": [...]
    },
    ...
  ]
}
```

### Step 5: Apply the Results

Use the layer information to configure your model:

#### Python Example

```python
import json
import tensorrt as trt

# Load layer mapping
with open('layer_mapping.json', 'r') as f:
    layer_info = json.load(f)

# During engine building
builder = trt.Builder(trt.Logger(trt.Logger.WARNING))
network = builder.create_network()

# ... (parse your model)

# Set precision for first 1301 layers
num_layers_fp32 = 1301
for i in range(num_layers_fp32):
    layer = network.get_layer(i)
    layer.precision = trt.float32
    # Optionally set output type
    for j in range(layer.num_outputs):
        layer.set_output_type(j, trt.float32)
```

## Command-Line Options

### `--mode`
- `bisect` (default): Use binary search to find optimal layer count
- `linear`: Iteratively add one layer at a time

### `--direction`
- `forward` (default): Start from network inputs
- `reverse`: Start from network outputs

### `--precision`
- `float32` (default): Use FP32 as higher precision
- `float16`: Use FP16 as higher precision (when debugging INT8)

### `--save-layer-info`
- Path to save layer mapping JSON file
- Default: `layer_info.json`

## Tips

1. **Use verbose mode** for more details:
   ```bash
   polygraphy debug precision model.onnx --fp16 -v --check ...
   ```

2. **Visualize your model** with Netron to match layer names:
   ```bash
   # Open in browser
   netron model.onnx
   ```

3. **Start with bisect mode** for efficiency, then use linear if needed for fine-tuning

4. **Check the layer types** - certain operations (like reductions, normalizations) are often precision-sensitive

## Understanding the Results

### Layer Names
- Layer names typically match ONNX node names or output tensor names
- If unnamed, use layer index and type to identify

### Layer Types
Common precision-sensitive layer types:
- `CONVOLUTION`: Convolution operations
- `MATRIX_MULTIPLY`: Matrix multiplications
- `REDUCE`: Reduction operations (sum, mean, etc.)
- `NORMALIZATION`: Batch norm, layer norm, etc.
- `SOFTMAX`: Softmax operations

### Mapping to ONNX
1. Match layer names with ONNX node names
2. Use input/output tensor names for verification
3. Check layer sequence and types

## Further Reading

- [Polygraphy Debug Tool Documentation](../../README.md)
- [TensorRT Mixed Precision Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#mixed-precision)
- [Solution Documentation](../../../../ISSUE_4616_SOLUTION.md)
