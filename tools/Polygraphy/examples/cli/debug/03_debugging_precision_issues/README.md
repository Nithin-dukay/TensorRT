# Debugging Precision Issues with `polygraphy debug precision`

## Introduction

When using mixed precision (e.g., FP16 or INT8) in TensorRT, some layers may need to run in higher precision (FP32) to maintain acceptable accuracy. The `polygraphy debug precision` tool helps identify which layers need higher precision through an iterative bisection or linear search process.

This example demonstrates how to use the enhanced `debug precision` tool to:
1. Identify layers that need higher precision
2. Get detailed layer information including names and types
3. Map TensorRT layers to ONNX nodes
4. Use the results with `--layer-precisions` flag

## Prerequisites

- An ONNX model that exhibits accuracy issues with FP16 or INT8 precision
- Reference outputs from running the model in FP32 (or from ONNX Runtime)
- TensorRT and Polygraphy installed

## Basic Usage

### Step 1: Generate Reference Outputs

First, generate reference outputs using ONNX Runtime or TensorRT with FP32:

```bash
# Using ONNX Runtime
polygraphy run model.onnx --onnxrt \
    --save-outputs onnx_outputs.json

# Or using TensorRT FP32
polygraphy run model.onnx --trt \
    --save-outputs fp32_outputs.json
```

### Step 2: Run Precision Debugging

Run the precision debugging tool with the `--output-layer-info` flag to save detailed layer information:

```bash
polygraphy debug precision model.onnx \
    --mode bisect \
    --fp16 \
    --output-layer-info layer_info.json \
    --check polygraphy run polygraphy_debug.engine \
        --trt \
        --load-outputs onnx_outputs.json \
        --atol 1e-3 \
        --rtol 1e-3
```

### Command Explanation

- `--mode bisect`: Use binary search to find layers (faster than `linear`)
- `--fp16`: Enable FP16 precision (the lower precision we're debugging)
- `--output-layer-info layer_info.json`: Save detailed layer information to a JSON file
- `--check`: The command to verify if the current configuration passes accuracy checks

### Step 3: Review the Results

After the tool completes, you'll see output like:

```
[I] To achieve acceptable accuracy, try running the first 1301 layer(s) in higher precision

================================================================================
Layers to run in higher precision:
================================================================================
Index    | Layer Name                               | Layer Type          
---------|------------------------------------------|--------------------
0        | Conv_0                                   | CONVOLUTION         
1        | Relu_1                                   | ACTIVATION          
2        | MaxPool_2                                | POOLING             
...
1300     | MatMul_1300                              | MATRIX_MULTIPLY     
================================================================================

Layer information saved to: layer_info.json

To use these layers with --layer-precisions, you can:
1. Use the generated JSON file (if --output-layer-info was specified)
2. Manually specify layer precisions using layer names:
   --layer-precisions Conv_0:float32 Relu_1:float32 MaxPool_2:float32 ...

Note: Layer names in TensorRT correspond to ONNX node names.
      You can inspect your ONNX model with: polygraphy inspect model <model.onnx> --show layers
```

## Understanding the Output

### Console Output

The tool now displays a detailed table showing:
- **Index**: The layer index in the TensorRT network
- **Layer Name**: The name of the layer (corresponds to ONNX node name)
- **Layer Type**: The type of operation (CONVOLUTION, ACTIVATION, etc.)

### JSON Output File

The `layer_info.json` file contains:

```json
{
  "layer_precisions": {
    "Conv_0": "float32",
    "Relu_1": "float32",
    "MaxPool_2": "float32",
    ...
  },
  "layers_detail": [
    {
      "index": 0,
      "name": "Conv_0",
      "type": "CONVOLUTION",
      "inputs": ["input"],
      "outputs": ["conv_output"]
    },
    ...
  ],
  "summary": {
    "total_layers": 2000,
    "layers_to_mark": 1301,
    "direction": "forward",
    "precision": "float32"
  }
}
```

## Mapping to ONNX Nodes

### Method 1: Using Layer Names

TensorRT layer names typically correspond directly to ONNX node names. You can verify this by inspecting your ONNX model:

```bash
polygraphy inspect model model.onnx --show layers
```

This will display all ONNX nodes with their names, which should match the layer names shown by `debug precision`.

### Method 2: Using Input/Output Tensor Names

The JSON file includes input and output tensor names for each layer. You can use these to locate the corresponding ONNX nodes:

```bash
# Find ONNX nodes by output tensor name
polygraphy inspect model model.onnx --show layers | grep "conv_output"
```

### Method 3: Using Netron

For visual inspection, you can use [Netron](https://netron.app/) to view your ONNX model and locate nodes by name.

## Using the Results

### Option 1: Using --layer-precisions with Layer Names

You can manually specify layer precisions when building your engine:

```bash
polygraphy run model.onnx --trt --fp16 \
    --layer-precisions Conv_0:float32 Relu_1:float32 MaxPool_2:float32 \
    --save-engine optimized.engine
```

### Option 2: Programmatic Approach

Use the JSON file in your own scripts:

```python
import json
from polygraphy.backend.trt import CreateConfig, EngineFromNetwork, NetworkFromOnnxPath
from polygraphy.backend.trt import TrtRunner
import tensorrt as trt

# Load layer precisions from JSON
with open('layer_info.json', 'r') as f:
    data = json.load(f)
    layer_precisions = data['layer_precisions']

# Build engine with layer precisions
build_engine = EngineFromNetwork(
    NetworkFromOnnxPath("model.onnx"),
    config=CreateConfig(
        fp16=True,
        layer_precisions=layer_precisions
    )
)

with TrtRunner(build_engine) as runner:
    # Run inference
    outputs = runner.infer(inputs)
```

### Option 3: Modifying ONNX Model

If you want to permanently mark certain layers in your ONNX model, you can use ONNX GraphSurgeon:

```python
import onnx
import onnx_graphsurgeon as gs
import json

# Load the ONNX model
graph = gs.import_onnx(onnx.load("model.onnx"))

# Load layer info
with open('layer_info.json', 'r') as f:
    data = json.load(f)
    layers_to_mark = [layer['name'] for layer in data['layers_detail']]

# Find and mark nodes
for node in graph.nodes:
    if node.name in layers_to_mark:
        # Add metadata to indicate this should run in FP32
        node.attrs['precision'] = 'float32'

# Export modified model
onnx.save(gs.export_onnx(graph), "model_marked.onnx")
```

## Advanced Options

### Direction: Forward vs Reverse

```bash
# Start from network inputs (default)
polygraphy debug precision model.onnx --direction forward --fp16 ...

# Start from network outputs
polygraphy debug precision model.onnx --direction reverse --fp16 ...
```

**When to use reverse:**
- When you suspect the accuracy issue is near the output layers
- For models where early layers are less sensitive to precision

### Mode: Bisect vs Linear

```bash
# Binary search (faster, default)
polygraphy debug precision model.onnx --mode bisect --fp16 ...

# Linear search (slower but more thorough)
polygraphy debug precision model.onnx --mode linear --fp16 ...
```

**When to use linear:**
- When you want to find the exact minimum number of layers
- For smaller models where speed is not a concern

### Debugging INT8 Precision

```bash
polygraphy debug precision model.onnx \
    --int8 \
    --precision float32 \
    --output-layer-info layer_info.json \
    --check polygraphy run polygraphy_debug.engine \
        --trt \
        --load-outputs onnx_outputs.json \
        --atol 1e-2 \
        --rtol 1e-2
```

Or mark layers to run in FP16 instead of FP32:

```bash
polygraphy debug precision model.onnx \
    --int8 \
    --fp16 \
    --precision float16 \
    --output-layer-info layer_info.json \
    --check ...
```

## Troubleshooting

### Issue: Layer names don't match ONNX nodes

**Solution:** Some ONNX importers may rename layers. Use the input/output tensor names in the JSON file to map layers:

```bash
# Inspect ONNX model to find nodes by tensor names
polygraphy inspect model model.onnx --show layers --show attrs
```

### Issue: Too many layers need higher precision

**Solution:** This might indicate:
1. The tolerance values (`--atol`, `--rtol`) are too strict
2. The model is very sensitive to precision
3. There might be a specific problematic layer early in the network

Try:
- Relaxing tolerance values
- Using `--direction reverse` to check if the issue is at the output
- Manually inspecting the first few layers that need higher precision

### Issue: Cannot reproduce accuracy issue

**Solution:** Ensure:
1. You're using the same input data for both reference and test runs
2. The reference outputs are from a known-good configuration
3. The tolerance values are appropriate for your use case

## Complete Example Workflow

Here's a complete workflow for debugging a model with FP16 precision issues:

```bash
# 1. Generate reference outputs with ONNX Runtime
polygraphy run model.onnx --onnxrt \
    --save-inputs inputs.json \
    --save-outputs onnx_outputs.json

# 2. Verify the issue exists with FP16
polygraphy run model.onnx --trt --fp16 \
    --load-inputs inputs.json \
    --load-outputs onnx_outputs.json \
    --atol 1e-3 --rtol 1e-3
# This should fail, confirming the accuracy issue

# 3. Run precision debugging
polygraphy debug precision model.onnx \
    --mode bisect \
    --direction forward \
    --fp16 \
    --output-layer-info layer_info.json \
    --check polygraphy run polygraphy_debug.engine \
        --trt \
        --load-inputs inputs.json \
        --load-outputs onnx_outputs.json \
        --atol 1e-3 \
        --rtol 1e-3

# 4. Review the results
cat layer_info.json

# 5. Build optimized engine with layer precisions
# Extract layer names from JSON and use them
python3 << EOF
import json
with open('layer_info.json', 'r') as f:
    data = json.load(f)
    layer_names = list(data['layer_precisions'].keys())
    # Print first 10 for manual testing
    print(' '.join([f'{name}:float32' for name in layer_names[:10]]))
EOF

# 6. Test the optimized configuration
polygraphy run model.onnx --trt --fp16 \
    --layer-precisions $(python3 -c "import json; data=json.load(open('layer_info.json')); print(' '.join([f'{k}:{v}' for k,v in data['layer_precisions'].items()]))" \
    --load-inputs inputs.json \
    --load-outputs onnx_outputs.json \
    --atol 1e-3 --rtol 1e-3 \
    --save-engine optimized_fp16.engine

# 7. Verify the optimized engine passes
echo "If the above command succeeds, your optimized engine is ready!"
```

## Summary

The enhanced `polygraphy debug precision` tool now provides:

1. **Detailed layer information**: See layer names, types, and indices
2. **JSON export**: Machine-readable format for automation
3. **Clear mapping**: Understand how TensorRT layers relate to ONNX nodes
4. **Usage instructions**: Know exactly how to use the results

This makes it much easier to:
- Identify which layers need higher precision
- Map TensorRT layers to ONNX nodes
- Apply the findings to optimize your model
- Automate the precision tuning process

For more information, see:
- [Polygraphy documentation](https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy)
- [TensorRT Layer Precision documentation](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#layer-precision)
