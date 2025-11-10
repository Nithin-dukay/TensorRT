# Using Debug Precision Output

## Introduction

This example demonstrates how to use the detailed output from `polygraphy debug precision` to identify and constrain specific layers to run in higher precision (float32) when building TensorRT engines with reduced precision (FP16/INT8).

## The Problem

When running `polygraphy debug precision`, you might see output like:

```
[I] To achieve acceptable accuracy, try running the first 1301 layer(s) in higher precision
```

But which layers are these? How do you apply this information?

## The Solution

Starting with Polygraphy v0.49.15+, `debug precision` provides:

1. **Detailed layer information** in the console output
2. **A JSON file** (`polygraphy_debug_layers.json`) with complete layer metadata
3. **Usage instructions** for applying the constraints

## Running the Example

### Step 1: Run Debug Precision

First, generate reference outputs from ONNX Runtime:

```bash
polygraphy run model.onnx --onnxrt \
    --save-inputs inputs.json \
    --save-outputs golden_outputs.json
```

Then run the precision debugging tool:

```bash
polygraphy debug precision model.onnx \
    --mode bisect \
    --fp16 \
    --check polygraphy run polygraphy_debug.engine \
        --trt \
        --load-inputs inputs.json \
        --load-outputs golden_outputs.json \
        --atol 1e-3 --rtol 1e-3
```

### Step 2: Review the Output

After completion, you'll see:

1. **Console output** with a summary of layers needing higher precision
2. **polygraphy_debug_layers.json** file with detailed layer information

Example console output:

```
[I] To achieve acceptable accuracy, try running the first 150 layer(s) in higher precision

================================================================================
DETAILED LAYER INFORMATION
================================================================================

Layers to run in higher precision (indices 0 to 149):

  [   0] input                                             | Type: LayerType.INPUT
  [   1] Conv_0                                            | Type: LayerType.CONVOLUTION
  [   2] Relu_1                                            | Type: LayerType.ACTIVATION
  ...
  [ 148] Conv_148                                          | Type: LayerType.CONVOLUTION
  [ 149] Add_149                                           | Type: LayerType.ELEMENTWISE

================================================================================
HOW TO USE THIS INFORMATION
================================================================================

Option 1: Use --layer-precisions with layer names
  You can specify individual layers by name:
    --layer-precisions input:float32 Conv_0:float32 Relu_1:float32

Option 2: Use a network postprocessing script
  Create a script to programmatically set layer precisions.
  See: examples/cli/run/08_adding_precision_constraints/

Option 3: Review the generated layer information file
  A detailed JSON file has been saved: polygraphy_debug_layers.json
  This file contains complete information about all layers.

================================================================================
```

### Step 3: Apply Precision Constraints

#### Method A: Using the Provided Script

Use the provided `apply_precision_constraints.py` script:

```bash
polygraphy run model.onnx \
    --trt --fp16 \
    --precision-constraints obey \
    --trt-network-postprocess-script apply_precision_constraints.py \
    --save-engine constrained_engine.trt
```

#### Method B: Using --layer-precisions

For a small number of layers, you can use the command-line option directly:

```bash
polygraphy run model.onnx \
    --trt --fp16 \
    --layer-precisions Conv_0:float32 Relu_1:float32 Conv_2:float32 \
    --precision-constraints obey \
    --save-engine constrained_engine.trt
```

#### Method C: Generate Command from JSON

Use the provided helper script to generate the full command:

```bash
python generate_precision_command.py
```

This will output a complete `polygraphy run` command with all layer precisions set.

### Step 4: Verify Accuracy

Test the constrained engine:

```bash
polygraphy run constrained_engine.trt \
    --trt \
    --load-inputs inputs.json \
    --load-outputs golden_outputs.json \
    --atol 1e-3 --rtol 1e-3
```

## Understanding the JSON Output

The `polygraphy_debug_layers.json` file contains:

```json
{
  "summary": {
    "total_layers_in_network": 500,
    "layers_needing_higher_precision": 150,
    "direction": "forward",
    "layer_range": "0 to 149"
  },
  "layers": [
    {
      "index": 0,
      "name": "input",
      "type": "LayerType.INPUT",
      "inputs": [],
      "outputs": ["input_tensor"]
    },
    {
      "index": 1,
      "name": "Conv_0",
      "type": "LayerType.CONVOLUTION",
      "inputs": ["input_tensor", "conv_weights"],
      "outputs": ["conv_output"]
    }
  ],
  "usage_instructions": {
    "layer_precisions_option": "Use --layer-precisions <layer_name>:float32 for each layer",
    "example": "--layer-precisions input:float32",
    "network_script": "See examples/cli/run/08_adding_precision_constraints/ for script-based approach"
  }
}
```

## Provided Scripts

### apply_precision_constraints.py

Automatically reads `polygraphy_debug_layers.json` and applies the precision constraints:

```python
import tensorrt as trt
import json
import os

def postprocess(network):
    """
    Apply precision constraints based on debug precision output.
    """
    json_file = 'polygraphy_debug_layers.json'
    
    if not os.path.exists(json_file):
        print(f"Warning: {json_file} not found. No precision constraints applied.")
        return network
    
    with open(json_file, 'r') as f:
        data = json.load(f)
    
    layer_names = {layer['name'] for layer in data['layers']}
    
    print(f"Applying float32 precision to {len(layer_names)} layers...")
    
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        if layer.name in layer_names:
            layer.precision = trt.float32
            # Optionally set output types
            for j in range(layer.num_outputs):
                layer.set_output_type(j, trt.float32)
    
    return network
```

### generate_precision_command.py

Generates a complete command with all layer precisions:

```python
import json
import os

def generate_command():
    json_file = 'polygraphy_debug_layers.json'
    
    if not os.path.exists(json_file):
        print(f"Error: {json_file} not found.")
        print("Please run 'polygraphy debug precision' first.")
        return
    
    with open(json_file, 'r') as f:
        data = json.load(f)
    
    layers = data['layers']
    
    # Generate layer precision arguments
    layer_args = ' '.join([f"{layer['name']}:float32" for layer in layers])
    
    print("Generated command:")
    print()
    print(f"polygraphy run model.onnx \\")
    print(f"    --trt --fp16 \\")
    print(f"    --precision-constraints obey \\")
    print(f"    --layer-precisions {layer_args} \\")
    print(f"    --save-engine constrained_engine.trt")
    print()
    print(f"Note: This command sets {len(layers)} layers to float32 precision.")

if __name__ == '__main__':
    generate_command()
```

## Tips

1. **Start with bisect mode**: It's faster than linear mode for large networks.

2. **Use forward direction**: Errors typically accumulate from inputs to outputs.

3. **Iterative refinement**: If setting all layers to float32 impacts performance too much, try setting only a subset:

   ```python
   # In apply_precision_constraints.py, modify to use only first N layers:
   layer_names = {layer['name'] for layer in data['layers'][:100]}
   ```

4. **Check layer types**: Review the JSON to understand which types of layers need constraints.

5. **Precision constraints mode**: 
   - Use `obey` to force TensorRT to respect constraints
   - Use `prefer` to allow TensorRT to override if necessary for performance

## Mapping to ONNX Nodes

TensorRT layer names typically match ONNX node names, but optimizations may cause differences. To verify:

```bash
# Inspect ONNX model
polygraphy inspect model model.onnx --show-layers

# Inspect TensorRT network
polygraphy inspect model model.onnx --trt --show-layers
```

Compare the layer/node names and tensor names to understand the mapping.

## See Also

- [Working with Reduced Precision](../../../../how-to/work_with_reduced_precision.md)
- [Using Debug Precision Output Guide](../../../../how-to/use_debug_precision_output.md)
- [Adding Precision Constraints](../../run/08_adding_precision_constraints/)
- [Debugging Accuracy](../../../../how-to/debug_accuracy.md)
