# Using Debug Precision Output to Identify Layers

## Overview

When using `polygraphy debug precision` to debug mixed precision accuracy issues, the tool now provides detailed information about which specific layers need to be set to higher precision. This guide explains how to interpret and use this information.

## Understanding the Output

After running `polygraphy debug precision`, you'll see output similar to:

```
[I] To achieve acceptable accuracy, try running the first 1301 layer(s) in higher precision

================================================================================
DETAILED LAYER INFORMATION
================================================================================

Layers to run in higher precision (indices 0 to 1300):

  [   0] input_layer_name                                  | Type: LayerType.INPUT
  [   1] conv1                                             | Type: LayerType.CONVOLUTION
  [   2] relu1                                             | Type: LayerType.ACTIVATION
  ...
  [1298] final_conv                                        | Type: LayerType.CONVOLUTION
  [1299] output_reshape                                    | Type: LayerType.SHUFFLE
  [1300] output_layer                                      | Type: LayerType.OUTPUT

================================================================================
HOW TO USE THIS INFORMATION
================================================================================
```

## Generated Files

The tool automatically generates a file named `polygraphy_debug_layers.json` containing:

- Complete list of all layers that need higher precision
- Layer indices, names, types
- Input and output tensor names for each layer
- Usage instructions and examples

### Example JSON Structure

```json
{
  "summary": {
    "total_layers_in_network": 2500,
    "layers_needing_higher_precision": 1301,
    "direction": "forward",
    "layer_range": "0 to 1300"
  },
  "layers": [
    {
      "index": 0,
      "name": "input_layer_name",
      "type": "LayerType.INPUT",
      "inputs": [],
      "outputs": ["input_tensor"]
    },
    {
      "index": 1,
      "name": "conv1",
      "type": "LayerType.CONVOLUTION",
      "inputs": ["input_tensor", "conv1_weights"],
      "outputs": ["conv1_output"]
    }
  ],
  "usage_instructions": {
    "layer_precisions_option": "Use --layer-precisions <layer_name>:float32 for each layer",
    "example": "--layer-precisions input_layer_name:float32",
    "network_script": "See examples/cli/run/08_adding_precision_constraints/ for script-based approach"
  }
}
```

## Method 1: Using --layer-precisions Option

You can specify individual layers by name using the `--layer-precisions` option:

```bash
polygraphy run model.onnx \
    --trt --fp16 \
    --layer-precisions conv1:float32 relu1:float32 conv2:float32 \
    --precision-constraints obey
```

### For Many Layers

If you need to set many layers to float32, you can generate the command from the JSON file:

```python
import json

# Read the layer information
with open('polygraphy_debug_layers.json', 'r') as f:
    data = json.load(f)

# Generate layer precision arguments
layer_args = ' '.join([f"{layer['name']}:float32" for layer in data['layers']])
print(f"--layer-precisions {layer_args}")
```

## Method 2: Using a Network Postprocessing Script

For more complex scenarios, create a Python script to set layer precisions programmatically:

### Example: set_precisions.py

```python
import tensorrt as trt

def postprocess(network):
    """
    Set specific layers to run in float32 precision.
    This function is called by Polygraphy after the network is parsed.
    """
    # Read the layer information from the debug output
    import json
    with open('polygraphy_debug_layers.json', 'r') as f:
        data = json.load(f)
    
    # Get the list of layer names that need higher precision
    layer_names_to_constrain = {layer['name'] for layer in data['layers']}
    
    # Iterate through the network and set precisions
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        if layer.name in layer_names_to_constrain:
            layer.precision = trt.float32
            layer.set_output_type(0, trt.float32)
            print(f"Set layer {layer.name} to float32")
    
    return network
```

### Using the Script

```bash
polygraphy run model.onnx \
    --trt --fp16 \
    --precision-constraints obey \
    --trt-network-postprocess-script set_precisions.py
```

## Method 3: Mapping to ONNX Nodes

TensorRT layer names often correspond to ONNX node names, but the mapping isn't always 1:1 due to optimizations. To understand the mapping:

### Step 1: Inspect Your ONNX Model

```bash
polygraphy inspect model model.onnx --show-layers
```

This will show all ONNX nodes with their names and types.

### Step 2: Compare with TensorRT Network

```bash
polygraphy inspect model model.onnx --trt --show-layers
```

This shows the TensorRT network layers after parsing the ONNX model.

### Step 3: Cross-Reference

Compare the layer names and tensor names between ONNX and TensorRT:

- TensorRT layers often have the same names as ONNX nodes
- Check input/output tensor names in the JSON file
- Tensor names usually match between ONNX and TensorRT

## Method 4: Iterative Refinement

If setting all identified layers to float32 causes performance issues, you can iteratively refine:

### Step 1: Start with a Subset

Try setting only the first N layers to float32:

```python
# set_precisions_subset.py
import tensorrt as trt
import json

def postprocess(network):
    with open('polygraphy_debug_layers.json', 'r') as f:
        data = json.load(f)
    
    # Only set first 100 layers to float32
    layer_names = {layer['name'] for layer in data['layers'][:100]}
    
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        if layer.name in layer_names:
            layer.precision = trt.float32
    
    return network
```

### Step 2: Test and Adjust

Run your accuracy tests and adjust the number of layers as needed.

## Complete Example Workflow

Here's a complete workflow for debugging precision issues:

### 1. Initial Debug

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

### 2. Review Output

Check the console output and `polygraphy_debug_layers.json` file.

### 3. Create Precision Script

```python
# apply_precision_constraints.py
import tensorrt as trt
import json

def postprocess(network):
    with open('polygraphy_debug_layers.json', 'r') as f:
        data = json.load(f)
    
    layer_names = {layer['name'] for layer in data['layers']}
    
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        if layer.name in layer_names:
            layer.precision = trt.float32
            # Optionally set output types
            for j in range(layer.num_outputs):
                layer.set_output_type(j, trt.float32)
    
    return network
```

### 4. Build Engine with Constraints

```bash
polygraphy run model.onnx \
    --trt --fp16 \
    --precision-constraints obey \
    --trt-network-postprocess-script apply_precision_constraints.py \
    --save-engine constrained_engine.trt
```

### 5. Verify Accuracy

```bash
polygraphy run constrained_engine.trt \
    --trt \
    --load-inputs inputs.json \
    --load-outputs golden_outputs.json \
    --atol 1e-3 --rtol 1e-3
```

## Tips and Best Practices

1. **Start with Bisect Mode**: Use `--mode bisect` for faster convergence when you have many layers.

2. **Use Forward Direction**: The default `--direction forward` usually gives better results as errors tend to accumulate from inputs to outputs.

3. **Check Layer Types**: Some layer types (like CONSTANT) are automatically excluded. Review the layer types in the JSON file to understand what's being constrained.

4. **Precision Constraints**: Use `--precision-constraints obey` to force TensorRT to respect your constraints, or `prefer` to allow TensorRT to override if necessary.

5. **Performance vs Accuracy**: Setting many layers to float32 may impact performance. Consider:
   - Testing with subsets of layers
   - Profiling the engine to identify performance bottlenecks
   - Using `--precision-constraints prefer` to allow some flexibility

6. **Verify with ONNX Runtime**: Before debugging TensorRT precision, verify that the model can run accurately in FP16 with ONNX Runtime:
   ```bash
   polygraphy run model.onnx --onnxrt --fp-to-fp16
   ```

## Troubleshooting

### Issue: Layer names don't match ONNX nodes

**Solution**: TensorRT may fuse or optimize layers. Use `polygraphy inspect model` to see the actual TensorRT network structure.

### Issue: Too many layers need float32

**Solution**: This might indicate the model isn't suitable for FP16. Consider:
- Retraining with mixed precision
- Using quantization-aware training
- Checking if input normalization is appropriate

### Issue: Setting layers to float32 doesn't improve accuracy

**Solution**: 
- Verify you're using `--precision-constraints obey`
- Check that the layer names are correct
- Try setting output types explicitly in your script
- Review the TensorRT build logs for warnings

## See Also

- [Working with Reduced Precision](work_with_reduced_precision.md)
- [Adding Precision Constraints Example](../examples/cli/run/08_adding_precision_constraints/)
- [Debugging Accuracy Issues](debug_accuracy.md)
- [TensorRT Developer Guide - Reduced Precision](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#reduced-precision)
