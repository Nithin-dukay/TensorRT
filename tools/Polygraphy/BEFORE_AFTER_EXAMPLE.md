# Before and After Comparison

## Issue #4616: How to use polygraphy debug precision?

### BEFORE (Original Behavior)

When running:
```bash
polygraphy debug precision model.onnx --mode bisect --fp16 \
    --no-remove-intermediate \
    --check polygraphy run polygraphy_debug.engine --trt \
    --load-inputs net_input.json --load-outputs onnx_res.json \
    --atol 1e-3 --rtol 1e-3
```

**Output:**
```
[I] Starting iteration 1
[I] Selecting first 650 layer(s) to run in higher precision
[I] Building engine...
[I] Running check command...
[I] Check failed

[I] Starting iteration 2
[I] Selecting first 975 layer(s) to run in higher precision
[I] Building engine...
[I] Running check command...
[I] Check passed

...

[I] Starting iteration 12
[I] Selecting first 1301 layer(s) to run in higher precision
[I] Building engine...
[I] Running check command...
[I] Check passed

[I] To achieve acceptable accuracy, try running the first 1301 layer(s) in higher precision
[I] Finished 12 iteration(s) | Passed: 5/12 | Pass Rate: 41.666666666666664%
```

**Problems:**
- ❌ No information about which specific layers
- ❌ No layer names provided
- ❌ No way to map to ONNX nodes
- ❌ No actionable configuration file
- ❌ User must manually figure out which layers to configure

---

### AFTER (Enhanced Behavior)

When running the same command:
```bash
polygraphy debug precision model.onnx --mode bisect --fp16 \
    --no-remove-intermediate \
    --check polygraphy run polygraphy_debug.engine --trt \
    --load-inputs net_input.json --load-outputs onnx_res.json \
    --atol 1e-3 --rtol 1e-3
```

**Output:**
```
[I] Starting iteration 1
[I] Selecting first 650 layer(s) to run in higher precision
[I] Building engine...
[I] Running check command...
[I] Check failed

[I] Starting iteration 2
[I] Selecting first 975 layer(s) to run in higher precision
[I] Building engine...
[I] Running check command...
[I] Check passed

...

[I] Starting iteration 12
[I] Selecting first 1301 layer(s) to run in higher precision
[I] Building engine...
[I] Running check command...
[I] Check passed

[I] To achieve acceptable accuracy, try running the first 1301 layer(s) in higher precision

================================================================================
DETAILED LAYER INFORMATION
================================================================================
The following 1301 layer(s) should be set to higher precision:

Layer    0: Conv_0
            Type: LayerType.CONVOLUTION
            Inputs: input_image
            Outputs: Conv_0_output

Layer    1: Relu_1
            Type: LayerType.ACTIVATION
            Inputs: Conv_0_output
            Outputs: Relu_1_output

Layer    2: Conv_2
            Type: LayerType.CONVOLUTION
            Inputs: Relu_1_output, Conv_2_weight
            Outputs: Conv_2_output

Layer    3: BatchNorm_3
            Type: LayerType.SCALE
            Inputs: Conv_2_output, bn_scale, bn_bias
            Outputs: BatchNorm_3_output

Layer    4: Relu_4
            Type: LayerType.ACTIVATION
            Inputs: BatchNorm_3_output
            Outputs: Relu_4_output

...

Layer 1300: Dense_1300
            Type: LayerType.FULLY_CONNECTED
            Inputs: Flatten_1299_output, Dense_1300_weight
            Outputs: output_logits

================================================================================
Layer information saved to: polygraphy_precision_layers.json
Layer precisions configuration saved to: polygraphy_layer_precisions.json

To use this configuration, run:
  polygraphy run model.onnx --trt --layer-precisions polygraphy_layer_precisions.json
================================================================================

[I] Finished 12 iteration(s) | Passed: 5/12 | Pass Rate: 41.666666666666664%
```

**Generated Files:**

#### `polygraphy_precision_layers.json`
```json
[
  {
    "index": 0,
    "name": "Conv_0",
    "type": "LayerType.CONVOLUTION",
    "inputs": ["input_image"],
    "outputs": ["Conv_0_output"]
  },
  {
    "index": 1,
    "name": "Relu_1",
    "type": "LayerType.ACTIVATION",
    "inputs": ["Conv_0_output"],
    "outputs": ["Relu_1_output"]
  },
  {
    "index": 2,
    "name": "Conv_2",
    "type": "LayerType.CONVOLUTION",
    "inputs": ["Relu_1_output", "Conv_2_weight"],
    "outputs": ["Conv_2_output"]
  },
  ...
  {
    "index": 1300,
    "name": "Dense_1300",
    "type": "LayerType.FULLY_CONNECTED",
    "inputs": ["Flatten_1299_output", "Dense_1300_weight"],
    "outputs": ["output_logits"]
  }
]
```

#### `polygraphy_layer_precisions.json`
```json
{
  "Conv_0": "DataType.FLOAT32",
  "Relu_1": "DataType.FLOAT32",
  "Conv_2": "DataType.FLOAT32",
  "BatchNorm_3": "DataType.FLOAT32",
  "Relu_4": "DataType.FLOAT32",
  ...
  "Dense_1300": "DataType.FLOAT32"
}
```

**Benefits:**
- ✅ Complete list of layer names
- ✅ Layer types for understanding operations
- ✅ Input/output tensor names for ONNX mapping
- ✅ Ready-to-use JSON configuration file
- ✅ Clear instructions on how to apply the fix
- ✅ Structured data for further analysis

---

## How to Use the Generated Files

### 1. Review Layer Information
```bash
# View the detailed layer information
cat polygraphy_precision_layers.json | jq '.'

# Count layers by type
cat polygraphy_precision_layers.json | jq '[.[].type] | group_by(.) | map({type: .[0], count: length})'
```

### 2. Map to ONNX Nodes
```bash
# Inspect ONNX model
polygraphy inspect model model.onnx --show-layers > onnx_layers.txt

# Search for specific layer names or tensor names
grep "Conv_0" onnx_layers.txt
grep "Conv_0_output" onnx_layers.txt
```

### 3. Apply the Configuration
```bash
# Test with the configuration
polygraphy run model.onnx --trt --fp16 \
    --layer-precisions polygraphy_layer_precisions.json \
    --load-inputs net_input.json

# Build optimized engine
polygraphy convert model.onnx --trt --fp16 \
    --layer-precisions polygraphy_layer_precisions.json \
    -o optimized_model.engine
```

### 4. Customize the Configuration
```python
import json

# Load the configuration
with open('polygraphy_layer_precisions.json', 'r') as f:
    layer_precisions = json.load(f)

# Modify specific layers (e.g., only set convolutions to FP32)
with open('polygraphy_precision_layers.json', 'r') as f:
    layer_info = json.load(f)

custom_precisions = {}
for layer in layer_info:
    if 'CONVOLUTION' in layer['type']:
        custom_precisions[layer['name']] = 'DataType.FLOAT32'

# Save custom configuration
with open('custom_layer_precisions.json', 'w') as f:
    json.dump(custom_precisions, f, indent=2)

# Use custom configuration
# polygraphy run model.onnx --trt --fp16 --layer-precisions custom_layer_precisions.json
```

---

## Summary of Improvements

| Feature | Before | After |
|---------|--------|-------|
| Layer identification | ❌ Only count | ✅ Full details |
| Layer names | ❌ Not provided | ✅ All names listed |
| Layer types | ❌ Not provided | ✅ All types shown |
| Tensor names | ❌ Not provided | ✅ Inputs/outputs listed |
| Configuration file | ❌ Manual creation | ✅ Auto-generated |
| ONNX mapping | ❌ No guidance | ✅ Tensor names provided |
| Actionable output | ❌ Unclear | ✅ Clear instructions |
| Reproducibility | ❌ Difficult | ✅ Easy with JSON files |

---

## Real-World Impact

**Before**: Users had to:
1. Manually inspect the network
2. Guess which layers correspond to indices
3. Create configuration files by hand
4. Trial and error to find correct layers

**After**: Users can:
1. See all layer details immediately
2. Use generated configuration files directly
3. Map layers to ONNX nodes using tensor names
4. Share and reproduce configurations easily

**Time Saved**: From hours of manual work to minutes of automated analysis!
