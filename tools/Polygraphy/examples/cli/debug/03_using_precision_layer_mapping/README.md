# Using Layer Mapping with Debug Precision

## Introduction

This example demonstrates how to use the enhanced layer mapping features in `polygraphy debug precision` to identify and configure layers that need higher precision.

## Running the Example

### Step 1: Run Debug Precision

First, run the debug precision tool on your model:

```bash
polygraphy debug precision model.onnx \
    --mode bisect \
    --fp16 \
    --save-layer-info layer_mapping.json \
    --check polygraphy run polygraphy_debug.engine \
        --trt \
        --load-inputs input_data.json \
        --load-outputs reference_outputs.json \
        --atol 1e-3 \
        --rtol 1e-3
```

This will:
1. Create `layer_mapping.json` with detailed layer information
2. Iteratively test different layer precision configurations
3. Output which layers need higher precision

### Step 2: Review the Layer Mapping

Examine the generated `layer_mapping.json`:

```bash
cat layer_mapping.json | head -50
```

The file contains:
```json
{
  "total_layers": 150,
  "layers": [
    {
      "index": 0,
      "name": "Conv_0",
      "type": "CONVOLUTION",
      "inputs": ["input"],
      "outputs": ["conv_output_0"]
    },
    ...
  ]
}
```

### Step 3: Extract Layer Names

Use the provided Python script to extract layer names:

```bash
python extract_layer_names.py layer_mapping.json 50
```

This will create `layer_precisions.txt` with the first 50 layers that need higher precision.

### Step 4: Apply Precision Constraints

Use the extracted layer names to build your engine with precision constraints:

```bash
polygraphy run model.onnx \
    --trt \
    --fp16 \
    --layer-precisions $(cat layer_precisions.txt | tr '\n' ' ') \
    --save-engine final_engine.trt
```

### Step 5: Verify Accuracy

Verify that the engine meets your accuracy requirements:

```bash
polygraphy run final_engine.trt \
    --trt \
    --load-inputs input_data.json \
    --load-outputs reference_outputs.json \
    --atol 1e-3 \
    --rtol 1e-3
```

## Understanding the Output

### During Debug Iterations

You'll see output like:

```
[I] Selecting first 75 layer(s) to run in higher precision
[I] Marked 75 layer(s) to run in float32 precision
[I] Marked layers (showing first 5 and last 5 of 75):
[I]   [   0] Conv_0
[I]   [   1] Relu_1
[I]   [   2] Conv_2
[I]   [   3] Relu_3
[I]   [   4] MaxPool_4
[I]   ... (65 more layers) ...
[I]   [  70] Conv_70
[I]   [  71] Relu_71
[I]   [  72] Conv_72
[I]   [  73] Relu_73
[I]   [  74] Add_74
```

### Final Report

When complete, you'll see:

```
[I] ================================================================================
[I] LAYER MAPPING INFORMATION
[I] ================================================================================
[I] 
[I] Layers that need higher precision (total: 50 layers):
[I] 
[I]   [   0] Conv_0                                             | Type: CONVOLUTION
[I]   [   1] Relu_1                                             | Type: ACTIVATION
[I]   ...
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
[I]     ...
```

## Helper Script

The `extract_layer_names.py` script helps you extract layer names from the mapping file:

```python
#!/usr/bin/env python3
import json
import sys

def extract_layer_names(mapping_file, num_layers):
    """Extract layer names from the mapping file."""
    with open(mapping_file, 'r') as f:
        data = json.load(f)
    
    layers = data['layers'][:num_layers]
    layer_precisions = [f'"{layer["name"]}:float32"' for layer in layers]
    
    # Save to file
    with open('layer_precisions.txt', 'w') as f:
        for lp in layer_precisions:
            f.write(f'{lp}\n')
    
    print(f"Extracted {len(layer_precisions)} layer names to layer_precisions.txt")
    print(f"\nFirst 5 layers:")
    for lp in layer_precisions[:5]:
        print(f"  {lp}")
    
    if len(layer_precisions) > 5:
        print(f"  ... and {len(layer_precisions) - 5} more")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python extract_layer_names.py <mapping_file> <num_layers>")
        sys.exit(1)
    
    mapping_file = sys.argv[1]
    num_layers = int(sys.argv[2])
    
    extract_layer_names(mapping_file, num_layers)
```

## Advanced Usage

### Filtering by Layer Type

You can filter layers by type before applying precision constraints:

```python
import json

with open('layer_mapping.json', 'r') as f:
    data = json.load(f)

# Only mark convolution layers
conv_layers = [layer for layer in data['layers'] 
               if layer['type'] == 'CONVOLUTION']

layer_precisions = [f'"{layer["name"]}:float32"' for layer in conv_layers]
```

### Analyzing Layer Distribution

Understand which layer types are most common:

```python
import json
from collections import Counter

with open('layer_mapping.json', 'r') as f:
    data = json.load(f)

layer_types = [layer['type'] for layer in data['layers']]
type_counts = Counter(layer_types)

print("Layer type distribution:")
for layer_type, count in type_counts.most_common():
    print(f"  {layer_type}: {count}")
```

## Tips

1. **Start with bisect mode**: It's faster than linear mode for large networks
2. **Use appropriate tolerances**: Too strict tolerances may require marking too many layers
3. **Check the mapping file first**: Understand your network structure before applying constraints
4. **Iterate if needed**: You may need to adjust the number of layers marked for optimal accuracy/performance trade-off

## See Also

- [How-to: Using Debug Precision Layer Mapping](../../how-to/use_debug_precision_layer_mapping.md)
- [How-to: Working With Reduced Precision](../../how-to/work_with_reduced_precision.md)
- [Example: Adding Precision Constraints](../run/08_adding_precision_constraints/)
