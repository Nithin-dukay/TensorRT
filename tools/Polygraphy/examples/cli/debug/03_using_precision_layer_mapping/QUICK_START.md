# Quick Start: Debug Precision with Layer Mapping

## TL;DR

```bash
# 1. Run debug precision (creates layer_mapping.json automatically)
polygraphy debug precision model.onnx --mode bisect --fp16 \
    --check polygraphy run polygraphy_debug.engine --trt \
        --load-inputs input.json --load-outputs reference.json \
        --atol 1e-3 --rtol 1e-3

# 2. Extract layer names (replace 1301 with the number from step 1)
python extract_layer_names.py precision_layer_mapping.json 1301

# 3. Apply precision constraints
polygraphy run model.onnx --trt --fp16 \
    --layer-precisions $(cat layer_precisions.txt | tr '\n' ' ') \
    --save-engine final_engine.trt
```

## What's New?

The `polygraphy debug precision` tool now:
- ✅ Creates a JSON file with complete layer information
- ✅ Shows layer names during debugging (not just indices)
- ✅ Provides actionable examples in the final report
- ✅ Includes a helper script to extract layer names

## Common Commands

### Run debug precision with custom mapping file
```bash
polygraphy debug precision model.onnx --fp16 \
    --save-layer-info my_layers.json \
    --check ...
```

### Extract first N layers
```bash
python extract_layer_names.py layer_mapping.json 100
```

### Extract only specific layer types
```bash
python extract_layer_names.py layer_mapping.json \
    --filter-type CONVOLUTION ACTIVATION
```

### Show layer statistics
```bash
python extract_layer_names.py layer_mapping.json --stats
```

### Use custom output file
```bash
python extract_layer_names.py layer_mapping.json 100 \
    -o my_precisions.txt
```

## Understanding the Output

### During Debug:
```
[I] Marked 512 layer(s) to run in float32 precision
[I] Marked layers (showing first 5 and last 5 of 512):
[I]   [   0] Conv_0
[I]   [   1] Relu_1
[I]   [   2] Conv_2
[I]   [   3] Relu_3
[I]   [   4] MaxPool_4
[I]   ... (502 more layers) ...
```

### Final Report:
```
[I] ================================================================================
[I] LAYER MAPPING INFORMATION
[I] ================================================================================
[I] Layers that need higher precision (total: 1301 layers):
[I]   [   0] Conv_0                                             | Type: CONVOLUTION
[I]   [   1] Relu_1                                             | Type: ACTIVATION
[I]   ...
```

### Layer Mapping JSON:
```json
{
  "total_layers": 2048,
  "layers": [
    {
      "index": 0,
      "name": "Conv_0",
      "type": "CONVOLUTION",
      "inputs": ["input"],
      "outputs": ["conv_output_0"]
    }
  ]
}
```

## Troubleshooting

### Q: Layer names don't match my ONNX nodes
**A:** TensorRT may rename layers during optimization. Use the input/output tensor names in the mapping file to trace back to ONNX nodes.

### Q: Too many layers need higher precision
**A:** This might indicate the model is inherently sensitive to reduced precision. Consider:
- Adjusting accuracy thresholds
- Using Quantization Aware Training (QAT)
- Checking input preprocessing

### Q: extract_layer_names.py not found
**A:** Make sure you're in the correct directory:
```bash
cd tools/Polygraphy/examples/cli/debug/03_using_precision_layer_mapping
```

## Tips

💡 **Use bisect mode** - It's faster than linear for large networks

💡 **Check the mapping file first** - Understand your network structure before applying constraints

💡 **Start with fewer layers** - You can always add more if needed

💡 **Use verbose logging** - Add `-v` or `-vv` for more details

💡 **Filter by type** - Focus on specific layer types (e.g., only convolutions)

## Full Documentation

- [Complete How-To Guide](../../../how-to/use_debug_precision_layer_mapping.md)
- [Detailed Example](README.md)
- [Working With Reduced Precision](../../../how-to/work_with_reduced_precision.md)

## Need Help?

Run the helper script with `--help`:
```bash
python extract_layer_names.py --help
```

Or check the test script:
```bash
python test_layer_mapping.py
```
