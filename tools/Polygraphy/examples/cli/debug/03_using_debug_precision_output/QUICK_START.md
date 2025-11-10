# Quick Start: Using Debug Precision Output

## TL;DR

After running `polygraphy debug precision`, you'll get:
1. A detailed console output showing layer names and types
2. A `polygraphy_debug_layers.json` file with complete layer information

Use the provided `apply_precision_constraints.py` script to automatically apply the constraints:

```bash
polygraphy run model.onnx \
    --trt --fp16 \
    --precision-constraints obey \
    --trt-network-postprocess-script apply_precision_constraints.py \
    --save-engine constrained_engine.trt
```

## Complete Workflow (5 Steps)

### 1. Generate Reference Outputs
```bash
polygraphy run model.onnx --onnxrt \
    --save-inputs inputs.json \
    --save-outputs golden_outputs.json
```

### 2. Run Debug Precision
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

**Output**: Console shows layer details + `polygraphy_debug_layers.json` is created

### 3. Review the Results
```bash
# Quick look at the JSON file
cat polygraphy_debug_layers.json | head -50

# Or use jq for better formatting
cat polygraphy_debug_layers.json | jq '.summary'
```

### 4. Apply Constraints
```bash
polygraphy run model.onnx \
    --trt --fp16 \
    --precision-constraints obey \
    --trt-network-postprocess-script apply_precision_constraints.py \
    --save-engine constrained_engine.trt
```

### 5. Verify
```bash
polygraphy run constrained_engine.trt \
    --trt \
    --load-inputs inputs.json \
    --load-outputs golden_outputs.json \
    --atol 1e-3 --rtol 1e-3
```

## Alternative: Generate Command Line

If you prefer using `--layer-precisions` instead of a script:

```bash
python generate_precision_command.py
```

This outputs a complete command with all layer precisions specified.

## What's in the JSON File?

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
      "name": "Conv_0",
      "type": "LayerType.CONVOLUTION",
      "inputs": ["input"],
      "outputs": ["conv_output"]
    }
  ]
}
```

## Common Issues

### Too Many Layers Need Float32?

Try setting only a subset. Edit `apply_precision_constraints.py`:

```python
# Only use first 100 layers
layer_names = {layer['name'] for layer in data['layers'][:100]}
```

### Layer Names Don't Match ONNX?

TensorRT may optimize/fuse layers. Use:

```bash
polygraphy inspect model model.onnx --trt --show-layers
```

to see the actual TensorRT network structure.

### Performance Impact?

Use `--precision-constraints prefer` instead of `obey` to allow TensorRT some flexibility:

```bash
polygraphy run model.onnx \
    --trt --fp16 \
    --precision-constraints prefer \
    --trt-network-postprocess-script apply_precision_constraints.py
```

## Need More Help?

See the full [README.md](README.md) for detailed explanations and advanced usage.
