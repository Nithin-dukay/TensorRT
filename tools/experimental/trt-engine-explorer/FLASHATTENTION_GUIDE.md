# FlashAttention and Quantization Visualization Guide

This guide explains how to use the enhanced tooltip features in TensorRT Engine Explorer (trex) to visualize FlashAttention usage and quantization information in your TensorRT engines.

## Overview

Starting with this update, trex provides enhanced visibility into:
- **FlashAttention Usage**: See which attention layers are using FlashAttention optimization
- **Quantization Modes**: View quantization information including implicit quantization modes
- **Fusion Types**: Understand what type of fusion is applied to layers
- **Activation Precision**: See quantization format for activation tensors

## Features

### 1. Priority Field Display

Important fields related to FlashAttention and quantization are now displayed prominently at the top of layer tooltips with visual indicators:

- ⚡ **FlashAttention Fields**: `UsesFlashAttention`, `FlashAttentionEnabled`
- 🔢 **Quantization Fields**: `QuantizationMode`, `ImplicitQuantization`
- ✦ **Fusion Fields**: `AttentionType`, `FusionType`

### 2. Enhanced Activation Tooltips

Activation tensors now show:
- Quantization status with 🔢 indicator for quantized types (INT8, INT4, FP8, FP4)
- Precision information
- Tensor size in MB or KB

## Example Tooltip Output

### Layer with FlashAttention and Quantization

```
⚡ FlashAttentionEnabled: True
⚡ UsesFlashAttention: True
🔢 ImplicitQuantization: INT8
🔢 QuantizationMode: implicit_int8
✦ AttentionType: fused_multihead_attention
✦ FusionType: myelin_fused_attention
---
HeadSize: 64
LayerType: Myelin
Metadata: Fused attention with FlashAttention optimization
Name: MultiHeadAttention_0
NumHeads: 12
TacticName: myelin_fused_mha_flashattention_int8
TacticValue: 0xa1b2c3d4e5f60789
```

### Regular Layer (Backward Compatible)

```
Groups: 1
HasBias: 1
HasReLU: 1
Kernel: [7, 7]
LayerType: CaskConvolution
Name: Conv_0 + Relu_1
OutMaps: 64
Stride: [2, 2]
TacticName: trt_turing_cutlass_image_network
TacticValue: 0xe2222883a6602489
```

### Quantized Activation Tensor

```
[32, 512, 768]
Int8 NCHW
🔢 Quantized: INT8
Size: 12.00 MB
```

## JSON Field Reference

The following fields are recognized and highlighted when present in the engine graph JSON:

| Field Name | Description | Indicator |
|------------|-------------|-----------|
| `UsesFlashAttention` | Boolean indicating FlashAttention usage | ⚡ |
| `FlashAttentionEnabled` | Alternative field for FlashAttention status | ⚡ |
| `QuantizationMode` | Quantization mode (e.g., "implicit_int8") | 🔢 |
| `ImplicitQuantization` | Implicit quantization type | 🔢 |
| `AttentionType` | Type of attention operation | ✦ |
| `FusionType` | Type of fusion applied | ✦ |

## How to Generate Engine JSON with These Fields

These fields are typically exported by TensorRT when:

1. **Building with Myelin Fusion**: Enable Myelin fusion for attention operations
2. **Using Quantization**: Build engines with INT8 or other quantization modes
3. **Engine Inspector**: Use TensorRT's Engine Inspector with detailed profiling verbosity

Example `trtexec` command:
```bash
trtexec --onnx=model.onnx \
        --saveEngine=model.engine \
        --profilingVerbosity=detailed \
        --int8 \
        --fp16 \
        --exportLayerInfo=model.engine.graph.json
```

## Backward Compatibility

The enhanced tooltip features are fully backward compatible:
- Existing engine JSON files without FlashAttention/quantization fields work as before
- No separator line is shown when priority fields are absent
- All existing fields continue to be displayed normally

## Testing

Test files are provided in the `tests/` directory:

1. **test_tooltip_simple.py**: Unit tests for tooltip logic
2. **test_backward_compat.py**: Backward compatibility verification
3. **test_flashattention.engine.graph.json**: Example engine with FlashAttention fields

Run tests:
```bash
cd tests
python3 test_tooltip_simple.py
python3 test_backward_compat.py
```

## Use Cases

### 1. Debugging Attention Performance

When investigating attention layer performance, you can now quickly see:
- Whether FlashAttention optimization is being used
- What quantization mode is applied
- The type of fusion (Myelin vs. other)

### 2. Quantization Analysis

For models with quantization:
- Identify which layers use implicit vs. explicit quantization
- See quantization precision for activations
- Verify quantization is applied where expected

### 3. Optimization Verification

After building an engine with specific optimizations:
- Confirm FlashAttention is enabled for attention layers
- Verify fusion types match expectations
- Check quantization modes are correct

## Visualization in Graphs

When generating engine graphs with trex, the enhanced tooltips appear when hovering over layers in the SVG/PNG output. This provides immediate visual feedback about:
- Which attention layers use FlashAttention
- Quantization status of layers and activations
- Fusion strategies employed by TensorRT

## Example Workflow

1. **Build Engine with Optimizations**:
   ```bash
   trtexec --onnx=transformer.onnx \
           --int8 --fp16 \
           --profilingVerbosity=detailed \
           --exportLayerInfo=transformer.engine.graph.json
   ```

2. **Load in trex**:
   ```python
   from trex import EnginePlan
   plan = EnginePlan("transformer.engine.graph.json")
   ```

3. **Inspect Layers**:
   ```python
   for layer in plan.layers:
       if 'Attention' in layer.name:
           print(f"Layer: {layer.name}")
           print(layer.tooltip())
   ```

4. **Generate Graph**:
   ```python
   from trex import to_dot, render_dot
   graph = to_dot(plan)
   render_dot(graph, "transformer_graph.svg")
   ```

5. **View in Browser**: Open the SVG file and hover over attention layers to see FlashAttention and quantization information.

## Troubleshooting

### Fields Not Showing Up

If FlashAttention or quantization fields are not appearing:

1. **Check TensorRT Version**: Ensure you're using TensorRT 8.6+ which supports these fields
2. **Profiling Verbosity**: Build engine with `--profilingVerbosity=detailed`
3. **Enable Optimizations**: Use `--int8`, `--fp16`, or other optimization flags
4. **Myelin Fusion**: Ensure Myelin fusion is enabled (usually automatic for attention layers)

### Emoji Not Displaying

If emoji indicators (⚡, 🔢, ✦) don't display correctly:
- Ensure your terminal/viewer supports UTF-8 encoding
- In SVG viewers, emoji should render correctly in modern browsers
- For text-only environments, the field names are still clearly visible

## Contributing

To add support for additional fields:

1. Edit `trex/layer.py` and add field names to `priority_fields` list
2. Add appropriate indicator logic in the tooltip generation
3. Update this guide with the new fields
4. Add test cases in `tests/test_tooltip_simple.py`

## Related Issues

- Issue #3243: Display FlashAttention usage in trex-tooltip
- TensorRT Engine Inspector Documentation: [Link](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#engine-inspector)

## Support

For questions or issues:
- Open an issue on the TensorRT GitHub repository
- Refer to TensorRT documentation for engine building options
- Check the trex README for general usage information
