# TREx Tooltip Enhancement: FlashAttention and Quantization Information

## Overview

This enhancement adds visibility into FlashAttention usage and quantization modes in TensorRT Engine Explorer (TREx) tooltips. When hovering over layers in the engine graph visualization, users can now see:

1. **FlashAttention Detection**: Whether a layer uses FlashAttention optimization
2. **Quantization Information**: Quantization mode details including implicit quantization

## Features

### FlashAttention Detection

The tooltip now automatically detects and displays FlashAttention usage by analyzing:

- **TacticName**: Searches for keywords like `flash`, `fmha`, `flashattention`
- **Metadata**: Checks layer metadata for attention-related information
- **LayerType**: Identifies attention-specific layer types

When FlashAttention is detected, the tooltip displays:
```
=== ATTENTION INFO ===
FlashAttention: YES
=====================
```

### Quantization Information

The tooltip extracts and displays quantization information from:

- **QuantizationMode**: Explicit quantization mode field
- **ImplicitQuantization**: Implicit quantization flag
- **Origin**: QDQ (Quantize-Dequantize) operations
- **Precision Analysis**: Detects quantization from precision changes (INT8, INT4, FP8)

When quantization is detected, the tooltip displays:
```
=== QUANTIZATION INFO ===
Mode: Implicit INT8
Implicit: True
Type: QDQ
Input Precision: FP16
Output Precision: INT8
=========================
```

## Example Tooltip Output

### Layer with FlashAttention and Quantization
```
=== ATTENTION INFO ===
FlashAttention: YES
=====================
=== QUANTIZATION INFO ===
Mode: Implicit INT8
Implicit: True
=========================
LayerType: Myelin
Name: quantized_flash_attention
TacticName: fmha_int8_kernel
...
```

### Regular Layer (No Special Features)
```
LayerType: Convolution
Name: conv_layer_1
TacticName: standard_conv_kernel
...
```

## Implementation Details

### Modified Files

- **`trex/layer.py`**: Enhanced the `Layer` class with:
  - `_detect_flash_attention()`: Detects FlashAttention usage
  - `_get_quantization_info()`: Extracts quantization information
  - `tooltip()`: Enhanced to display the new information prominently

### Detection Logic

#### FlashAttention Detection
```python
def _detect_flash_attention(self):
    # Check TacticName
    tactic_name = self.raw_dict.get('TacticName', '').lower()
    if any(keyword in tactic_name for keyword in ['flash', 'fmha', 'flashattention']):
        return True
    
    # Check Metadata
    metadata = self.raw_dict.get('Metadata', '').lower()
    if any(keyword in metadata for keyword in ['flash', 'fmha', 'flashattention']):
        return True
    
    # Check LayerType
    layer_type = self.raw_dict.get('LayerType', '').lower()
    if 'flashattention' in layer_type:
        return True
    
    return False
```

#### Quantization Detection
```python
def _get_quantization_info(self):
    quant_info = {}
    
    # Check explicit fields
    if 'QuantizationMode' in self.raw_dict:
        quant_info['mode'] = self.raw_dict['QuantizationMode']
    
    if 'ImplicitQuantization' in self.raw_dict:
        quant_info['implicit'] = self.raw_dict['ImplicitQuantization']
    
    # Check QDQ origin
    if self.raw_dict.get('Origin') == 'QDQ':
        quant_info['type'] = 'QDQ'
    
    # Detect from precision changes
    if self.inputs and self.outputs:
        input_precisions = set(inp.precision for inp in self.inputs)
        output_precisions = set(out.precision for out in self.outputs)
        quant_precisions = {'INT8', 'INT4', 'FP8'}
        
        if (input_precisions & quant_precisions) or (output_precisions & quant_precisions):
            quant_info['detected_precisions'] = {
                'input': list(input_precisions),
                'output': list(output_precisions)
            }
    
    return quant_info if quant_info else None
```

## Backward Compatibility

The enhancement is fully backward compatible:

- Layers without FlashAttention or quantization fields work normally
- No changes to existing tooltip behavior for regular layers
- Only adds information when relevant fields are detected
- No breaking changes to the API

## Testing

Comprehensive tests are provided in `test_tooltip_simple.py`:

```bash
cd tools/experimental/trt-engine-explorer
python3 test_tooltip_simple.py
```

Test coverage includes:
- FlashAttention detection (positive and negative cases)
- Quantization detection (multiple modes)
- Combined features (FlashAttention + quantization)
- Backward compatibility (minimal layer dictionaries)

## Usage

No changes are required to use this feature. Simply:

1. Generate an engine graph JSON with TensorRT
2. Load it in TREx as usual
3. Hover over layers in the graph visualization
4. The enhanced tooltips will automatically display FlashAttention and quantization information when present

## Use Cases

### Debugging Myelin Fusion
When debugging Myelin's fused attention operations, you can now:
- Quickly identify which layers use FlashAttention
- Verify that attention fusion is working as expected
- Compare different engine builds to see FlashAttention adoption

### Quantization Analysis
When analyzing quantized models, you can:
- See which layers use implicit quantization
- Identify QDQ operations
- Track precision changes throughout the network
- Verify quantization strategy implementation

## Future Enhancements

Potential future improvements:
- Add more attention variants (e.g., Multi-Query Attention, Grouped-Query Attention)
- Display quantization calibration information
- Show performance impact of FlashAttention vs standard attention
- Add filtering/highlighting for layers with specific features

## Related Issues

- Issue #3243: Request for FlashAttention visibility in trex-tooltip
- Addresses user need to understand Myelin fusion decisions
- Improves debugging experience for quantized models

## Contributing

To extend this feature:

1. Modify detection logic in `_detect_flash_attention()` or `_get_quantization_info()`
2. Update tooltip formatting in `tooltip()` method
3. Add tests to `test_tooltip_simple.py`
4. Update this documentation

## License

This enhancement follows the same Apache 2.0 license as TensorRT OSS.
