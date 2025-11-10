# Solution for GitHub Issue #3243: Enhanced Myelin Attention Fusion and FlashAttention Information in trex-tooltip

## Problem Statement

When attention operations get fused into a single operation with Myelin in TensorRT, the trex-tooltip (from TensorRT Engine Explorer tool) doesn't clearly indicate:
1. Whether FlashAttention or proper fusion is being used
2. Whether quantization (especially implicit quantization) is being applied under the hood

## Solution Overview

Enhanced the `Layer` class in `tools/experimental/trt-engine-explorer/trex/layer.py` to provide detailed information about:
- **Myelin layers**: Explicit identification of Myelin/kgen layers
- **Attention operations**: Detection of attention-related layers
- **Fusion types**: Identification of FlashAttention, FMHA, and other fusion patterns
- **Quantization**: Both explicit (QDQ) and implicit quantization detection
- **Tactic information**: Parsed tactic names showing SM architecture, precision, tile sizes, and kernel types

## Changes Made

### File Modified: `tools/experimental/trt-engine-explorer/trex/layer.py`

#### 1. New Helper Methods Added

##### `_is_myelin_layer(self) -> bool`
- Detects if a layer is a Myelin or kgen layer
- Checks for 'Myelin' or 'kgen' in the LayerType field
- Returns: Boolean indicating if this is a Myelin layer

##### `_is_attention_layer(self) -> bool`
- Detects if a layer is part of an attention operation
- Checks layer name for attention-related keywords: 'attention', 'qkv', 'softmax', 'matmul', 'bmm', 'query', 'key', 'value'
- Also checks Operations/Instructions fields for attention patterns
- Returns: Boolean indicating if this is an attention layer

##### `_detect_fusion_type(self) -> str`
- Identifies the type of fusion used in the layer
- Detects:
  - Myelin Fusion
  - Fused activations (ReLU, etc.)
  - PointWise fusion with operation count
  - FlashAttention (from tactic name)
  - Fused Multi-Head Attention (FMHA)
  - XMMA Attention Kernels
- Returns: String describing fusion type(s), or "No Fusion Detected"

##### `_get_quantization_info(self) -> Dict[str, str]`
- Extracts comprehensive quantization information
- Detects:
  - Explicit QDQ (from Origin field)
  - Implicit quantization (from input/output precisions)
  - Quantized weights (INT8, INT4, FP8, FP4)
  - Mixed precision usage
- Returns: Dictionary with quantization details

##### `_parse_tactic_name(self) -> Dict[str, str]`
- Parses tactic names to extract meaningful information
- Extracts:
  - SM architecture (e.g., SM80, SM90)
  - Precision hints (FP16, FP32, INT8, FP8)
  - Tile sizes (e.g., 256x64x32)
  - Kernel types (XMMA/Tensor Core, cuDNN, cuBLAS)
- Returns: Dictionary with parsed tactic information

#### 2. Enhanced `tooltip()` Method

The tooltip now displays information in structured sections:

```
=== MYELIN LAYER ===                    (if applicable)
Fusion: [fusion type details]

⚠ Attention Operation Detected          (if applicable)

=== QUANTIZATION INFO ===               (if applicable)
mode: [Explicit QDQ / Implicit Quantization]
input_precision: [precision types]
output_precision: [precision types]
weights: [weight precision]
mixed_precision: [Yes/No]

=== TACTIC INFO ===                     (if applicable)
sm_arch: [SM architecture]
precision: [precision types]
tile_size: [tile dimensions]
kernel_type: [kernel type]

=== LAYER DETAILS ===
[Original layer information]
```

## Usage Examples

### Example 1: Myelin Layer with FlashAttention

**Input Layer Data:**
```json
{
  "Name": "myelin_flash_attention",
  "LayerType": "Myelin",
  "TacticName": "sm90_flash_attention_fp16_tilesize128x128x64",
  "Inputs": [...],
  "Outputs": [...]
}
```

**Enhanced Tooltip Output:**
```
=== MYELIN LAYER ===
Fusion: Myelin Fusion + FlashAttention

⚠ Attention Operation Detected

=== TACTIC INFO ===
sm_arch: SM90
precision: FP16
tile_size: 128x128x64

=== LAYER DETAILS ===
LayerType: Myelin
Name: myelin_flash_attention
TacticName: sm90_flash_attention_fp16_tilesize128x128x64
...
```

### Example 2: INT8 Quantized Convolution

**Input Layer Data:**
```json
{
  "Name": "conv_int8",
  "LayerType": "CaskConvolution",
  "Activation": "RELU",
  "Weights": {"Type": "Int8", "Count": 9408},
  "Inputs": [{"Format/Datatype": "Four wide channel vectorized row major Int8 format"}],
  "Outputs": [{"Format/Datatype": "Row major linear FP32"}]
}
```

**Enhanced Tooltip Output:**
```
Fusion: Fused RELU

=== QUANTIZATION INFO ===
mode: Implicit Quantization
input_precision: INT8
output_precision: FP32
weights: Int8
mixed_precision: Yes

=== LAYER DETAILS ===
Activation: RELU
LayerType: CaskConvolution
Name: conv_int8
...
```

### Example 3: Explicit QDQ Layer

**Input Layer Data:**
```json
{
  "Name": "QuantizeLinear_2",
  "LayerType": "Reformat",
  "Origin": "QDQ",
  "Inputs": [{"Format/Datatype": "Row major linear FP32"}],
  "Outputs": [{"Format/Datatype": "Row major Int8 format"}]
}
```

**Enhanced Tooltip Output:**
```
=== QUANTIZATION INFO ===
mode: Explicit QDQ
input_precision: FP32
output_precision: INT8
mixed_precision: Yes

=== LAYER DETAILS ===
LayerType: Reformat
Name: QuantizeLinear_2
Origin: QDQ
...
```

## Benefits

1. **Clear Myelin Identification**: Users can immediately see when Myelin fusion is being used
2. **FlashAttention Detection**: Explicit indication when FlashAttention is employed
3. **Quantization Transparency**: Both explicit and implicit quantization are clearly shown
4. **Tactic Insights**: Parsed tactic information provides actionable details about kernel selection
5. **Backward Compatibility**: Regular layers continue to work as before
6. **Structured Information**: Enhanced sections make it easy to find specific information

## Testing

Comprehensive tests were created to verify:
- ✓ Myelin layer detection
- ✓ FlashAttention identification
- ✓ Attention layer detection
- ✓ Implicit quantization detection
- ✓ Explicit QDQ detection
- ✓ Tactic name parsing
- ✓ Backward compatibility with regular layers

All tests pass successfully.

## Technical Details

### Detection Patterns

**FlashAttention Detection:**
- Tactic name contains 'flash'
- Example: `sm90_flash_attention_fp16_tilesize128x128x64`

**FMHA Detection:**
- Tactic name contains 'fmha' or 'multihead'
- Example: `sm80_xmma_fmha_fp16_128x64x32`

**Implicit Quantization Detection:**
- Input/output precisions include INT8, INT4, FP8, or FP4
- No explicit QDQ origin
- Mixed precision between inputs, outputs, and weights

**Myelin Layer Detection:**
- LayerType contains 'Myelin' or 'kgen'
- Uses TacticName instead of TacticValue (as per TensorRT documentation)

### Compatibility

- **TensorRT Versions**: Compatible with TensorRT 8.x, 9.x, and 10.x
- **Python Version**: Python 3.6+
- **Dependencies**: No new dependencies added
- **Backward Compatibility**: Fully maintained for non-Myelin layers

## Future Enhancements

Potential future improvements:
1. Add more fusion pattern detection (e.g., specific attention variants)
2. Include performance hints based on detected patterns
3. Add warnings for suboptimal configurations
4. Export enhanced information to structured formats (JSON, CSV)

## References

- TensorRT Engine Explorer: `/tools/experimental/trt-engine-explorer/`
- TensorRT IEngineInspector API: `/include/NvInferRuntime.h`
- Polygraphy Myelin handling: `/tools/Polygraphy/polygraphy/backend/trt/util.py`

## Author

Solution implemented for GitHub Issue #3243
