# Attention Fusion and FlashAttention Detection in TensorRT Engine Explorer

## Overview

This document describes the enhanced tooltip functionality in TensorRT Engine Explorer (trex) that provides visibility into attention fusion implementations, including FlashAttention usage and quantization modes.

## Issue Background

GitHub Issue #3243 requested better visibility into:
- Whether Myelin-fused attention operations use FlashAttention or other fusion implementations
- Whether implicit quantization is being used in attention operations
- The specific fusion implementation type

## Solution

The `trex/layer.py` module has been enhanced with intelligent detection methods that analyze layer metadata to identify and display attention fusion details in tooltips.

## Features

### 1. Attention Fusion Type Detection

The tooltip now identifies the following attention fusion types:

- **Fused MultiHead Attention v2**: Detected from tactic names containing `fmha` or `fused_multihead_attention` with `_v2_` pattern
- **Fused MultiHead Attention**: Standard fused multihead attention implementation
- **FlashAttention**: Memory-efficient attention implementation
- **QKV-to-Context Plugin (Fused Attention)**: Plugin-based fused attention (e.g., BERT plugins)
- **Myelin Fused Attention**: Myelin-optimized attention operations

### 2. Quantization Mode Detection

The tooltip identifies precision and quantization modes:

- **Implicit INT8 (Interleaved)**: INT8 quantization with interleaved format, often indicating implicit quantization
- **INT8**: Standard INT8 quantization
- **FP8**: 8-bit floating point precision
- **FP16**: Half precision floating point
- **Other precisions**: Detected from input tensor precision

### 3. Kernel Optimization Variants

The tooltip shows specific kernel optimizations:

- **No-Loop**: Unrolled kernel variant for better performance
- **Interleaved**: Interleaved memory format for improved memory access patterns
- **Tensor Core (XMMA)**: Using Tensor Cores with XMMA instructions
- **Tensor Core (HMMA)**: Using Tensor Cores with HMMA instructions (half precision)
- **Tensor Core (IMMA)**: Using Tensor Cores with IMMA instructions (integer)

## Tooltip Format

When attention fusion is detected, the tooltip displays information in the following format:

```
=== Attention/Fusion Details ===
Attention Fusion: Fused MultiHead Attention v2
Precision/Quantization: Implicit INT8 (Interleaved)
Kernel Optimizations: No-Loop, Tensor Core (IMMA)
=== Layer Details ===
LayerType: ...
TacticName: ...
... (other layer details)
```

If no attention fusion is detected, the tooltip displays only the standard layer details.

## Detection Methods

### Pattern Matching

The detection logic uses pattern matching on the following fields:

1. **TacticName**: The human-readable tactic identifier
2. **TacticValue**: The hexadecimal tactic identifier
3. **LayerType**: The implementation type (e.g., `CaskConvolution`, `Myelin`)
4. **ParameterType**: The logical operation type

### Keywords and Patterns

The following keywords and patterns are used for detection:

**Attention Fusion:**
- `fmha`, `fused_multihead_attention`: Fused attention
- `flash`: FlashAttention
- `qkvtocontext`: Plugin-based attention
- `myelin` + `attention` or `matmul`: Myelin fusion

**Quantization:**
- `int8`: INT8 precision
- `_il_`, `interleaved`: Interleaved format (implicit quantization indicator)
- `fp8`: FP8 precision
- `fp16`: FP16 precision

**Kernel Variants:**
- `_nl`, `noloop`: No-loop optimization
- `_il_`, `interleaved`: Interleaved format
- `xmma`, `hmma`, `imma`: Tensor Core variants

## Usage

### Viewing Tooltips in Jupyter Notebooks

When using trex in Jupyter notebooks, hover over layer nodes in the engine graph visualization to see the enhanced tooltips with attention fusion details.

### Programmatic Access

You can also access the attention information programmatically:

```python
import trex

# Load engine plan
plan = trex.EnginePlan('engine.json')

# Iterate through layers
for layer in plan.layers:
    # Get attention fusion type
    fusion_type = layer._detect_attention_fusion_type()
    if fusion_type:
        print(f"Layer {layer.name}: {fusion_type}")
    
    # Get quantization mode
    quant_mode = layer._detect_quantization_mode()
    if quant_mode:
        print(f"  Quantization: {quant_mode}")
    
    # Get kernel variants
    kernel_variant = layer._detect_kernel_variant()
    if kernel_variant:
        print(f"  Optimizations: {kernel_variant}")
```

## Limitations

### Current Limitations

1. **Heuristic-Based Detection**: The detection relies on pattern matching in tactic names and layer types. If TensorRT changes naming conventions, detection may need updates.

2. **Incomplete Metadata**: Some information may not be available depending on:
   - TensorRT version (8.x, 9.x, 10.x)
   - Profiling verbosity level set during engine build
   - Whether the layer is a native TensorRT layer or a plugin

3. **No Ground Truth**: The detection infers fusion types from available metadata but doesn't have access to the actual kernel implementation details.

### Recommendations for Better Detection

To get the most detailed information:

1. **Use ProfilingVerbosity.DETAILED**: When building engines, set profiling verbosity to DETAILED:
   ```python
   config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
   ```

2. **Use Latest TensorRT**: Newer versions expose more metadata in the engine JSON.

3. **Check Plugin Documentation**: For plugin-based layers, refer to the plugin documentation for specific attributes.

## Examples

### Example 1: BERT Model with Fused Attention

```
=== Attention/Fusion Details ===
Attention Fusion: QKV-to-Context Plugin (Fused Attention)
Precision/Quantization: Implicit INT8 (Interleaved)
Kernel Optimizations: Interleaved, Tensor Core (IMMA)
=== Layer Details ===
LayerType: CustomQKVToContextPluginDynamic
TacticName: fmha_v2_il_int8_128_64_sm80_kernel
...
```

### Example 2: Myelin-Optimized Attention

```
=== Attention/Fusion Details ===
Attention Fusion: Myelin Fused Attention
Precision/Quantization: FP16
=== Layer Details ===
LayerType: Myelin
ParameterType: MatrixMultiply
TacticName: myelin_attention_fp16
...
```

### Example 3: Standard Layer (No Attention)

```
LayerType: CaskConvolution
TacticName: sm80_xmma_fprop_implicit_gemm_f16f16_f16f16_f16_nhwckrsc_nhwc_tilesize128x128x32
...
```

## Future Enhancements

Potential improvements for future versions:

1. **Enhanced Metadata Exposure**: Work with NVIDIA to expose explicit fields in engine JSON:
   - `attention_fusion_type`
   - `uses_flash_attention`
   - `implicit_quantization_enabled`
   - `kernel_variant`

2. **Version-Specific Detection**: Add version-specific detection logic for different TensorRT releases.

3. **Plugin Attribute Parsing**: Parse plugin-specific attributes (e.g., `use_int8_scale_max`, `var_seqlen`) for more detailed information.

4. **Performance Correlation**: Correlate fusion types with performance metrics from profiling data.

## References

- [TensorRT Engine Inspector Documentation](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#engine-inspector)
- [TensorRT Profiling Verbosity](https://docs.nvidia.com/deeplearning/tensorrt/api/c_api/namespacenvinfer1.html#a9f04c1e6b2b0e0f3f4b8f8c8c8c8c8c8)
- [BERT QKV-to-Context Plugin](../../plugin/bertQKVToContextPlugin/)
- [Fused Multihead Attention Implementation](../../plugin/bertQKVToContextPlugin/fused_multihead_attention_v2/)

## Contributing

If you encounter attention fusion patterns that are not detected correctly, please:

1. Open an issue with the engine JSON snippet
2. Provide the expected fusion type
3. Include TensorRT version and build configuration

Contributions to improve detection accuracy are welcome!
