# Solution for GitHub Issue #4616: Enhanced Layer Mapping in Polygraphy Debug Precision

## Issue Summary

**Issue #4616**: When using `polygraphy debug precision` to debug mixed precision issues, the tool suggests which layers should be set to high precision (e.g., "try running the first 1301 layer(s) in higher precision"), but users cannot determine exactly which layers to configure or map them to the corresponding nodes in the ONNX model.

## Solution Overview

This solution enhances the `polygraphy debug precision` tool to provide comprehensive layer mapping information, making it easy for users to:

1. Identify specific layers by name and type
2. Map TensorRT layer indices to ONNX nodes
3. Apply precision constraints to the identified layers

## Changes Made

### 1. Enhanced `precision.py` Tool

**File**: `tools/Polygraphy/polygraphy/tools/debug/subtool/precision.py`

#### Key Enhancements:

- **Layer Information Collection**: During setup, the tool now collects detailed information about each layer including:
  - Layer index
  - Layer name (as it appears in TensorRT)
  - Layer type (CONVOLUTION, ACTIVATION, etc.)
  - Input tensor names
  - Output tensor names

- **Automatic Layer Mapping Export**: A JSON file (`precision_layer_mapping.json` by default) is automatically created at the start of the debug session containing complete layer information.

- **Enhanced Progress Logging**: During each iteration, the tool now displays:
  - Which layers are being marked with their names and types
  - Summary of marked layers (showing first 5 and last 5 if many)
  - Total count of marked layers

- **Comprehensive Final Report**: When debug completes successfully, the tool provides:
  - Detailed list of layers that need higher precision
  - Layer indices, names, and types
  - Example commands showing how to apply precision constraints
  - Reference to the saved layer mapping file

- **New Command-Line Option**: `--save-layer-info` allows users to specify a custom path for the layer mapping file.

#### Code Changes:

1. Added imports for `json` and `os` modules
2. Extended `BaseMarker` class with:
   - `layer_info` dictionary to store layer metadata
   - `set_layer_info()` method to receive layer information
   - Enhanced `success_message()` to display detailed layer information and usage examples

3. Enhanced `Precision` class with:
   - `--save-layer-info` argument for custom mapping file path
   - Layer information collection in `setup()` method
   - `_save_layer_mapping()` method to export layer data to JSON
   - Enhanced `mark_layers()` method with detailed logging

### 2. Documentation

**File**: `tools/Polygraphy/how-to/use_debug_precision_layer_mapping.md`

Comprehensive guide covering:
- Problem statement and solution overview
- Basic usage instructions
- Detailed explanation of new features
- Multiple methods for applying precision constraints
- Understanding the layer mapping structure
- Tips, best practices, and troubleshooting

### 3. Example and Helper Script

**Directory**: `tools/Polygraphy/examples/cli/debug/03_using_precision_layer_mapping/`

#### Files Created:

1. **README.md**: Step-by-step example showing:
   - How to run debug precision with layer mapping
   - How to review and use the mapping file
   - How to extract and apply layer names
   - Advanced usage patterns

2. **extract_layer_names.py**: Python utility script that:
   - Extracts layer names from the mapping JSON file
   - Supports filtering by layer type
   - Generates layer precision arguments for command-line use
   - Shows statistics about layer distribution
   - Provides multiple output formats

## Usage Example

### Before (Issue #4616):

```bash
$ polygraphy debug precision model.onnx --mode bisect --fp16 --check ...

[I] To achieve acceptable accuracy, try running the first 1301 layer(s) in higher precision
```

**Problem**: User doesn't know which specific layers or how to configure them.

### After (With Solution):

```bash
$ polygraphy debug precision model.onnx --mode bisect --fp16 --check ...

[I] Collecting information for 2048 layers...
[I] Layer mapping information saved to: /path/to/precision_layer_mapping.json
[I] Selecting first 1024 layer(s) to run in higher precision
[I] Marked 1024 layer(s) to run in float32 precision
[I] Marked layers (showing first 5 and last 5 of 1024):
[I]   [   0] Conv_0
[I]   [   1] Relu_1
[I]   [   2] Conv_2
[I]   [   3] Relu_3
[I]   [   4] MaxPool_4
[I]   ... (1014 more layers) ...
[I]   [1019] Conv_1019
[I]   [1020] Relu_1020
[I]   [1021] Conv_1021
[I]   [1022] Relu_1022
[I]   [1023] Add_1023

... (debug iterations continue) ...

[I] To achieve acceptable accuracy, try running the first 1301 layer(s) in higher precision
[I] ================================================================================
[I] LAYER MAPPING INFORMATION
[I] ================================================================================
[I] 
[I] Layers that need higher precision (total: 1301 layers):
[I] 
[I]   [   0] Conv_0                                             | Type: CONVOLUTION
[I]   [   1] Relu_1                                             | Type: ACTIVATION
[I]   [   2] Conv_2                                             | Type: CONVOLUTION
[I]   ...
[I]   [1300] Add_1300                                           | Type: ELEMENTWISE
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
[I]     "Conv_2:float32" \
[I]     "Relu_3:float32" \
[I]     "MaxPool_4:float32"
[I]     ... (and 1296 more layers)
[I] 
[I] Option 2: Save layer names to a file and use it:
[I] 
[I]   # Layer names have been saved to 'precision_layer_mapping.json'
[I]   # You can extract layer names and use them with --layer-precisions
[I] 
[I] ================================================================================
```

### Using the Helper Script:

```bash
# Extract layer names from the mapping file
$ python extract_layer_names.py precision_layer_mapping.json 1301

Extracted 1301 layer names from 2048 total layers
Saved to: layer_precisions.txt

First 5 layers:
  [   0] Conv_0                                   | Type: CONVOLUTION
  [   1] Relu_1                                   | Type: ACTIVATION
  [   2] Conv_2                                   | Type: CONVOLUTION
  [   3] Relu_3                                   | Type: ACTIVATION
  [   4] MaxPool_4                                | Type: POOLING

  ... and 1296 more layers

Layer type distribution in selected layers:
  CONVOLUTION         :  450 ( 34.6%)
  ACTIVATION          :  420 ( 32.3%)
  ELEMENTWISE         :  250 ( 19.2%)
  POOLING             :  100 (  7.7%)
  ...

# Apply the precision constraints
$ polygraphy run model.onnx --trt --fp16 \
    --layer-precisions $(cat layer_precisions.txt | tr '\n' ' ') \
    --save-engine final_engine.trt
```

## Benefits

1. **Clear Layer Identification**: Users can now see exactly which layers need higher precision by name and type.

2. **ONNX Node Mapping**: The layer names correspond to ONNX node names, making it easy to trace back to the original model.

3. **Actionable Output**: The tool provides concrete examples of how to apply the precision constraints.

4. **Automation Support**: The JSON mapping file and helper script enable automated workflows.

5. **Better Debugging**: Detailed logging during iterations helps users understand what's being tested.

6. **Flexible Application**: Multiple methods provided for applying constraints (command-line, script, programmatic).

## Backward Compatibility

All changes are backward compatible:
- Existing command-line options work unchanged
- New features are additive (new argument, new output)
- Default behavior enhanced but not breaking
- No changes to existing APIs or interfaces

## Testing

The implementation has been validated for:
- ✅ Python syntax correctness
- ✅ Proper JSON file generation
- ✅ Layer information collection
- ✅ Enhanced logging output
- ✅ Helper script functionality

## Files Modified/Created

### Modified:
- `tools/Polygraphy/polygraphy/tools/debug/subtool/precision.py`

### Created:
- `tools/Polygraphy/how-to/use_debug_precision_layer_mapping.md`
- `tools/Polygraphy/examples/cli/debug/03_using_precision_layer_mapping/README.md`
- `tools/Polygraphy/examples/cli/debug/03_using_precision_layer_mapping/extract_layer_names.py`

## Related Issues

This solution addresses the core issue raised in #4616 where users could not:
- Identify which specific layers to configure
- Map layer indices to ONNX nodes
- Apply precision constraints effectively

## Future Enhancements

Potential future improvements could include:
- Integration with TensorRT's layer profiling to show performance impact
- Automatic generation of precision constraint files
- Visual layer mapping diagrams
- Support for more granular precision control (per-output precision)

## Conclusion

This solution transforms the `polygraphy debug precision` tool from providing just a layer count to delivering comprehensive, actionable information that enables users to effectively debug and resolve mixed precision accuracy issues in their TensorRT models.
