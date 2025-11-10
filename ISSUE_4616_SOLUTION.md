# Solution for GitHub Issue #4616: Enhanced Layer Information in `polygraphy debug precision`

## Issue Summary

**Issue #4616**: When using Polygraphy to debug mixed precision, the tool suggests which layers should be set to high precision (such as float32), but users cannot determine exactly which layers to configure or map them to the corresponding nodes in the ONNX model.

### Original Problem

When running:
```bash
polygraphy debug precision model.onnx --mode bisect --fp16 --no-remove-intermediate \
    --check polygraphy run polygraphy_debug.engine --trt \
    --load-inputs net_input.json --load-outputs onnx_res.json \
    --atol 1e-3 --rtol 1e-3
```

The output was:
```
[I] To achieve acceptable accuracy, try running the first 1301 layer(s) in higher precision
[I] Finished 12 iteration(s) | Passed: 5/12 | Pass Rate: 41.666666666666664%
```

**Problem**: Users couldn't identify which specific layers these were or how to use this information.

## Solution Overview

Enhanced the `polygraphy debug precision` tool to provide:

1. **Detailed layer information** in console output
2. **Automatic JSON file generation** with complete layer metadata
3. **Actionable usage instructions** and examples
4. **Helper scripts** for applying precision constraints

## Changes Made

### 1. Modified Core Tool (`precision.py`)

**File**: `/vercel/sandbox/tools/Polygraphy/polygraphy/tools/debug/subtool/precision.py`

**Key Changes**:

- Added imports for `json` and `os` modules
- Enhanced `BaseMarker` class to:
  - Accept and store network reference
  - Collect layer information (index, name, type, inputs, outputs)
  - Provide detailed output in `success_message()`
  - Generate `polygraphy_debug_layers.json` file
- Updated `BisectMarker` and `LinearMarker` to pass network to base class
- Modified `Precision.setup()` to pass network to marker classes

**New Features**:

#### Detailed Console Output
```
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

Option 1: Use --layer-precisions with layer names
  You can specify individual layers by name:
    --layer-precisions input_layer_name:float32 conv1:float32 relu1:float32

Option 2: Use a network postprocessing script
  Create a script to programmatically set layer precisions.
  See: examples/cli/run/08_adding_precision_constraints/

Option 3: Review the generated layer information file
  A detailed JSON file has been saved: polygraphy_debug_layers.json
  This file contains complete information about all layers.

================================================================================
```

#### JSON File Generation

The tool automatically creates `polygraphy_debug_layers.json`:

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

### 2. Created Comprehensive Documentation

**File**: `/vercel/sandbox/tools/Polygraphy/how-to/use_debug_precision_output.md`

A complete guide covering:
- Understanding the output
- Using the JSON file
- Three methods for applying constraints:
  1. Using `--layer-precisions` option
  2. Using network postprocessing scripts
  3. Mapping to ONNX nodes
- Complete workflow examples
- Troubleshooting tips

### 3. Created Example with Helper Scripts

**Directory**: `/vercel/sandbox/tools/Polygraphy/examples/cli/debug/03_using_debug_precision_output/`

**Files Created**:

1. **README.md**: Step-by-step example showing how to use the feature
2. **apply_precision_constraints.py**: Network postprocessing script that automatically reads the JSON file and applies constraints
3. **generate_precision_command.py**: Helper script to generate complete polygraphy commands with all layer precisions

## Usage Examples

### Method 1: Using the Network Postprocessing Script

```bash
# Step 1: Run debug precision
polygraphy debug precision model.onnx --mode bisect --fp16 \
    --check polygraphy run polygraphy_debug.engine --trt \
    --load-inputs inputs.json --load-outputs golden_outputs.json \
    --atol 1e-3 --rtol 1e-3

# Step 2: Apply constraints using the generated JSON
polygraphy run model.onnx \
    --trt --fp16 \
    --precision-constraints obey \
    --trt-network-postprocess-script apply_precision_constraints.py \
    --save-engine constrained_engine.trt
```

### Method 2: Using --layer-precisions Option

```bash
# For a small number of layers
polygraphy run model.onnx \
    --trt --fp16 \
    --layer-precisions conv1:float32 relu1:float32 conv2:float32 \
    --precision-constraints obey \
    --save-engine constrained_engine.trt
```

### Method 3: Generate Command from JSON

```bash
# Generate a complete command with all layer precisions
python generate_precision_command.py --model model.onnx
```

## Benefits

1. **Clear Identification**: Users can now see exactly which layers need higher precision
2. **Multiple Application Methods**: Flexible approaches for different use cases
3. **Automation**: JSON file enables automated constraint application
4. **ONNX Mapping**: Layer names and tensor names help map to ONNX nodes
5. **Reproducibility**: JSON file can be version controlled and shared
6. **Iterative Refinement**: Easy to experiment with subsets of layers

## Backward Compatibility

- All changes are backward compatible
- Existing functionality remains unchanged
- New features are additive only
- No breaking changes to command-line interface

## Testing Recommendations

To test the implementation:

1. **Syntax Validation**: ✅ Completed
   ```bash
   python3 -m py_compile polygraphy/tools/debug/subtool/precision.py
   ```

2. **Functional Testing** (requires TensorRT and test model):
   ```bash
   # Create a simple test model
   polygraphy run identity.onnx --onnxrt \
       --save-inputs inputs.json --save-outputs outputs.json
   
   # Run debug precision
   polygraphy debug precision identity.onnx --mode bisect --fp16 \
       --check polygraphy run polygraphy_debug.engine --trt \
       --load-inputs inputs.json --load-outputs outputs.json
   
   # Verify JSON file is created
   ls -la polygraphy_debug_layers.json
   
   # Test applying constraints
   polygraphy run identity.onnx --trt --fp16 \
       --precision-constraints obey \
       --trt-network-postprocess-script apply_precision_constraints.py
   ```

3. **Integration Testing**:
   - Test with various model types (ONNX, TensorRT network scripts)
   - Test with different modes (bisect, linear)
   - Test with different directions (forward, reverse)
   - Verify JSON file content is accurate
   - Verify layer names match between output and JSON

## Files Modified/Created

### Modified
- `/vercel/sandbox/tools/Polygraphy/polygraphy/tools/debug/subtool/precision.py`

### Created
- `/vercel/sandbox/tools/Polygraphy/how-to/use_debug_precision_output.md`
- `/vercel/sandbox/tools/Polygraphy/examples/cli/debug/03_using_debug_precision_output/README.md`
- `/vercel/sandbox/tools/Polygraphy/examples/cli/debug/03_using_debug_precision_output/apply_precision_constraints.py`
- `/vercel/sandbox/tools/Polygraphy/examples/cli/debug/03_using_debug_precision_output/generate_precision_command.py`

## Documentation Updates Needed

When merging this solution, consider updating:

1. **CHANGELOG.md**: Add entry for this enhancement
2. **Main README**: Reference the new how-to guide
3. **Release Notes**: Highlight this feature in next release

## Example Changelog Entry

```markdown
### Added
- Enhanced `debug precision` tool to provide detailed layer information (#4616)
  - Outputs layer names, types, and indices for layers needing higher precision
  - Automatically generates `polygraphy_debug_layers.json` with complete layer metadata
  - Provides actionable usage instructions in console output
  - Added comprehensive documentation in `how-to/use_debug_precision_output.md`
  - Added example with helper scripts in `examples/cli/debug/03_using_debug_precision_output/`
```

## Addressing the Original Issue

The solution directly addresses the user's concerns:

1. ✅ **"I cannot determine exactly which layers to configure"**
   - Now shows layer indices, names, and types in console output
   - Generates JSON file with complete layer information

2. ✅ **"How to map them to corresponding nodes in the ONNX model"**
   - Layer names typically match ONNX node names
   - Includes input/output tensor names for cross-referencing
   - Documentation explains mapping process

3. ✅ **"How can I accurately identify the layers that need to be set to float32"**
   - Clear list of layers with indices and names
   - Multiple methods for applying constraints
   - Helper scripts for automation

## Conclusion

This solution transforms the `polygraphy debug precision` tool from providing just a count of layers to providing comprehensive, actionable information that users can immediately apply to their models. The addition of JSON output, detailed console information, and helper scripts makes the tool significantly more useful for debugging mixed precision accuracy issues.
