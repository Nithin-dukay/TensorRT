# ONNX Model Utilities for TensorRT

This directory contains utility scripts for working with ONNX models and TensorRT.

## Available Tools

### remove_convtranspose_quantization.py

**Purpose**: Fixes quantized ConvTranspose patterns that cause TensorRT engine build failures (Issue #4658).

**Problem**: TensorRT 10.8.0 and earlier versions cannot build engines for ONNX models containing `QuantizeLinear → ConvTranspose` patterns, resulting in "Assertion vol == 1 failed" errors.

**Solution**: This script automatically detects and removes problematic QuantizeLinear nodes before ConvTranspose operations while preserving the rest of the model's quantization.

#### Installation

```bash
pip install onnx numpy
```

#### Usage

**Basic usage:**
```bash
python remove_convtranspose_quantization.py \
    --input your_model.onnx \
    --output fixed_model.onnx
```

**Check for issues without modifying:**
```bash
python remove_convtranspose_quantization.py \
    --input your_model.onnx \
    --check-only
```

**Verbose output:**
```bash
python remove_convtranspose_quantization.py \
    --input your_model.onnx \
    --output fixed_model.onnx \
    --verbose
```

#### What It Does

1. **Scans** the ONNX graph for QuantizeLinear nodes feeding into ConvTranspose operations
2. **Identifies** problematic patterns that will cause TensorRT build failures
3. **Removes** QuantizeLinear nodes before ConvTranspose layers
4. **Reconnects** the graph to maintain correctness
5. **Preserves** all other quantization in the model
6. **Generates** a detailed report of modifications

#### Example Output

```
INFO: Loading ONNX model from: model_quantized.onnx
INFO: Model loaded successfully. IR version: 8
INFO: Graph contains 245 nodes
INFO: Found 3 ConvTranspose node(s)
INFO: Found 87 QuantizeLinear node(s)
WARNING: Found problematic pattern: quant_123 -> conv_trans_45 (input 1)
WARNING: Found problematic pattern: quant_156 -> conv_trans_67 (input 1)
INFO: Bypassing quant_123: Connecting weight_tensor directly to conv_trans_45
INFO: Bypassing quant_156: Connecting weight_tensor directly to conv_trans_67
INFO: ✓ Fixed 2 pattern(s)
INFO: Saving fixed model to: model_fixed.onnx
INFO: ✓ Model saved successfully

======================================================================
MODIFICATION REPORT
======================================================================

Removed QuantizeLinear nodes: 2
  - quant_123
  - quant_156

Modified ConvTranspose nodes: 2
  - conv_trans_45
  - conv_trans_67

======================================================================
RECOMMENDATIONS
======================================================================
1. Verify the fixed model with: onnx.checker.check_model()
2. Test with ONNXRuntime: polygraphy run fixed_model.onnx --onnxrt
3. Build TensorRT engine: trtexec --onnx=fixed_model.onnx --saveEngine=test.engine
4. Compare accuracy between original and fixed models
======================================================================
```

#### Verification Steps

After running the script, verify the fixed model:

1. **Validate ONNX model:**
   ```bash
   python -c "import onnx; onnx.checker.check_model(onnx.load('fixed_model.onnx'))"
   ```

2. **Test with ONNXRuntime:**
   ```bash
   polygraphy run fixed_model.onnx --onnxrt
   ```

3. **Build TensorRT engine:**
   ```bash
   trtexec --onnx=fixed_model.onnx --saveEngine=test.engine --verbose
   ```

4. **Compare accuracy:**
   Run inference on both models and compare outputs to ensure accuracy is maintained.

#### Limitations

- The script removes quantization only from ConvTranspose layers
- Other quantized operations (Conv2d, Linear, etc.) remain quantized
- Manual verification of accuracy is recommended after modification
- Some models may require additional adjustments depending on their architecture

#### When to Use This Tool

Use this tool if you encounter any of these errors when building TensorRT engines:

- `Error Code: 9: Skipping tactic [...] due to exception Assertion vol == 1 failed`
- `Error Code: 9: Skipping tactic [...] due to exception Assertion vol == GK failed`
- `Error Code: 10: Could not find any implementation for node [...]/QuantizeLinear + [...]/ConvTranspose`
- `Engine could not be created from network`

#### Alternative Workarounds

If this tool doesn't resolve your issue, consider these alternatives:

1. **Use FP16 instead of INT8:**
   ```bash
   trtexec --onnx=model.onnx --fp16 --saveEngine=model.engine
   ```

2. **Modify PyTorch model** to skip ConvTranspose quantization during export

3. **Replace ConvTranspose** with Upsample + Conv2d in your model architecture

See `documents/quantized_convtranspose_issue.md` for detailed information about all workarounds.

## Related Documentation

- [Quantized ConvTranspose Issue Documentation](../../documents/quantized_convtranspose_issue.md)
- [TensorRT Issue #4658](https://github.com/NVIDIA/TensorRT/issues/4658)
- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)

## Contributing

If you develop additional ONNX utilities for TensorRT, please add them to this directory with appropriate documentation.

## Support

For issues or questions:
1. Check the [TensorRT GitHub Issues](https://github.com/NVIDIA/TensorRT/issues)
2. Review the [TensorRT Developer Forums](https://forums.developer.nvidia.com/c/ai/tensorrt/)
3. Consult the [TensorRT Documentation](https://docs.nvidia.com/deeplearning/tensorrt/)
