# Issue #4647: SDPA Accuracy Tools

This directory contains tools and scripts for reproducing, diagnosing, and resolving the ONNX and TensorRT output differences in models using Scaled Dot Product Attention (SDPA).

## Quick Start

### 1. Install Dependencies

```bash
# Required dependencies
pip install torch onnx onnxruntime numpy

# Optional (for TensorRT testing)
pip install tensorrt polygraphy
```

### 2. Reproduce the Issue

```bash
# Export ONNX model with SDPA
python issue_4647_sdpa_reproduction.py --export

# Validate with ONNX Runtime
python issue_4647_sdpa_reproduction.py --validate
```

### 3. Run Automated Tests

```bash
# Quick test (FP32 only)
./test_sdpa_accuracy.sh --quick

# Full test suite (FP32 + BF16)
./test_sdpa_accuracy.sh --full

# Test workarounds
./test_sdpa_accuracy.sh --workaround
```

## Tools Overview

### 1. `issue_4647_sdpa_reproduction.py`

**Purpose**: Reproduce the SDPA accuracy issue with a minimal test case.

**Features**:
- Export PyTorch SDPA model to ONNX
- Validate ONNX model with ONNX Runtime
- Generate test data for validation
- Create polygraphy commands for TensorRT testing

**Usage**:
```bash
# Export model
python issue_4647_sdpa_reproduction.py --export --model-path sdpa_visual.onnx

# Validate model
python issue_4647_sdpa_reproduction.py --validate --model-path sdpa_visual.onnx

# Both export and validate
python issue_4647_sdpa_reproduction.py --export --validate
```

**Options**:
- `--export`: Export ONNX model from PyTorch
- `--validate`: Validate ONNX model with ONNX Runtime
- `--model-path PATH`: Path to ONNX model (default: sdpa_visual.onnx)
- `--opset VERSION`: ONNX opset version (default: 20)

### 2. `test_sdpa_accuracy.sh`

**Purpose**: Automated test suite for comprehensive validation.

**Features**:
- Dependency checking
- Automated model export and validation
- TensorRT FP32 and BF16 testing
- Workaround validation
- Test report generation

**Usage**:
```bash
# Quick test (FP32 only)
./test_sdpa_accuracy.sh --quick

# Full test suite
./test_sdpa_accuracy.sh --full

# Test workarounds only
./test_sdpa_accuracy.sh --workaround
```

**Output**:
- Test results in `./sdpa_test_results/`
- Detailed logs for each test
- Summary report

### 3. `sdpa_accuracy_validator.py`

**Purpose**: Advanced diagnostic tool for analyzing ONNX/TensorRT differences.

**Features**:
- Model structure inspection
- Layer-by-layer output comparison
- Statistical analysis of differences
- Automated workaround suggestions
- Comprehensive reporting

**Usage**:
```bash
# Inspect model structure
python sdpa_accuracy_validator.py model.onnx --inspect

# Compare outputs
python sdpa_accuracy_validator.py model.onnx \
  --compare onnx_output.npz trt_output.npz

# Generate report
python sdpa_accuracy_validator.py model.onnx \
  --compare onnx_output.npz trt_output.npz \
  --report validation_report.json \
  --verbose
```

**Options**:
- `--inspect`: Inspect and display model structure
- `--compare ONNX_OUTPUT TRT_OUTPUT`: Compare outputs from NPZ files
- `--report PATH`: Generate JSON validation report
- `--verbose`: Enable verbose output

## Testing with Polygraphy

### Basic Validation

```bash
# FP32 validation
polygraphy run sdpa_visual.onnx \
  --onnxrt \
  --trt \
  --validate \
  --atol 1e-3 \
  --rtol 1e-3
```

### BF16 Validation (Expected to Fail)

```bash
# BF16 validation - demonstrates the issue
polygraphy run sdpa_visual.onnx \
  --onnxrt \
  --trt \
  --bf16 \
  --validate \
  --atol 1e-2 \
  --rtol 1e-2
```

### Workaround: Debug Tensor

```bash
# BF16 with debug tensor - improves accuracy
polygraphy run sdpa_visual.onnx \
  --onnxrt \
  --trt \
  --bf16 \
  --mark-debug /Reshape_6_output_0 \
  --validate \
  --atol 1e-2 \
  --rtol 1e-2
```

## Understanding the Issue

### Root Causes

1. **Layer Fusion**: TensorRT aggressively fuses attention operations, which can introduce numerical instability
2. **Precision Handling**: Different precision handling between ONNX Runtime and TensorRT
3. **Kernel Selection**: TensorRT may select different CUDA kernels that have different numerical characteristics

### Severity Levels

| Severity | Max Abs Diff | Max Rel Diff | Impact |
|----------|--------------|--------------|--------|
| Negligible | < 1e-5 | < 1e-5 | No action needed |
| Minor | < 1e-3 | < 1e-3 | Adjust tolerances |
| Moderate | < 1e-1 | < 1e-1 | Apply workarounds |
| Severe | > 1e-1 | > 1e-1 | Critical - requires fixes |

## Workarounds

### 1. Mark Debug Tensors (Recommended)

Prevents aggressive layer fusion:

```bash
--mark-debug /Reshape_6_output_0
```

**Pros**: High accuracy improvement, minimal performance impact  
**Cons**: Requires identifying correct tensor names

### 2. Adjust Tolerances

For applications where slight differences are acceptable:

```bash
# FP32
--atol 1e-3 --rtol 1e-3

# BF16
--atol 1e-2 --rtol 1e-2
```

**Pros**: Simple, no code changes  
**Cons**: Doesn't fix underlying issue

### 3. Use FP32 for Attention

Modify model to use FP32 for attention computation:

```python
class SDPAModel(nn.Module):
    def forward(self, query, key, value):
        # Force FP32 for attention
        query_fp32 = query.float()
        key_fp32 = key.float()
        value_fp32 = value.float()
        
        attn_output = F.scaled_dot_product_attention(
            query_fp32, key_fp32, value_fp32
        )
        
        return attn_output.to(query.dtype)
```

**Pros**: High accuracy  
**Cons**: Performance impact, requires model modification

### 4. TensorRT Builder Flags

Control optimization behavior:

```python
import tensorrt as trt

config = builder.create_builder_config()
config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
config.set_flag(trt.BuilderFlag.STRICT_TYPES)
```

**Pros**: Fine-grained control  
**Cons**: Requires TensorRT API usage

## Validation Workflow

### Step 1: Export and Validate ONNX

```bash
python issue_4647_sdpa_reproduction.py --export --validate
```

### Step 2: Test with TensorRT

```bash
# Run automated tests
./test_sdpa_accuracy.sh --full
```

### Step 3: Analyze Results

```bash
# Inspect model
python sdpa_accuracy_validator.py sdpa_visual.onnx --inspect

# Compare outputs (if you have saved outputs)
python sdpa_accuracy_validator.py sdpa_visual.onnx \
  --compare onnx_output.npz trt_output.npz \
  --report validation_report.json
```

### Step 4: Apply Workarounds

Based on the severity and analysis, apply appropriate workarounds.

## Troubleshooting

### Issue: "PyTorch not found"

```bash
pip install torch
```

### Issue: "ONNX Runtime not found"

```bash
pip install onnxruntime
```

### Issue: "Polygraphy not found"

```bash
pip install polygraphy
```

### Issue: "TensorRT not found"

```bash
# Install TensorRT Python bindings
pip install tensorrt

# Or use NVIDIA's container
docker pull nvcr.io/nvidia/tensorrt:25.10-py3
```

### Issue: "Model export fails"

Ensure you're using PyTorch 2.0+ with ONNX opset 20+:

```bash
pip install --upgrade torch onnx
```

### Issue: "Validation fails with large differences"

This is expected - it's the issue we're addressing. Try the workarounds:

1. Use `--mark-debug` flag
2. Adjust tolerance thresholds
3. Use FP32 precision

## Performance Considerations

| Method | Accuracy | Performance | Complexity |
|--------|----------|-------------|------------|
| Debug tensors | +++++ | ++++ | + |
| Relaxed tolerances | N/A | +++++ | + |
| FP32 attention | +++++ | +++ | ++ |
| Custom plugin | +++++ | ++++ | +++++ |

## Additional Resources

- **Documentation**: See `documents/issue_4647_sdpa_accuracy_guide.md` for comprehensive guide
- **TensorRT Docs**: https://docs.nvidia.com/deeplearning/tensorrt/
- **Polygraphy Docs**: https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy
- **ONNX Docs**: https://onnx.ai/

## Contributing

If you find additional workarounds or improvements:

1. Test thoroughly with the provided tools
2. Document your findings
3. Submit a pull request with:
   - Description of the workaround
   - Test results
   - Performance impact analysis

## Support

For issues or questions:

- GitHub Issues: https://github.com/NVIDIA/TensorRT/issues/4647
- NVIDIA Forums: https://forums.developer.nvidia.com/c/ai/tensorrt/

---

**Last Updated**: December 2025  
**Issue Reference**: #4647  
**Status**: Workarounds available, permanent fix in progress
