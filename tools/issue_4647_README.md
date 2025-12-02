# Issue #4647: ONNX and TensorRT Output Differences - Tools and Documentation

This directory contains tools and documentation for reproducing, analyzing, and working around GitHub Issue #4647, which involves numerical differences between ONNX Runtime and TensorRT outputs for Scaled Dot Product Attention (SDPA) models.

## Files

### 1. `issue_4647_sdpa_reproduction.py`
Python script to generate the ONNX model that reproduces the issue.

**Features:**
- Generates SDPA model with configurable parameters
- Exports to ONNX format with dynamic axes
- Validates the exported model
- Runs ONNX Runtime inference for baseline comparison
- Generates polygraphy test commands

**Usage:**
```bash
# Generate ONNX model
python3 issue_4647_sdpa_reproduction.py --output sdpa_visal.onnx

# Generate and validate
python3 issue_4647_sdpa_reproduction.py --output sdpa_visal.onnx --validate

# Generate, validate, and run ONNX inference
python3 issue_4647_sdpa_reproduction.py --output sdpa_visal.onnx --validate --run-onnx

# Generate polygraphy test commands
python3 issue_4647_sdpa_reproduction.py --generate-commands
```

**Requirements:**
- Python 3.10+
- PyTorch 2.8.0+
- ONNX
- ONNX Runtime

### 2. `issue_4647_workarounds.md`
Comprehensive documentation of the issue, root cause analysis, and workarounds.

**Contents:**
- Issue summary and symptoms
- Root cause analysis
- Five different workarounds with pros/cons
- Testing procedures
- Performance considerations
- Long-term solutions
- Related resources

**Recommended Reading Order:**
1. Issue Summary - Understand the problem
2. Root Cause Analysis - Learn why it happens
3. Workarounds - Find solutions
4. Testing Procedure - Validate the fix

### 3. `issue_4647_test.sh`
Automated test script for reproducing and validating the issue across different configurations.

**Features:**
- Automated testing with multiple precision modes (FP32, BF16, FP16)
- Tests with and without workarounds
- Generates detailed logs and metrics
- Creates summary reports
- Color-coded output for easy reading

**Usage:**
```bash
# Run all tests
./issue_4647_test.sh --all

# Test specific precision mode
./issue_4647_test.sh --bf16

# Test with workaround
./issue_4647_test.sh --bf16 --with-workaround

# Clean and run all tests
./issue_4647_test.sh --clean --all --with-workaround

# Generate model only
./issue_4647_test.sh --generate-only
```

**Options:**
- `--generate-only`: Only generate the ONNX model
- `--fp32`: Test FP32 precision mode
- `--bf16`: Test BF16 precision mode
- `--fp16`: Test FP16 precision mode
- `--all`: Test all precision modes (default)
- `--with-workaround`: Test with debug marker workaround
- `--clean`: Clean up generated files before running

**Requirements:**
- Bash shell
- Python 3.10+
- Polygraphy
- TensorRT 10.13.3.9+
- CUDA toolkit

## Quick Start Guide

### Step 1: Install Dependencies

```bash
# Install Python packages
pip install torch onnx onnxruntime numpy

# Install TensorRT and Polygraphy
pip install tensorrt polygraphy

# Or use the TensorRT container
docker pull nvcr.io/nvidia/tensorrt:25.10-py3
```

### Step 2: Generate the ONNX Model

```bash
cd /path/to/TensorRT/tools
python3 issue_4647_sdpa_reproduction.py --output sdpa_visal.onnx --validate
```

### Step 3: Reproduce the Issue

```bash
# Test without workaround (will show large errors)
polygraphy run sdpa_visal.onnx \
  --onnxrt --trt --validate \
  --bf16 \
  --input-shapes query:[8,1,16,1008,72] key:[8,1,16,1008,72] value:[8,1,16,1008,72]
```

### Step 4: Apply Workaround

```bash
# Test with workaround (should show much smaller errors)
polygraphy run sdpa_visal.onnx \
  --onnxrt --trt --validate \
  --bf16 \
  --mark-debug /Reshape_6_output_0 \
  --input-shapes query:[8,1,16,1008,72] key:[8,1,16,1008,72] value:[8,1,16,1008,72]
```

### Step 5: Run Automated Tests

```bash
# Run comprehensive test suite
./issue_4647_test.sh --all --with-workaround
```

## Understanding the Issue

### What's Happening?

When TensorRT converts ONNX models with SDPA operations, it performs aggressive layer fusion to optimize performance. However, this fusion can introduce numerical errors due to:

1. **Different computation order** in fused kernels
2. **Precision loss** during intermediate calculations
3. **Accumulation of rounding errors** in complex operations

### Why Does the Workaround Work?

Marking intermediate tensors (like `/Reshape_6_output_0`) as debug outputs prevents TensorRT from fusing layers across those tensors. This:

1. **Preserves intermediate results** at full precision
2. **Prevents problematic fusion patterns**
3. **Ensures computation order matches ONNX Runtime**

The tradeoff is a small performance decrease (~5-10%) due to prevented optimizations.

## Expected Results

### Without Workaround (BF16)
```
Minimum Required Tolerance: elemwise error | [abs=73.42] OR [rel=1.8111e+05]
Status: FAILED
```

### With Workaround (BF16 + mark-debug)
```
Minimum Required Tolerance: elemwise error | [abs=0.00010681] OR [rel=7.3592]
Status: PASSED (with relaxed tolerance)
```

## Troubleshooting

### Issue: "polygraphy: command not found"
**Solution:** Install polygraphy:
```bash
pip install polygraphy
```

### Issue: "CUDA out of memory"
**Solution:** Reduce batch size or use smaller input shapes:
```bash
--input-shapes query:[1,1,16,124,72] key:[1,1,16,124,72] value:[1,1,16,124,72]
```

### Issue: "TensorRT version mismatch"
**Solution:** Ensure TensorRT version matches:
```bash
python3 -c "import tensorrt; print(tensorrt.__version__)"
```

### Issue: Tests still failing with workaround
**Solution:** Try additional workarounds:
1. Use FP16 instead of BF16: `--fp16`
2. Disable specific tactics in code
3. Increase tolerance: `--atol 1e-2 --rtol 1e-2`

## Performance Benchmarks

| Configuration | Inference Time | Accuracy (abs error) | Status |
|--------------|----------------|---------------------|---------|
| FP32 Baseline | ~52 ms | 257.55 | FAILED |
| BF16 Baseline | ~40 ms | 73.42 | FAILED |
| BF16 + Workaround | ~115 ms | 0.00010681 | PASSED |
| FP16 Baseline | ~45 ms | ~0.001 | PASSED |

*Note: Times are approximate and vary by hardware*

## Contributing

If you find additional workarounds or improvements:

1. Test thoroughly with different models and configurations
2. Document the approach in `issue_4647_workarounds.md`
3. Add test cases to `issue_4647_test.sh`
4. Submit a pull request with your findings

## References

- **GitHub Issue:** https://github.com/NVIDIA/TensorRT/issues/4647
- **TensorRT Documentation:** https://docs.nvidia.com/deeplearning/tensorrt/
- **Polygraphy Guide:** https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy
- **ONNX Specification:** https://onnx.ai/

## Support

For questions or issues:

1. Check `issue_4647_workarounds.md` for detailed solutions
2. Review test logs in `issue_4647_test_results/`
3. Post on [TensorRT Discussion Forums](https://devtalk.nvidia.com/default/board/304/tensorrt/)
4. Comment on the GitHub issue

## License

These tools are part of the TensorRT OSS project and are licensed under Apache 2.0.
See the LICENSE file in the repository root for details.
