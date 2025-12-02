# Testing Guide for Issue #4647

This guide provides step-by-step instructions for testing the ONNX and TensorRT output differences issue and validating the workarounds.

## Prerequisites

### Required Software
- Python 3.10 or higher
- PyTorch 2.8.0 or higher
- ONNX and ONNX Runtime
- TensorRT 10.13.3.9 or higher
- Polygraphy
- CUDA Toolkit (13.0 or 12.9)

### Installation

```bash
# Install Python packages
pip install torch onnx onnxruntime numpy

# Install TensorRT and Polygraphy
pip install tensorrt polygraphy

# Or use Docker container
docker pull nvcr.io/nvidia/tensorrt:25.10-py3
```

## Test Scenarios

### Scenario 1: Basic Reproduction

**Objective:** Reproduce the issue with default settings

**Steps:**
```bash
# 1. Generate ONNX model
cd tools
python3 issue_4647_sdpa_reproduction.py --output sdpa_visal.onnx --validate

# 2. Run polygraphy without workaround
polygraphy run sdpa_visal.onnx \
  --onnxrt --trt --validate \
  --bf16 \
  --input-shapes query:[8,1,16,1008,72] key:[8,1,16,1008,72] value:[8,1,16,1008,72] \
  --verbose
```

**Expected Result:**
- Status: FAILED
- Absolute error: ~73.42 or higher
- Relative error: ~1.8111e+05 or higher

### Scenario 2: Workaround Validation

**Objective:** Validate that the workaround fixes the issue

**Steps:**
```bash
# Run polygraphy with debug marker workaround
polygraphy run sdpa_visal.onnx \
  --onnxrt --trt --validate \
  --bf16 \
  --mark-debug /Reshape_6_output_0 \
  --input-shapes query:[8,1,16,1008,72] key:[8,1,16,1008,72] value:[8,1,16,1008,72] \
  --verbose
```

**Expected Result:**
- Status: PASSED (or much smaller errors)
- Absolute error: ~0.0001 or lower
- Relative error: ~7.36 or lower

### Scenario 3: Automated Test Suite

**Objective:** Run comprehensive tests across all configurations

**Steps:**
```bash
# Run all tests with workarounds
./issue_4647_test.sh --all --with-workaround

# Or run specific precision mode
./issue_4647_test.sh --bf16 --with-workaround
```

**Expected Result:**
- Test summary showing pass/fail for each configuration
- Metrics CSV file with error statistics
- Detailed logs for each test

### Scenario 4: Different Precision Modes

**Objective:** Compare behavior across FP32, FP16, and BF16

**Steps:**
```bash
# Test FP32
polygraphy run sdpa_visal.onnx \
  --onnxrt --trt --validate \
  --input-shapes query:[8,1,16,1008,72] key:[8,1,16,1008,72] value:[8,1,16,1008,72]

# Test FP16
polygraphy run sdpa_visal.onnx \
  --onnxrt --trt --validate \
  --fp16 \
  --input-shapes query:[8,1,16,1008,72] key:[8,1,16,1008,72] value:[8,1,16,1008,72]

# Test BF16
polygraphy run sdpa_visal.onnx \
  --onnxrt --trt --validate \
  --bf16 \
  --input-shapes query:[8,1,16,1008,72] key:[8,1,16,1008,72] value:[8,1,16,1008,72]
```

**Expected Results:**
- FP32: Large errors (abs ~257.55)
- FP16: Small to moderate errors
- BF16: Large errors (abs ~73.42)

### Scenario 5: Output Analysis

**Objective:** Perform detailed analysis of output differences

**Steps:**
```bash
# 1. Save outputs from ONNX Runtime and TensorRT
# (This requires custom script to save outputs as .npy files)

# 2. Run analyzer
python3 issue_4647_analyzer.py \
  --onnx-output onnx_out.npy \
  --trt-output trt_out.npy \
  --report analysis_report.txt \
  --json analysis_stats.json
```

**Expected Result:**
- Detailed report with statistics
- JSON file with metrics
- Recommendations based on error magnitude

## Validation Criteria

### Pass Criteria
- Absolute error < 1e-3 (0.001)
- Relative error < 1e-2 (0.01)
- No NaN or Inf values
- Correlation > 0.99

### Acceptable Criteria (with workaround)
- Absolute error < 1e-4 (0.0001)
- Relative error < 10
- No NaN or Inf values
- Correlation > 0.999

### Fail Criteria
- Absolute error > 1.0
- Relative error > 1000
- Presence of NaN or Inf values
- Correlation < 0.9

## Troubleshooting

### Problem: "polygraphy: command not found"

**Solution:**
```bash
pip install polygraphy
# Or
python3 -m pip install polygraphy
```

### Problem: "CUDA out of memory"

**Solution:**
```bash
# Use smaller input shapes
--input-shapes query:[1,1,16,124,72] key:[1,1,16,124,72] value:[1,1,16,124,72]
```

### Problem: "TensorRT version mismatch"

**Solution:**
```bash
# Check TensorRT version
python3 -c "import tensorrt; print(tensorrt.__version__)"

# Reinstall if needed
pip install --upgrade tensorrt
```

### Problem: Tests still failing with workaround

**Solutions:**
1. Try FP16 instead of BF16
2. Use multiple debug markers
3. Increase tolerance thresholds
4. Check for model-specific issues

## Performance Testing

### Measure Inference Latency

```bash
# Without workaround
trtexec --onnx=sdpa_visal.onnx \
  --bf16 \
  --shapes=query:8x1x16x1008x72,key:8x1x16x1008x72,value:8x1x16x1008x72 \
  --iterations=100 \
  --avgRuns=10

# With workaround (requires engine built with debug markers)
trtexec --loadEngine=sdpa_visal_bf16_debug.engine \
  --shapes=query:8x1x16x1008x72,key:8x1x16x1008x72,value:8x1x16x1008x72 \
  --iterations=100 \
  --avgRuns=10
```

### Expected Performance Impact
- Baseline (BF16): ~40 ms
- With workaround: ~115 ms (2.8x slower)
- FP16 alternative: ~45 ms (1.1x slower)

## Continuous Integration

### Automated Testing Script

```bash
#!/bin/bash
# ci_test.sh - Run in CI/CD pipeline

set -e

# Generate model
python3 tools/issue_4647_sdpa_reproduction.py --output sdpa_visal.onnx --validate

# Run tests
cd tools
./issue_4647_test.sh --all --with-workaround

# Check results
if [ $? -eq 0 ]; then
    echo "✓ All tests passed"
    exit 0
else
    echo "✗ Tests failed"
    exit 1
fi
```

### GitHub Actions Workflow

```yaml
name: Test Issue 4647

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    container:
      image: nvcr.io/nvidia/tensorrt:25.10-py3
    
    steps:
    - uses: actions/checkout@v2
    
    - name: Install dependencies
      run: |
        pip install torch onnx onnxruntime numpy polygraphy
    
    - name: Run tests
      run: |
        cd tools
        python3 issue_4647_sdpa_reproduction.py --output sdpa_visal.onnx --validate
        ./issue_4647_test.sh --generate-only
    
    - name: Upload artifacts
      uses: actions/upload-artifact@v2
      with:
        name: test-results
        path: tools/issue_4647_test_results/
```

## Reporting Results

### Create Test Report

```bash
# Generate comprehensive report
cat > test_report.md << EOF
# Test Report: Issue #4647

## Environment
- TensorRT Version: $(python3 -c "import tensorrt; print(tensorrt.__version__)")
- CUDA Version: $(nvcc --version | grep release | awk '{print $5}' | cut -d',' -f1)
- GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)

## Test Results
$(cat tools/issue_4647_test_results/metrics_summary_*.csv)

## Conclusion
[Add your conclusions here]
EOF
```

### Share Results

1. Post on GitHub issue with test results
2. Include environment details
3. Attach logs and metrics
4. Describe any deviations from expected results

## Best Practices

1. **Always validate first:** Run without workaround to confirm the issue
2. **Test multiple configurations:** Try different precision modes and input shapes
3. **Document everything:** Keep detailed logs of all tests
4. **Measure performance:** Track inference latency impact
5. **Verify end-to-end:** Test with real application data

## Next Steps

After completing these tests:

1. Review `issue_4647_workarounds.md` for detailed solutions
2. Choose appropriate workaround for your use case
3. Validate with your specific model and data
4. Deploy to production with monitoring
5. Share findings with the community

## Support

For questions or issues:
- Check `issue_4647_README.md` for detailed documentation
- Review `issue_4647_workarounds.md` for solutions
- Post on TensorRT forums: https://devtalk.nvidia.com/default/board/304/tensorrt/
- Comment on GitHub issue: https://github.com/NVIDIA/TensorRT/issues/4647
