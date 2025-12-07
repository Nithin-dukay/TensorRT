# Test Cases for Issue #2922 Fix

## Overview
This document describes test cases to verify the fix for FP16 accuracy issues when converting ONNX models to TensorRT.

## Test Environment Setup

### Prerequisites
- TensorRT 8.5.3.1 or later
- CUDA 11.7 or later
- cuDNN 8.5.0 or later
- Python 3.10
- PyTorch 2.0.0
- ONNX
- Polygraphy

### Installation
```bash
pip install tensorrt onnx onnxruntime torch polygraphy
```

## Test Cases

### Test Case 1: FP32 ONNX Model with External Weights → TRT FP16
**Objective**: Verify that FP32 ONNX models with external weights can be converted to TensorRT with FP16 precision without accuracy loss.

**Steps**:
1. Create or obtain an FP32 ONNX model with external weights (e.g., T5 encoder)
2. Convert to TensorRT with FP16:
   ```bash
   polygraphy run model_fp32.onnx --onnxrt --trt --fp16
   ```
3. Verify outputs are not all zeros
4. Compare accuracy with ONNX Runtime

**Expected Result**: 
- Model converts successfully
- Output values are non-zero
- Accuracy is within acceptable tolerance (< 1% difference from ONNX Runtime)

### Test Case 2: FP16 ONNX Model with External Weights → TRT FP16
**Objective**: Verify that FP16 ONNX models with external weights can be converted to TensorRT with FP16 precision.

**Steps**:
1. Create or obtain an FP16 ONNX model with external weights
2. Convert to TensorRT with FP16:
   ```bash
   polygraphy run model_fp16.onnx --onnxrt --trt --fp16
   ```
3. Verify outputs are not all zeros
4. Compare accuracy with ONNX Runtime

**Expected Result**:
- Model converts successfully
- Output values are non-zero
- Accuracy matches ONNX Runtime (< 0.1% difference)

### Test Case 3: FP32 ONNX Model with Embedded Weights → TRT FP16
**Objective**: Verify that the fix doesn't break models with embedded weights.

**Steps**:
1. Create an FP32 ONNX model with embedded weights (no external data)
2. Convert to TensorRT with FP16:
   ```bash
   polygraphy run model_embedded.onnx --onnxrt --trt --fp16
   ```
3. Verify outputs match expected values

**Expected Result**:
- Model converts successfully
- Accuracy is maintained
- No regression from previous behavior

### Test Case 4: Large Model with Mixed Data Types
**Objective**: Verify that models with various data types in external weights work correctly.

**Steps**:
1. Create a model with external weights containing:
   - FP32 weights
   - FP16 weights
   - INT8 weights
   - BOOL weights
2. Convert to TensorRT with FP16
3. Verify all weight types are handled correctly

**Expected Result**:
- All weight types are loaded correctly
- No memory corruption
- Accurate inference results

### Test Case 5: Double Precision External Weights
**Objective**: Verify that the DOUBLE type fix works correctly.

**Steps**:
1. Create an ONNX model with DOUBLE precision external weights
2. Convert to TensorRT
3. Verify weights are correctly converted to FP32

**Expected Result**:
- DOUBLE weights are converted to FLOAT
- Size calculations are correct
- No errors in conversion

## Reproduction of Original Issue

### Original Issue Reproduction (Before Fix)
```bash
# Download test models from issue #2922
# https://drive.google.com/drive/folders/1zeAW2oPP-2VwnK-SKcRVVqed30BZLMKk

# Test 1: FP32 model without FP16 (should work)
polygraphy run t5_fp32_encoder.onnx --onnxrt --trt

# Test 2: FP32 model with FP16 (FAILS - outputs all zeros)
polygraphy run t5_fp32_encoder.onnx --onnxrt --trt --fp16

# Test 3: FP16 model with FP16 (FAILS - outputs all zeros)
polygraphy run t5_fp16_encoder.onnx --onnxrt --trt --fp16
```

**Expected Failure Symptoms (Before Fix)**:
- Output tensor contains all zeros or near-zero values
- Mean value: ~2.2204e-16 (essentially zero)
- Standard deviation: 0
- Model appears to run but produces garbage output

### Verification After Fix
Run the same commands and verify:
- Test 1: Still works (no regression)
- Test 2: Now produces correct non-zero outputs
- Test 3: Now produces correct non-zero outputs

## Automated Test Script

```python
#!/usr/bin/env python3
"""
Test script to verify the fix for issue #2922
"""
import numpy as np
import onnx
import onnxruntime as ort
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit

def test_fp16_conversion(onnx_model_path, use_fp16=True):
    """
    Test ONNX to TensorRT conversion with FP16
    """
    # Load ONNX model
    onnx_model = onnx.load(onnx_model_path)
    
    # Create TensorRT builder
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    
    # Parse ONNX model
    success = parser.parse_from_file(onnx_model_path)
    if not success:
        for idx in range(parser.num_errors):
            print(parser.get_error(idx))
        return False
    
    # Build engine
    config = builder.create_builder_config()
    if use_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    
    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        print("Failed to build engine")
        return False
    
    # Create runtime and deserialize engine
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(serialized_engine)
    context = engine.create_execution_context()
    
    # Prepare input data
    input_shape = network.get_input(0).shape
    input_data = np.random.randn(*input_shape).astype(np.float32)
    
    # Run inference with TensorRT
    # ... (inference code)
    
    # Run inference with ONNX Runtime for comparison
    ort_session = ort.InferenceSession(onnx_model_path)
    ort_inputs = {ort_session.get_inputs()[0].name: input_data}
    ort_outputs = ort_session.run(None, ort_inputs)
    
    # Compare outputs
    # ... (comparison code)
    
    # Check if output is all zeros (the bug symptom)
    trt_output_mean = np.mean(np.abs(trt_output))
    if trt_output_mean < 1e-10:
        print(f"FAIL: Output is all zeros (mean: {trt_output_mean})")
        return False
    
    print(f"PASS: Output has valid values (mean: {trt_output_mean})")
    return True

if __name__ == "__main__":
    # Test cases
    test_cases = [
        ("t5_fp32_encoder.onnx", False),  # FP32 model, FP32 inference
        ("t5_fp32_encoder.onnx", True),   # FP32 model, FP16 inference
        ("t5_fp16_encoder.onnx", True),   # FP16 model, FP16 inference
    ]
    
    for model_path, use_fp16 in test_cases:
        print(f"\nTesting: {model_path} with FP16={use_fp16}")
        result = test_fp16_conversion(model_path, use_fp16)
        print(f"Result: {'PASS' if result else 'FAIL'}")
```

## Performance Testing

### Metrics to Measure
1. **Accuracy**: Compare outputs with ONNX Runtime
2. **Memory Usage**: Verify no memory leaks
3. **Conversion Time**: Ensure no significant performance regression
4. **Inference Speed**: Verify FP16 inference is faster than FP32

### Acceptance Criteria
- ✅ All test cases pass
- ✅ No memory leaks detected
- ✅ Conversion time within 10% of baseline
- ✅ FP16 inference is at least 1.5x faster than FP32
- ✅ Accuracy within 1% of ONNX Runtime for FP32→FP16
- ✅ Accuracy within 0.1% of ONNX Runtime for FP16→FP16

## Regression Testing

Ensure the fix doesn't break existing functionality:
1. Run existing TensorRT test suite
2. Test models without external weights
3. Test models with various data types
4. Test models with large weights (>2GB)
5. Test models with multiple external weight files

## Notes

- The original issue was reported with TensorRT 8.5.3.1, but the fix applies to all versions
- External weights are typically used in large models (>2GB) to work around protobuf size limits
- Memory-mapped files are unmapped after reading, so weights must be copied to internal buffers
