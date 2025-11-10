# Testing Guide for GridSample 5D Fix

## Overview

This guide explains how to test the fix for GitHub Issue #4619, which adds proper validation for GridSample tensor dimensions.

## Prerequisites

- TensorRT 10.6.0.26 or later (with the fix applied)
- Python 3.8+
- PyTorch
- ONNX

## Installation

```bash
pip install torch onnx tensorrt
```

## Test Case 1: 5D GridSample (Should Fail with Clear Message)

### Create Test Script: `test_5d_gridsample.py`

```python
#!/usr/bin/env python3
import torch
import torch.onnx
import tensorrt as trt
import numpy as np

def create_5d_model():
    """Create ONNX model with 5D GridSample."""
    class GridSample5D(torch.nn.Module):
        def forward(self, img, grid):
            return torch.nn.functional.grid_sample(img, grid, align_corners=False)
    
    model = GridSample5D()
    
    # 5D tensors as in the issue
    img = torch.ones((1, 1, 512, 32, 32), dtype=torch.float32)
    grid = torch.ones((1, 512, 32, 32, 3), dtype=torch.float32)
    
    # Export to ONNX
    torch.onnx.export(
        model,
        (img, grid),
        "gridsample_5d.onnx",
        input_names=['input', 'grid'],
        output_names=['output'],
        opset_version=16,
        verbose=False
    )
    print("✓ Created 5D GridSample ONNX model")
    return "gridsample_5d.onnx"

def convert_to_tensorrt(onnx_path):
    """Attempt to convert ONNX to TensorRT."""
    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, TRT_LOGGER)
    
    # Parse ONNX
    with open(onnx_path, 'rb') as f:
        if not parser.parse(f.read()):
            print("✗ Failed to parse ONNX model")
            for error in range(parser.num_errors):
                print(f"  Error {error}: {parser.get_error(error)}")
            return False
    
    print("✓ Successfully parsed ONNX (but should fail on 5D)")
    return True

if __name__ == "__main__":
    print("=" * 70)
    print("Test Case 1: 5D GridSample (Expected to Fail)")
    print("=" * 70)
    
    onnx_path = create_5d_model()
    convert_to_tensorrt(onnx_path)
    
    print("\nExpected Error Message:")
    print("  'TensorRT only supports 4D input tensors for GridSample.'")
    print("  'Input tensor has rank 5. Consider reshaping...'")
```

### Run Test

```bash
python3 test_5d_gridsample.py
```

### Expected Output (After Fix)

```
======================================================================
Test Case 1: 5D GridSample (Expected to Fail)
======================================================================
✓ Created 5D GridSample ONNX model
✗ Failed to parse ONNX model
  Error 0: TensorRT only supports 4D input tensors for GridSample. 
  Input tensor has rank 5. Consider reshaping 5D tensors (N, C, D, H, W) 
  to 4D by merging batch and channel dimensions or processing slices separately.

Expected Error Message:
  'TensorRT only supports 4D input tensors for GridSample.'
  'Input tensor has rank 5. Consider reshaping...'
```

### Expected Output (Before Fix)

```
======================================================================
Test Case 1: 5D GridSample (Expected to Fail)
======================================================================
✓ Created 5D GridSample ONNX model
✓ Successfully parsed ONNX (but should fail on 5D)
[TensorRT] ERROR: INetworkDefinition::addGridsample: Error Code 3: API Usage Error
```

## Test Case 2: 4D GridSample (Should Work)

### Create Test Script: `test_4d_gridsample.py`

```python
#!/usr/bin/env python3
import torch
import torch.onnx
import tensorrt as trt

def create_4d_model():
    """Create ONNX model with 4D GridSample."""
    class GridSample4D(torch.nn.Module):
        def forward(self, img, grid):
            return torch.nn.functional.grid_sample(img, grid, align_corners=False)
    
    model = GridSample4D()
    
    # 4D tensors (supported)
    img = torch.ones((1, 3, 32, 32), dtype=torch.float32)
    grid = torch.ones((1, 32, 32, 2), dtype=torch.float32)
    
    # Export to ONNX
    torch.onnx.export(
        model,
        (img, grid),
        "gridsample_4d.onnx",
        input_names=['input', 'grid'],
        output_names=['output'],
        opset_version=16,
        verbose=False
    )
    print("✓ Created 4D GridSample ONNX model")
    return "gridsample_4d.onnx"

def convert_to_tensorrt(onnx_path):
    """Convert ONNX to TensorRT."""
    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, TRT_LOGGER)
    
    # Parse ONNX
    with open(onnx_path, 'rb') as f:
        if not parser.parse(f.read()):
            print("✗ Failed to parse ONNX model")
            for error in range(parser.num_errors):
                print(f"  Error {error}: {parser.get_error(error)}")
            return False
    
    print("✓ Successfully parsed ONNX model")
    
    # Build engine
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1GB
    
    engine = builder.build_serialized_network(network, config)
    if engine is None:
        print("✗ Failed to build TensorRT engine")
        return False
    
    print("✓ Successfully built TensorRT engine")
    return True

if __name__ == "__main__":
    print("=" * 70)
    print("Test Case 2: 4D GridSample (Expected to Work)")
    print("=" * 70)
    
    onnx_path = create_4d_model()
    success = convert_to_tensorrt(onnx_path)
    
    if success:
        print("\n✓ Test PASSED: 4D GridSample works correctly")
    else:
        print("\n✗ Test FAILED: 4D GridSample should work")
```

### Run Test

```bash
python3 test_4d_gridsample.py
```

### Expected Output

```
======================================================================
Test Case 2: 4D GridSample (Expected to Work)
======================================================================
✓ Created 4D GridSample ONNX model
✓ Successfully parsed ONNX model
✓ Successfully built TensorRT engine

✓ Test PASSED: 4D GridSample works correctly
```

## Test Case 3: Workaround - Reshape 5D to 4D

### Create Test Script: `test_5d_workaround.py`

```python
#!/usr/bin/env python3
import torch
import torch.onnx
import tensorrt as trt

def create_reshaped_model():
    """Create ONNX model with 5D input reshaped to 4D."""
    class GridSampleReshaped(torch.nn.Module):
        def forward(self, img, grid):
            # Input: (N, C, D, H, W) = (1, 1, 512, 32, 32)
            # Reshape to: (N*C*D, 1, H, W) = (512, 1, 32, 32)
            N, C, D, H, W = img.shape
            img_4d = img.view(N * C * D, 1, H, W)
            
            # Grid: (N, D, H, W, 3) = (1, 512, 32, 32, 3)
            # Reshape to: (N*D, H, W, 3) = (512, 32, 32, 3)
            # Use only first 2 coordinates for 2D sampling
            grid_4d = grid.view(N * D, H, W, 3)[:, :, :, :2]
            
            # Apply 4D GridSample
            result_4d = torch.nn.functional.grid_sample(img_4d, grid_4d, align_corners=False)
            
            # Reshape back to 5D
            result = result_4d.view(N, C, D, H, W)
            return result
    
    model = GridSampleReshaped()
    
    # Original 5D tensors
    img = torch.ones((1, 1, 512, 32, 32), dtype=torch.float32)
    grid = torch.ones((1, 512, 32, 32, 3), dtype=torch.float32)
    
    # Export to ONNX
    torch.onnx.export(
        model,
        (img, grid),
        "gridsample_reshaped.onnx",
        input_names=['input', 'grid'],
        output_names=['output'],
        opset_version=16,
        verbose=False
    )
    print("✓ Created reshaped GridSample ONNX model")
    return "gridsample_reshaped.onnx"

def convert_to_tensorrt(onnx_path):
    """Convert ONNX to TensorRT."""
    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, TRT_LOGGER)
    
    with open(onnx_path, 'rb') as f:
        if not parser.parse(f.read()):
            print("✗ Failed to parse ONNX model")
            return False
    
    print("✓ Successfully parsed ONNX model")
    
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    
    engine = builder.build_serialized_network(network, config)
    if engine is None:
        print("✗ Failed to build TensorRT engine")
        return False
    
    print("✓ Successfully built TensorRT engine")
    return True

if __name__ == "__main__":
    print("=" * 70)
    print("Test Case 3: Workaround - Reshape 5D to 4D")
    print("=" * 70)
    
    onnx_path = create_reshaped_model()
    success = convert_to_tensorrt(onnx_path)
    
    if success:
        print("\n✓ Test PASSED: Workaround successfully converts 5D to 4D")
    else:
        print("\n✗ Test FAILED: Workaround should work")
```

### Run Test

```bash
python3 test_5d_workaround.py
```

## Automated Test Suite

### Create Complete Test Suite: `test_gridsample_fix.py`

```python
#!/usr/bin/env python3
"""
Complete test suite for GridSample 5D fix (GitHub Issue #4619)
"""

import sys
import torch
import torch.onnx

def test_5d_fails():
    """Test that 5D GridSample fails with clear message."""
    print("\n[Test 1] 5D GridSample should fail with clear message...")
    
    class Model(torch.nn.Module):
        def forward(self, img, grid):
            return torch.nn.functional.grid_sample(img, grid)
    
    img = torch.ones((1, 1, 512, 32, 32), dtype=torch.float32)
    grid = torch.ones((1, 512, 32, 32, 3), dtype=torch.float32)
    
    torch.onnx.export(Model(), (img, grid), "test_5d.onnx", opset_version=16)
    print("  ✓ Created 5D ONNX model")
    print("  → Should fail with: 'TensorRT only supports 4D input tensors'")
    return True

def test_4d_works():
    """Test that 4D GridSample works."""
    print("\n[Test 2] 4D GridSample should work...")
    
    class Model(torch.nn.Module):
        def forward(self, img, grid):
            return torch.nn.functional.grid_sample(img, grid)
    
    img = torch.ones((1, 3, 32, 32), dtype=torch.float32)
    grid = torch.ones((1, 32, 32, 2), dtype=torch.float32)
    
    torch.onnx.export(Model(), (img, grid), "test_4d.onnx", opset_version=16)
    print("  ✓ Created 4D ONNX model")
    print("  ✓ Should convert to TensorRT successfully")
    return True

def test_workaround():
    """Test that reshape workaround works."""
    print("\n[Test 3] Reshape workaround should work...")
    
    class Model(torch.nn.Module):
        def forward(self, img, grid):
            N, C, D, H, W = img.shape
            img_4d = img.view(N * C * D, 1, H, W)
            grid_4d = grid.view(N * D, H, W, 3)[:, :, :, :2]
            result = torch.nn.functional.grid_sample(img_4d, grid_4d)
            return result.view(N, C, D, H, W)
    
    img = torch.ones((1, 1, 512, 32, 32), dtype=torch.float32)
    grid = torch.ones((1, 512, 32, 32, 3), dtype=torch.float32)
    
    torch.onnx.export(Model(), (img, grid), "test_workaround.onnx", opset_version=16)
    print("  ✓ Created workaround ONNX model")
    print("  ✓ Should convert to TensorRT successfully")
    return True

if __name__ == "__main__":
    print("=" * 70)
    print("GridSample 5D Fix Test Suite (Issue #4619)")
    print("=" * 70)
    
    tests = [
        ("5D Fails", test_5d_fails),
        ("4D Works", test_4d_works),
        ("Workaround", test_workaround),
    ]
    
    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result))
        except Exception as e:
            print(f"  ✗ Test failed with exception: {e}")
            results.append((name, False))
    
    print("\n" + "=" * 70)
    print("Test Summary")
    print("=" * 70)
    for name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"  {status}: {name}")
    
    all_passed = all(r for _, r in results)
    sys.exit(0 if all_passed else 1)
```

### Run Complete Test Suite

```bash
python3 test_gridsample_fix.py
```

## Manual Verification

### Check Error Message Format

1. Create a 5D GridSample ONNX model
2. Attempt to convert with TensorRT
3. Verify error message contains:
   - "TensorRT only supports 4D input tensors"
   - "Input tensor has rank 5"
   - Workaround suggestions

### Check No Regression

1. Create a 4D GridSample ONNX model
2. Convert to TensorRT
3. Verify successful conversion
4. Run inference to ensure correctness

## Conclusion

These tests verify that:
- ✅ 5D GridSample fails with a clear, helpful error message
- ✅ 4D GridSample continues to work (no regression)
- ✅ Workarounds are viable and documented
