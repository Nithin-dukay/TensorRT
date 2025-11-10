#!/usr/bin/env python3
"""
Test script to validate the GridSample 5D tensor fix for issue #4618.
This script creates ONNX models with different tensor dimensions and attempts
to convert them to TensorRT to verify the error handling.
"""

import torch
import torch.nn as nn
import numpy as np
import sys
import os

try:
    import onnx
    import tensorrt as trt
except ImportError as e:
    print(f"Warning: Required packages not installed: {e}")
    print("This test requires: torch, onnx, tensorrt")
    sys.exit(0)


class GridSampleModel(nn.Module):
    """Simple model that uses grid_sample operation."""
    
    def __init__(self):
        super(GridSampleModel, self).__init__()
    
    def forward(self, img, grid):
        return torch.nn.functional.grid_sample(img, grid, align_corners=False)


def create_onnx_model_4d(output_path):
    """Create ONNX model with 4D tensors (should work)."""
    print("\n=== Creating 4D GridSample ONNX model ===")
    model = GridSampleModel()
    
    # 4D tensors: (N, C, H, W)
    img = torch.ones((1, 1, 32, 32), dtype=torch.float32)
    grid = torch.ones((1, 32, 32, 2), dtype=torch.float32)
    
    torch.onnx.export(
        model,
        (img, grid),
        output_path,
        input_names=['input', 'grid'],
        output_names=['output'],
        opset_version=16,
        verbose=False
    )
    print(f"✓ Created 4D ONNX model: {output_path}")
    return output_path


def create_onnx_model_5d(output_path):
    """Create ONNX model with 5D tensors (should fail with clear error)."""
    print("\n=== Creating 5D GridSample ONNX model ===")
    model = GridSampleModel()
    
    # 5D tensors: (N, C, D, H, W) - This is the problematic case from issue #4618
    img = torch.ones((1, 1, 512, 32, 32), dtype=torch.float32)
    grid = torch.ones((1, 512, 32, 32, 3), dtype=torch.float32)
    
    torch.onnx.export(
        model,
        (img, grid),
        output_path,
        input_names=['input', 'grid'],
        output_names=['output'],
        opset_version=16,
        verbose=False
    )
    print(f"✓ Created 5D ONNX model: {output_path}")
    return output_path


def test_tensorrt_conversion(onnx_path, expected_to_fail=False):
    """
    Test converting ONNX model to TensorRT.
    
    Args:
        onnx_path: Path to ONNX model
        expected_to_fail: If True, we expect this conversion to fail
    """
    print(f"\n=== Testing TensorRT conversion: {onnx_path} ===")
    
    # Create TensorRT logger and builder
    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, TRT_LOGGER)
    
    # Read ONNX model
    with open(onnx_path, 'rb') as f:
        onnx_model = f.read()
    
    # Parse ONNX model
    success = parser.parse(onnx_model)
    
    if not success:
        print("✗ ONNX parsing failed (as expected)" if expected_to_fail else "✗ ONNX parsing failed (UNEXPECTED)")
        for i in range(parser.num_errors):
            error = parser.get_error(i)
            print(f"  Error {i}: {error}")
        
        if expected_to_fail:
            # Check if error message mentions 4D constraint
            error_text = str(parser.get_error(0))
            if "4D" in error_text or "rank" in error_text.lower():
                print("✓ Error message correctly mentions tensor dimension constraint")
                return True
            else:
                print("✗ Error message doesn't clearly explain the 4D constraint")
                return False
        return not expected_to_fail
    
    if expected_to_fail:
        print("✗ Parsing succeeded but was expected to fail!")
        return False
    
    print("✓ ONNX parsing succeeded")
    
    # Try to build engine
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1GB
    
    try:
        serialized_engine = builder.build_serialized_network(network, config)
        if serialized_engine:
            print("✓ TensorRT engine built successfully")
            return True
        else:
            print("✗ Failed to build TensorRT engine")
            return False
    except Exception as e:
        print(f"✗ Exception during engine build: {e}")
        return False


def main():
    """Main test function."""
    print("=" * 70)
    print("GridSample 5D Tensor Fix Test (Issue #4618)")
    print("=" * 70)
    
    # Create test directory
    test_dir = "/tmp/gridsample_test"
    os.makedirs(test_dir, exist_ok=True)
    
    results = {}
    
    # Test 1: 4D tensors (should work)
    onnx_4d = os.path.join(test_dir, "gridsample_4d.onnx")
    try:
        create_onnx_model_4d(onnx_4d)
        results['4D'] = test_tensorrt_conversion(onnx_4d, expected_to_fail=False)
    except Exception as e:
        print(f"✗ Test failed with exception: {e}")
        results['4D'] = False
    
    # Test 2: 5D tensors (should fail with clear error)
    onnx_5d = os.path.join(test_dir, "gridsample_5d.onnx")
    try:
        create_onnx_model_5d(onnx_5d)
        results['5D'] = test_tensorrt_conversion(onnx_5d, expected_to_fail=True)
    except Exception as e:
        print(f"✗ Test failed with exception: {e}")
        results['5D'] = False
    
    # Print summary
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)
    for test_name, passed in results.items():
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"{test_name} tensors: {status}")
    
    all_passed = all(results.values())
    print("\n" + ("=" * 70))
    if all_passed:
        print("✓ ALL TESTS PASSED")
        print("=" * 70)
        return 0
    else:
        print("✗ SOME TESTS FAILED")
        print("=" * 70)
        return 1


if __name__ == "__main__":
    sys.exit(main())
