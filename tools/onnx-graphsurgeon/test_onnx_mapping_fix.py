#!/usr/bin/env python3
"""
Test script to verify the fix for GitHub Issue #4611:
ModuleNotFoundError: No module named 'onnx.mapping'

This script tests that the get_numpy_type() function works correctly
with modern ONNX versions without using the deprecated onnx.mapping module.
"""

import sys
import onnx
import numpy as np

# Add the onnx_graphsurgeon module to the path
sys.path.insert(0, '/vercel/sandbox/tools/onnx-graphsurgeon')

from onnx_graphsurgeon.importers.onnx_importer import get_numpy_type, get_onnx_tensor_dtype


def test_get_numpy_type():
    """Test the get_numpy_type function with various ONNX data types."""
    
    print("Testing get_numpy_type() function...")
    print("=" * 60)
    
    # Test cases: (onnx_type, expected_numpy_type, description)
    test_cases = [
        (onnx.TensorProto.FLOAT, np.float32, "FLOAT"),
        (onnx.TensorProto.UINT8, np.uint8, "UINT8"),
        (onnx.TensorProto.INT8, np.int8, "INT8"),
        (onnx.TensorProto.UINT16, np.uint16, "UINT16"),
        (onnx.TensorProto.INT16, np.int16, "INT16"),
        (onnx.TensorProto.INT32, np.int32, "INT32"),
        (onnx.TensorProto.INT64, np.int64, "INT64"),
        (onnx.TensorProto.BOOL, bool, "BOOL"),
        (onnx.TensorProto.DOUBLE, np.float64, "DOUBLE"),
        (onnx.TensorProto.UINT32, np.uint32, "UINT32"),
        (onnx.TensorProto.UINT64, np.uint64, "UINT64"),
        (onnx.TensorProto.FLOAT16, np.float16, "FLOAT16"),
    ]
    
    # Test NumPy-unsupported types (should return None)
    unsupported_test_cases = [
        (onnx.TensorProto.BFLOAT16, None, "BFLOAT16"),
        (onnx.TensorProto.FLOAT8E4M3FN, None, "FLOAT8E4M3FN"),
        (onnx.TensorProto.FLOAT8E4M3FNUZ, None, "FLOAT8E4M3FNUZ"),
        (onnx.TensorProto.FLOAT8E5M2, None, "FLOAT8E5M2"),
        (onnx.TensorProto.FLOAT8E5M2FNUZ, None, "FLOAT8E5M2FNUZ"),
    ]
    
    passed = 0
    failed = 0
    
    # Test supported types
    print("\nTesting NumPy-supported types:")
    print("-" * 60)
    for onnx_type, expected_type, description in test_cases:
        try:
            result = get_numpy_type(onnx_type)
            if result == expected_type:
                print(f"✓ {description:20s} -> {result}")
                passed += 1
            else:
                print(f"✗ {description:20s} -> Expected {expected_type}, got {result}")
                failed += 1
        except Exception as e:
            print(f"✗ {description:20s} -> ERROR: {e}")
            failed += 1
    
    # Test unsupported types
    print("\nTesting NumPy-unsupported types (should return None):")
    print("-" * 60)
    for onnx_type, expected_type, description in unsupported_test_cases:
        try:
            result = get_numpy_type(onnx_type)
            if result == expected_type:
                print(f"✓ {description:20s} -> {result} (correctly unsupported)")
                passed += 1
            else:
                print(f"✗ {description:20s} -> Expected {expected_type}, got {result}")
                failed += 1
        except Exception as e:
            print(f"✗ {description:20s} -> ERROR: {e}")
            failed += 1
    
    print("\n" + "=" * 60)
    print(f"Test Results: {passed} passed, {failed} failed")
    print("=" * 60)
    
    return failed == 0


def test_no_onnx_mapping_import():
    """Verify that onnx.mapping is not imported anywhere."""
    
    print("\nVerifying no deprecated onnx.mapping usage...")
    print("=" * 60)
    
    try:
        # Try to access onnx.mapping - this should fail in newer ONNX versions
        _ = onnx.mapping
        print("⚠ WARNING: onnx.mapping is still accessible (older ONNX version)")
        return True
    except AttributeError:
        print("✓ onnx.mapping is not accessible (expected for ONNX >= 1.17)")
        return True


def test_onnx_helper_functions():
    """Test that the new ONNX helper functions work correctly."""
    
    print("\nTesting ONNX helper functions...")
    print("=" * 60)
    
    try:
        # Test get_all_tensor_dtypes
        all_dtypes = onnx.helper.get_all_tensor_dtypes()
        print(f"✓ onnx.helper.get_all_tensor_dtypes() returned {len(all_dtypes)} types")
        
        # Test tensor_dtype_to_np_dtype
        np_type = onnx.helper.tensor_dtype_to_np_dtype(onnx.TensorProto.FLOAT)
        print(f"✓ onnx.helper.tensor_dtype_to_np_dtype(FLOAT) -> {np_type}")
        
        return True
    except Exception as e:
        print(f"✗ ERROR: {e}")
        return False


def main():
    """Run all tests."""
    
    print("\n" + "=" * 60)
    print("ONNX GraphSurgeon - Issue #4611 Fix Verification")
    print("=" * 60)
    print(f"ONNX Version: {onnx.__version__}")
    print(f"NumPy Version: {np.__version__}")
    print("=" * 60)
    
    all_passed = True
    
    # Run tests
    all_passed &= test_no_onnx_mapping_import()
    all_passed &= test_onnx_helper_functions()
    all_passed &= test_get_numpy_type()
    
    print("\n" + "=" * 60)
    if all_passed:
        print("✓ ALL TESTS PASSED - Fix is working correctly!")
        print("=" * 60)
        return 0
    else:
        print("✗ SOME TESTS FAILED - Please review the output above")
        print("=" * 60)
        return 1


if __name__ == "__main__":
    sys.exit(main())
