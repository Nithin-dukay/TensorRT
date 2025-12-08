#!/usr/bin/env python3
"""
Quick test script for FP16 conversion examples.
This script verifies that the strongly-typed approach works correctly.
"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def test_imports():
    """Test that required imports work"""
    print("Testing imports...")
    try:
        import tensorrt as trt
        print(f"✓ TensorRT version: {trt.__version__}")
        
        import numpy as np
        print(f"✓ NumPy version: {np.__version__}")
        
        return True
    except ImportError as e:
        print(f"✗ Import failed: {e}")
        return False


def test_strongly_typed_network():
    """Test creating a strongly-typed network"""
    print("\nTesting strongly-typed network creation...")
    try:
        import tensorrt as trt
        import numpy as np
        
        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        
        # Create strongly-typed network
        network_flags = (
            1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH) |
            1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
        )
        network = builder.create_network(network_flags)
        
        # Verify it's strongly typed
        is_strongly_typed = network.get_flag(
            trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED
        )
        
        if is_strongly_typed:
            print("✓ Strongly-typed network created successfully")
        else:
            print("✗ Network is not strongly-typed")
            return False
        
        # Test adding layers with explicit casting
        input_tensor = network.add_input(
            name="input",
            dtype=trt.float32,
            shape=(1, 10)
        )
        
        # Cast to FP16
        cast_to_fp16 = network.add_cast(input_tensor, trt.DataType.HALF)
        print("✓ Added cast to FP16")
        
        # Add a simple operation in FP16
        weights_fp16 = np.random.randn(10, 5).astype(np.float16)
        weights_const = network.add_constant(
            shape=(10, 5),
            weights=trt.Weights(weights_fp16)
        )
        
        matmul = network.add_matrix_multiply(
            cast_to_fp16.get_output(0),
            trt.MatrixOperation.NONE,
            weights_const.get_output(0),
            trt.MatrixOperation.NONE
        )
        print("✓ Added FP16 matrix multiply")
        
        # Cast back to FP32
        cast_to_fp32 = network.add_cast(
            matmul.get_output(0),
            trt.DataType.FLOAT
        )
        print("✓ Added cast to FP32")
        
        # Mark output
        output = cast_to_fp32.get_output(0)
        output.name = "output"
        network.mark_output(output)
        
        print(f"✓ Network has {network.num_layers} layers")
        print(f"✓ Output dtype: {output.dtype}")
        
        return True
        
    except Exception as e:
        print(f"✗ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_cast_operations():
    """Test various cast operations"""
    print("\nTesting cast operations...")
    try:
        import tensorrt as trt
        
        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        
        network_flags = (
            1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH) |
            1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
        )
        network = builder.create_network(network_flags)
        
        # Test FP32 -> FP16
        input_fp32 = network.add_input("input_fp32", trt.float32, (1, 10))
        cast_fp16 = network.add_cast(input_fp32, trt.DataType.HALF)
        assert cast_fp16.get_output(0).dtype == trt.DataType.HALF
        print("✓ FP32 -> FP16 cast works")
        
        # Test FP16 -> FP32
        cast_fp32 = network.add_cast(cast_fp16.get_output(0), trt.DataType.FLOAT)
        assert cast_fp32.get_output(0).dtype == trt.DataType.FLOAT
        print("✓ FP16 -> FP32 cast works")
        
        # Test INT32 -> INT64
        input_int32 = network.add_input("input_int32", trt.int32, (1, 10))
        cast_int64 = network.add_cast(input_int32, trt.DataType.INT64)
        assert cast_int64.get_output(0).dtype == trt.DataType.INT64
        print("✓ INT32 -> INT64 cast works")
        
        return True
        
    except Exception as e:
        print(f"✗ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests"""
    print("=" * 80)
    print("  TensorRT FP16 Conversion Test Suite")
    print("=" * 80)
    
    tests = [
        ("Import Test", test_imports),
        ("Strongly-Typed Network Test", test_strongly_typed_network),
        ("Cast Operations Test", test_cast_operations),
    ]
    
    results = []
    for test_name, test_func in tests:
        print(f"\n{'=' * 80}")
        print(f"Running: {test_name}")
        print('=' * 80)
        result = test_func()
        results.append((test_name, result))
    
    # Summary
    print("\n" + "=" * 80)
    print("  Test Summary")
    print("=" * 80)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✓ PASSED" if result else "✗ FAILED"
        print(f"{status}: {test_name}")
    
    print(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n✅ All tests passed!")
        return 0
    else:
        print(f"\n❌ {total - passed} test(s) failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
