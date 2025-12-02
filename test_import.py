#!/usr/bin/env python3
"""Test script to verify onnx_graphsurgeon import and dtype conversion."""

import sys
sys.path.insert(0, '/vercel/sandbox/tools/onnx-graphsurgeon')

import numpy as np
import ml_dtypes
import onnx

print("=" * 60)
print("Testing onnx_graphsurgeon import and dtype conversions")
print("=" * 60)

# Test 1: Import onnx_graphsurgeon
print("\n1. Testing import...")
try:
    import onnx_graphsurgeon as gs
    print("✓ Successfully imported onnx_graphsurgeon")
    print(f"  Version: {gs.__version__}")
except Exception as e:
    print(f"✗ Failed to import: {e}")
    sys.exit(1)

# Test 2: Test BFLOAT16 conversion
print("\n2. Testing BFLOAT16 conversion...")
try:
    from onnx_graphsurgeon.exporters.onnx_exporter import _NUMPY_ARRAY_CONVERTERS
    
    # Create a float32 array
    float32_arr = np.array([1.5, 2.7, 3.14159], dtype=np.float32)
    
    # Convert using the new converter
    converter = _NUMPY_ARRAY_CONVERTERS[onnx.TensorProto.BFLOAT16]
    converted = converter(float32_arr)
    
    print(f"  Original (float32): {float32_arr}")
    print(f"  Converted (uint16 view): {converted}")
    print(f"  Converted dtype: {converted.dtype}")
    
    # Convert back to verify
    back_converted = converted.view(ml_dtypes.bfloat16).astype(np.float32)
    print(f"  Back to float32: {back_converted}")
    print(f"  Max error: {np.max(np.abs(back_converted - float32_arr))}")
    print("✓ BFLOAT16 conversion works correctly")
except Exception as e:
    print(f"✗ BFLOAT16 conversion failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 3: Test FLOAT8E4M3FN conversion
print("\n3. Testing FLOAT8E4M3FN conversion...")
try:
    # Create a float32 array
    float32_arr = np.array([1.5, 2.7, 3.14159], dtype=np.float32)
    
    # Convert using the new converter
    converter = _NUMPY_ARRAY_CONVERTERS[onnx.TensorProto.FLOAT8E4M3FN]
    converted = converter(float32_arr)
    
    print(f"  Original (float32): {float32_arr}")
    print(f"  Converted (uint8 view): {converted}")
    print(f"  Converted dtype: {converted.dtype}")
    
    # Convert back to verify
    back_converted = converted.view(ml_dtypes.float8_e4m3fn).astype(np.float32)
    print(f"  Back to float32: {back_converted}")
    print(f"  Max error: {np.max(np.abs(back_converted - float32_arr))}")
    print("✓ FLOAT8E4M3FN conversion works correctly")
except Exception as e:
    print(f"✗ FLOAT8E4M3FN conversion failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 4: Test creating a constant with export_dtype
print("\n4. Testing Constant with export_dtype...")
try:
    from onnx_graphsurgeon.ir.tensor import Constant
    from onnx_graphsurgeon.exporters.onnx_exporter import constant_to_onnx_tensor
    
    values = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    tensor = Constant(name="test_tensor", values=values, export_dtype=onnx.TensorProto.BFLOAT16)
    onnx_tensor = constant_to_onnx_tensor(tensor)
    
    print(f"  Created Constant with export_dtype=BFLOAT16")
    print(f"  ONNX tensor name: {onnx_tensor.name}")
    print(f"  ONNX tensor dtype: {onnx_tensor.data_type}")
    print(f"  Expected dtype: {onnx.TensorProto.BFLOAT16}")
    assert onnx_tensor.data_type == onnx.TensorProto.BFLOAT16
    print("✓ Constant export with dtype conversion works correctly")
except Exception as e:
    print(f"✗ Constant export failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "=" * 60)
print("All tests passed! ✓")
print("=" * 60)
