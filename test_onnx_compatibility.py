#!/usr/bin/env python3
"""
Test script to verify onnx_graphsurgeon compatibility with ONNX 1.20.0+
This reproduces the issue from GitHub Issue #4635
"""

import sys
import os

# Add the onnx-graphsurgeon module to the path
sys.path.insert(0, '/vercel/sandbox/tools/onnx-graphsurgeon')

print("Testing onnx_graphsurgeon import with ONNX compatibility fix...")
print("-" * 60)

try:
    import onnx
    print(f"✓ ONNX version: {onnx.__version__}")
    
    # Check which module has the conversion functions
    has_helper_bfloat = hasattr(onnx.helper, 'float32_to_bfloat16')
    has_numpy_helper_bfloat = hasattr(onnx.numpy_helper, 'float32_to_bfloat16')
    
    print(f"✓ onnx.helper.float32_to_bfloat16 exists: {has_helper_bfloat}")
    print(f"✓ onnx.numpy_helper.float32_to_bfloat16 exists: {has_numpy_helper_bfloat}")
    
    # Try to import onnx_graphsurgeon
    import onnx_graphsurgeon
    print("✓ Successfully imported onnx_graphsurgeon")
    
    # Test basic functionality
    from onnx_graphsurgeon.exporters.onnx_exporter import constant_to_onnx_tensor
    from onnx_graphsurgeon.ir.tensor import Constant
    import numpy as np
    
    # Test BFLOAT16 conversion
    print("\nTesting BFLOAT16 conversion...")
    tensor = Constant(
        name="test_bfloat16",
        values=np.array([1.0, 2.0, 3.0], dtype=np.float32),
        export_dtype=onnx.TensorProto.BFLOAT16
    )
    onnx_tensor = constant_to_onnx_tensor(tensor)
    print(f"✓ BFLOAT16 conversion successful: {onnx_tensor.name}, dtype={onnx_tensor.data_type}")
    
    # Test FLOAT8E4M3FN conversion
    print("\nTesting FLOAT8E4M3FN conversion...")
    tensor = Constant(
        name="test_float8",
        values=np.array([1.0, 2.0, 3.0], dtype=np.float32),
        export_dtype=onnx.TensorProto.FLOAT8E4M3FN
    )
    onnx_tensor = constant_to_onnx_tensor(tensor)
    print(f"✓ FLOAT8E4M3FN conversion successful: {onnx_tensor.name}, dtype={onnx_tensor.data_type}")
    
    print("\n" + "=" * 60)
    print("✓ All tests passed! The fix is working correctly.")
    print("=" * 60)
    
except Exception as e:
    print(f"\n✗ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
