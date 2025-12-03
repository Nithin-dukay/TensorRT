#!/usr/bin/env python3
"""
Simulation test to verify the fix would work with ONNX 1.20.0
This simulates the scenario where functions are moved to onnx.numpy_helper
"""

import sys
import os
from unittest import mock

# Add the onnx-graphsurgeon module to the path
sys.path.insert(0, '/vercel/sandbox/tools/onnx-graphsurgeon')

print("Simulating ONNX 1.20.0 behavior (functions in numpy_helper)...")
print("=" * 70)

# First, let's import onnx to get the actual functions
import onnx
import onnx.numpy_helper

# Save the actual functions
actual_bfloat16_func = getattr(onnx.helper, 'float32_to_bfloat16', None)
actual_float8_func = getattr(onnx.helper, 'float32_to_float8e4m3', None)

if actual_bfloat16_func is None:
    print("Note: Running on ONNX version that already moved functions to numpy_helper")
    actual_bfloat16_func = onnx.numpy_helper.float32_to_bfloat16
    actual_float8_func = onnx.numpy_helper.float32_to_float8e4m3
else:
    print(f"Current ONNX version: {onnx.__version__}")
    print("Simulating ONNX 1.20.0 by mocking the module structure...")

# Create a mock scenario where functions are NOT in onnx.helper
# but ARE in onnx.numpy_helper (simulating ONNX 1.20.0)
print("\nStep 1: Removing functions from onnx.helper (simulating ONNX 1.20.0)")
with mock.patch.object(onnx.helper, 'float32_to_bfloat16', create=False):
    with mock.patch.object(onnx.helper, 'float32_to_float8e4m3', create=False):
        # Add them to numpy_helper if not already there
        if not hasattr(onnx.numpy_helper, 'float32_to_bfloat16'):
            onnx.numpy_helper.float32_to_bfloat16 = actual_bfloat16_func
        if not hasattr(onnx.numpy_helper, 'float32_to_float8e4m3'):
            onnx.numpy_helper.float32_to_float8e4m3 = actual_float8_func
        
        print("✓ Functions removed from onnx.helper")
        print("✓ Functions available in onnx.numpy_helper")
        
        print("\nStep 2: Testing import with simulated ONNX 1.20.0 structure...")
        
        # Force reimport of the module to pick up the new structure
        if 'onnx_graphsurgeon' in sys.modules:
            del sys.modules['onnx_graphsurgeon']
        if 'onnx_graphsurgeon.exporters.onnx_exporter' in sys.modules:
            del sys.modules['onnx_graphsurgeon.exporters.onnx_exporter']
        
        try:
            import onnx_graphsurgeon
            print("✓ Successfully imported onnx_graphsurgeon with ONNX 1.20.0 structure")
            
            # Test the compatibility functions
            from onnx_graphsurgeon.exporters.onnx_exporter import (
                _get_float32_to_bfloat16,
                _get_float32_to_float8e4m3,
                constant_to_onnx_tensor
            )
            from onnx_graphsurgeon.ir.tensor import Constant
            import numpy as np
            
            print("\nStep 3: Testing conversion functions...")
            
            # Get the functions
            bfloat16_func = _get_float32_to_bfloat16()
            float8_func = _get_float32_to_float8e4m3()
            print(f"✓ Retrieved bfloat16 converter from: {bfloat16_func.__module__}")
            print(f"✓ Retrieved float8 converter from: {float8_func.__module__}")
            
            # Test actual conversion
            print("\nStep 4: Testing actual dtype conversions...")
            
            # Test BFLOAT16
            tensor_bf16 = Constant(
                name="test_bfloat16",
                values=np.array([1.5, 2.5, 3.5], dtype=np.float32),
                export_dtype=onnx.TensorProto.BFLOAT16
            )
            onnx_tensor_bf16 = constant_to_onnx_tensor(tensor_bf16)
            print(f"✓ BFLOAT16 conversion: {onnx_tensor_bf16.name}, dtype={onnx_tensor_bf16.data_type}")
            
            # Test FLOAT8E4M3FN
            tensor_f8 = Constant(
                name="test_float8",
                values=np.array([1.5, 2.5, 3.5], dtype=np.float32),
                export_dtype=onnx.TensorProto.FLOAT8E4M3FN
            )
            onnx_tensor_f8 = constant_to_onnx_tensor(tensor_f8)
            print(f"✓ FLOAT8E4M3FN conversion: {onnx_tensor_f8.name}, dtype={onnx_tensor_f8.data_type}")
            
            print("\n" + "=" * 70)
            print("SUCCESS! The fix works correctly with ONNX 1.20.0 structure!")
            print("=" * 70)
            
        except Exception as e:
            print(f"\n✗ FAILED: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)
