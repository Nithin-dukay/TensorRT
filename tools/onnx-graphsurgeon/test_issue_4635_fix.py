#!/usr/bin/env python3
"""
Test script to verify the fix for GitHub Issue #4635:
onnx_graphsurgeon incompatible with ONNX 1.20.0

This script demonstrates that the fix allows onnx_graphsurgeon to work
with ONNX 1.20.0 where the deprecated helper functions have been removed.
"""

import sys
import numpy as np
import onnx

print("="*70)
print("Testing Fix for GitHub Issue #4635")
print("onnx_graphsurgeon incompatible with ONNX 1.20.0")
print("="*70)

print(f"\nONNX Version: {onnx.__version__}")

# Test 1: Import onnx_graphsurgeon
print("\n[Test 1] Importing onnx_graphsurgeon...")
try:
    import onnx_graphsurgeon as gs
    print(f"✓ Successfully imported onnx_graphsurgeon v{gs.__version__}")
except Exception as e:
    print(f"✗ Failed to import: {e}")
    sys.exit(1)

# Test 2: Create a simple graph with BFLOAT16 constant
print("\n[Test 2] Creating graph with BFLOAT16 constant...")
try:
    values = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    constant = gs.Constant(name="weights", values=values, export_dtype=onnx.TensorProto.BFLOAT16)
    
    input_tensor = gs.Variable(name="input", dtype=np.float32, shape=(1, 4))
    output_tensor = gs.Variable(name="output", dtype=np.float32, shape=(1, 4))
    
    node = gs.Node(op="Add", inputs=[input_tensor, constant], outputs=[output_tensor])
    graph = gs.Graph(nodes=[node], inputs=[input_tensor], outputs=[output_tensor])
    
    model = gs.export_onnx(graph)
    print(f"✓ Successfully created graph with BFLOAT16 constant")
    print(f"  Model has {len(model.graph.node)} node(s)")
    print(f"  Model has {len(model.graph.initializer)} initializer(s)")
except Exception as e:
    print(f"✗ Failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 3: Create a graph with FLOAT8E4M3FN constant
print("\n[Test 3] Creating graph with FLOAT8E4M3FN constant...")
try:
    values = np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float32)
    constant = gs.Constant(name="fp8_weights", values=values, export_dtype=onnx.TensorProto.FLOAT8E4M3FN)
    
    input_tensor = gs.Variable(name="input2", dtype=np.float32, shape=(1, 4))
    output_tensor = gs.Variable(name="output2", dtype=np.float32, shape=(1, 4))
    
    node = gs.Node(op="Mul", inputs=[input_tensor, constant], outputs=[output_tensor])
    graph = gs.Graph(nodes=[node], inputs=[input_tensor], outputs=[output_tensor])
    
    model = gs.export_onnx(graph)
    print(f"✓ Successfully created graph with FLOAT8E4M3FN constant")
    print(f"  Model has {len(model.graph.node)} node(s)")
    print(f"  Model has {len(model.graph.initializer)} initializer(s)")
except Exception as e:
    print(f"✗ Failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 4: Verify conversion accuracy
print("\n[Test 4] Verifying conversion accuracy...")
try:
    import ml_dtypes
    
    # Test BFLOAT16 conversion
    original = np.array([1.0, 2.5, -3.75], dtype=np.float32)
    constant = gs.Constant(name="test", values=original, export_dtype=onnx.TensorProto.BFLOAT16)
    onnx_tensor = gs.exporters.onnx_exporter.OnnxExporter.export_tensor_proto(constant)
    
    # Convert back to verify
    converted_back = np.frombuffer(onnx_tensor.raw_data, dtype=np.uint16)
    converted_back = np.frombuffer(converted_back.tobytes(), dtype=ml_dtypes.bfloat16).astype(np.float32)
    
    # Check that values are close (bfloat16 has lower precision)
    max_diff = np.max(np.abs(converted_back - original))
    print(f"✓ BFLOAT16 conversion accuracy: max difference = {max_diff:.6f}")
    assert max_diff < 0.02, f"Conversion accuracy too low: {max_diff}"
    
    # Test FLOAT8E4M3FN conversion
    original = np.array([1.0, 2.0, 0.5], dtype=np.float32)
    constant = gs.Constant(name="test2", values=original, export_dtype=onnx.TensorProto.FLOAT8E4M3FN)
    onnx_tensor = gs.exporters.onnx_exporter.OnnxExporter.export_tensor_proto(constant)
    
    # Convert back to verify
    converted_back = np.frombuffer(onnx_tensor.raw_data, dtype=np.uint8)
    converted_back = np.frombuffer(converted_back.tobytes(), dtype=ml_dtypes.float8_e4m3fn).astype(np.float32)
    
    max_diff = np.max(np.abs(converted_back - original))
    print(f"✓ FLOAT8E4M3FN conversion accuracy: max difference = {max_diff:.6f}")
    assert max_diff < 0.35, f"Conversion accuracy too low: {max_diff}"
    
except Exception as e:
    print(f"✗ Failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "="*70)
print("✓ All tests passed!")
print("="*70)
print("\nThe fix successfully resolves GitHub Issue #4635.")
print("onnx_graphsurgeon is now compatible with ONNX 1.20.0+")
