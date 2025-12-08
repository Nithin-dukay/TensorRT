#!/usr/bin/env python3
"""Test that onnx_graphsurgeon doesn't use deprecated ONNX functions"""

import sys
sys.path.insert(0, '/vercel/sandbox/tools/onnx-graphsurgeon')

import onnx.helper

# Simulate ONNX 1.20.0 by removing the deprecated functions
if hasattr(onnx.helper, 'float32_to_bfloat16'):
    print("Removing onnx.helper.float32_to_bfloat16 to simulate ONNX 1.20.0...")
    delattr(onnx.helper, 'float32_to_bfloat16')

if hasattr(onnx.helper, 'float32_to_float8e4m3'):
    print("Removing onnx.helper.float32_to_float8e4m3 to simulate ONNX 1.20.0...")
    delattr(onnx.helper, 'float32_to_float8e4m3')

# Now try to import onnx_graphsurgeon
print("\nAttempting to import onnx_graphsurgeon...")
try:
    import onnx_graphsurgeon as gs
    print("✓ Import successful! (No deprecated functions used)")
except AttributeError as e:
    print(f"✗ Import failed with AttributeError: {e}")
    print("This means the code is still using deprecated functions!")
    sys.exit(1)
except Exception as e:
    print(f"✗ Import failed with unexpected error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test creating a graph with bfloat16
print("\nTesting bfloat16 conversion...")
import numpy as np
import onnx

try:
    import ml_dtypes
    
    values = np.random.random_sample(size=(3, 224, 224)).astype(np.float32)
    tensor = gs.Constant(name="test_bf16", values=values, export_dtype=onnx.TensorProto.BFLOAT16)
    
    input_tensor = gs.Variable(name="input", dtype=np.float32, shape=(1, 3, 224, 224))
    output_tensor = gs.Variable(name="output", dtype=np.float32, shape=(1, 3, 224, 224))
    
    node = gs.Node(op="Add", inputs=[input_tensor, tensor], outputs=[output_tensor])
    graph = gs.Graph(nodes=[node], inputs=[input_tensor], outputs=[output_tensor])
    
    model = gs.export_onnx(graph)
    print("✓ BFloat16 conversion works without deprecated functions!")
    
except Exception as e:
    print(f"✗ BFloat16 test failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "="*60)
print("SUCCESS: onnx_graphsurgeon is compatible with ONNX 1.20.0!")
print("="*60)
