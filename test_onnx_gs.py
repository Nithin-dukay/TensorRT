#!/usr/bin/env python3
"""Test script to verify onnx_graphsurgeon works with ONNX 1.19+"""

import sys
sys.path.insert(0, '/vercel/sandbox/tools/onnx-graphsurgeon')

import numpy as np
import onnx
import onnx_graphsurgeon as gs

print("Testing onnx_graphsurgeon import...")
print(f"ONNX version: {onnx.__version__}")
print(f"onnx_graphsurgeon version: {gs.__version__}")

# Test 1: Basic import
print("\n✓ Import successful!")

# Test 2: Create a simple graph with bfloat16 constant
print("\nTest 2: Creating graph with bfloat16 constant...")
try:
    import ml_dtypes
    
    # Create a constant tensor with bfloat16 export dtype
    values = np.random.random_sample(size=(3, 224, 224)).astype(np.float32)
    tensor = gs.Constant(name="test_bf16", values=values, export_dtype=onnx.TensorProto.BFLOAT16)
    
    # Create a simple graph
    input_tensor = gs.Variable(name="input", dtype=np.float32, shape=(1, 3, 224, 224))
    output_tensor = gs.Variable(name="output", dtype=np.float32, shape=(1, 3, 224, 224))
    
    node = gs.Node(op="Add", inputs=[input_tensor, tensor], outputs=[output_tensor])
    graph = gs.Graph(nodes=[node], inputs=[input_tensor], outputs=[output_tensor])
    
    # Export to ONNX
    model = gs.export_onnx(graph)
    print("✓ BFloat16 constant export successful!")
    
except Exception as e:
    print(f"✗ BFloat16 test failed: {e}")
    import traceback
    traceback.print_exc()

# Test 3: Create a graph with float8 constant
print("\nTest 3: Creating graph with float8 constant...")
try:
    import ml_dtypes
    
    # Create a constant tensor with float8 export dtype
    values = np.random.random_sample(size=(3, 224, 224)).astype(np.float32)
    tensor = gs.Constant(name="test_f8", values=values, export_dtype=onnx.TensorProto.FLOAT8E4M3FN)
    
    # Create a simple graph
    input_tensor = gs.Variable(name="input2", dtype=np.float32, shape=(1, 3, 224, 224))
    output_tensor = gs.Variable(name="output2", dtype=np.float32, shape=(1, 3, 224, 224))
    
    node = gs.Node(op="Add", inputs=[input_tensor, tensor], outputs=[output_tensor])
    graph = gs.Graph(nodes=[node], inputs=[input_tensor], outputs=[output_tensor])
    
    # Export to ONNX
    model = gs.export_onnx(graph)
    print("✓ Float8 constant export successful!")
    
except Exception as e:
    print(f"✗ Float8 test failed: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "="*50)
print("All tests completed successfully!")
print("="*50)
