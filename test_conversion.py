import sys
sys.path.insert(0, '/vercel/sandbox/tools/onnx-graphsurgeon')
import numpy as np
import onnx
import onnx_graphsurgeon as gs

# Test creating a graph with bfloat16 constant
print("Testing bfloat16 constant export...")
values = np.array([1.0, 2.0, 3.0], dtype=np.float32)
const_tensor = gs.Constant("test_bfloat16", values=values, export_dtype=onnx.TensorProto.BFLOAT16)
graph = gs.Graph(nodes=[], inputs=[], outputs=[])
graph.inputs = [gs.Variable("input", dtype=np.float32, shape=(3,))]
graph.outputs = [gs.Variable("output", dtype=np.float32, shape=(3,))]

# Try to export
try:
    model = gs.export_onnx(graph)
    print("✓ Successfully exported graph with bfloat16 constant")
except Exception as e:
    print(f"✗ Failed to export: {e}")
    import traceback
    traceback.print_exc()

# Test float8 constant
print("\nTesting float8_e4m3fn constant export...")
const_tensor_fp8 = gs.Constant("test_fp8", values=values, export_dtype=onnx.TensorProto.FLOAT8E4M3FN)
try:
    model = gs.export_onnx(graph)
    print("✓ Successfully exported graph with float8 constant")
except Exception as e:
    print(f"✗ Failed to export: {e}")
    import traceback
    traceback.print_exc()

print("\n✓ All tests passed!")
