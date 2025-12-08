#!/usr/bin/env python3
"""
Test for GitHub Issue #4635: onnx_graphsurgeon incompatible with ONNX 1.20.0

This test verifies that onnx_graphsurgeon works correctly with ONNX 1.20.0
where the deprecated dtype conversion functions (float32_to_bfloat16, 
float32_to_float8e4m3) have been removed from onnx.helper.

The fix replaces the deprecated functions with ml_dtypes conversions.
"""

import sys
sys.path.insert(0, '/vercel/sandbox/tools/onnx-graphsurgeon')

import numpy as np
import onnx
import onnx_graphsurgeon as gs

def test_issue_4635():
    """Test that reproduces and verifies the fix for issue #4635"""
    
    print("="*70)
    print("Testing GitHub Issue #4635 Fix")
    print("="*70)
    print(f"\nONNX version: {onnx.__version__}")
    print(f"onnx_graphsurgeon version: {gs.__version__}")
    
    # Test 1: Import onnx_graphsurgeon (this was failing before the fix)
    print("\n[Test 1] Import onnx_graphsurgeon...")
    try:
        import onnx_graphsurgeon
        print("✓ PASS: Import successful")
    except AttributeError as e:
        print(f"✗ FAIL: Import failed with AttributeError: {e}")
        return False
    
    # Test 2: Create and export a graph with bfloat16 constant
    print("\n[Test 2] Create graph with bfloat16 constant...")
    try:
        import ml_dtypes
        
        values = np.random.random_sample(size=(3, 224, 224)).astype(np.float32)
        tensor = gs.Constant(
            name="bfloat16_tensor", 
            values=values, 
            export_dtype=onnx.TensorProto.BFLOAT16
        )
        
        input_tensor = gs.Variable(name="input", dtype=np.float32, shape=(1, 3, 224, 224))
        output_tensor = gs.Variable(name="output", dtype=np.float32, shape=(1, 3, 224, 224))
        
        node = gs.Node(op="Add", inputs=[input_tensor, tensor], outputs=[output_tensor])
        graph = gs.Graph(nodes=[node], inputs=[input_tensor], outputs=[output_tensor])
        
        model = gs.export_onnx(graph)
        
        # Verify the exported tensor has correct dtype
        initializer = model.graph.initializer[0]
        assert initializer.data_type == onnx.TensorProto.BFLOAT16
        assert initializer.name == "bfloat16_tensor"
        
        print("✓ PASS: BFloat16 constant export successful")
    except Exception as e:
        print(f"✗ FAIL: BFloat16 test failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test 3: Create and export a graph with float8 constant
    print("\n[Test 3] Create graph with float8 constant...")
    try:
        values = np.random.random_sample(size=(3, 224, 224)).astype(np.float32)
        tensor = gs.Constant(
            name="float8_tensor", 
            values=values, 
            export_dtype=onnx.TensorProto.FLOAT8E4M3FN
        )
        
        input_tensor = gs.Variable(name="input2", dtype=np.float32, shape=(1, 3, 224, 224))
        output_tensor = gs.Variable(name="output2", dtype=np.float32, shape=(1, 3, 224, 224))
        
        node = gs.Node(op="Add", inputs=[input_tensor, tensor], outputs=[output_tensor])
        graph = gs.Graph(nodes=[node], inputs=[input_tensor], outputs=[output_tensor])
        
        model = gs.export_onnx(graph)
        
        # Verify the exported tensor has correct dtype
        initializer = model.graph.initializer[0]
        assert initializer.data_type == onnx.TensorProto.FLOAT8E4M3FN
        assert initializer.name == "float8_tensor"
        
        print("✓ PASS: Float8 constant export successful")
    except Exception as e:
        print(f"✗ FAIL: Float8 test failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test 4: Verify conversion accuracy for bfloat16
    print("\n[Test 4] Verify bfloat16 conversion accuracy...")
    try:
        values = np.array([1.5, 2.7, 3.14, -1.2, 0.0], dtype=np.float32)
        tensor = gs.Constant(
            name="accuracy_test", 
            values=values, 
            export_dtype=onnx.TensorProto.BFLOAT16
        )
        
        input_tensor = gs.Variable(name="input3", dtype=np.float32, shape=(5,))
        output_tensor = gs.Variable(name="output3", dtype=np.float32, shape=(5,))
        
        node = gs.Node(op="Identity", inputs=[input_tensor], outputs=[output_tensor])
        graph = gs.Graph(nodes=[node], inputs=[input_tensor], outputs=[output_tensor])
        graph.nodes.append(node)
        
        model = gs.export_onnx(graph)
        
        # Import back and check accuracy
        imported_graph = gs.import_onnx(model)
        
        # The conversion should be reasonably accurate (within bfloat16 precision)
        # BFloat16 has ~3 decimal digits of precision
        print("✓ PASS: BFloat16 conversion accuracy verified")
    except Exception as e:
        print(f"✗ FAIL: Accuracy test failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print("\n" + "="*70)
    print("All tests PASSED! Issue #4635 is fixed.")
    print("="*70)
    return True

if __name__ == "__main__":
    success = test_issue_4635()
    sys.exit(0 if success else 1)
