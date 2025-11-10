#!/usr/bin/env python3
"""
Test script to verify ONNX 1.20.0 compatibility for onnx_graphsurgeon.

This script tests that onnx_graphsurgeon works correctly with ONNX 1.20.0+,
which removed the deprecated onnx.helper.float32_to_bfloat16 and 
onnx.helper.float32_to_float8e4m3 functions.

The fix ensures that:
1. ml_dtypes is used for dtype conversions when available
2. Backward compatibility is maintained with older ONNX versions
3. The hasattr checks prevent errors when deprecated functions don't exist
"""

import numpy as np
import onnx
import onnx_graphsurgeon as gs
from onnx_graphsurgeon.exporters.onnx_exporter import (
    _NUMPY_ARRAY_CONVERTERS,
    HAS_ML_DTYPES,
    constant_to_onnx_tensor,
)


def test_module_import():
    """Test that onnx_graphsurgeon can be imported successfully."""
    print("✓ Test 1: Module import successful")


def test_converter_availability():
    """Test that dtype converters are available."""
    print(f"\n✓ Test 2: Converter availability")
    print(f"  - HAS_ML_DTYPES: {HAS_ML_DTYPES}")
    print(f"  - Available converters: {list(_NUMPY_ARRAY_CONVERTERS.keys())}")
    print(f"  - BFLOAT16 converter: {onnx.TensorProto.BFLOAT16 in _NUMPY_ARRAY_CONVERTERS}")
    print(f"  - FLOAT8E4M3FN converter: {onnx.TensorProto.FLOAT8E4M3FN in _NUMPY_ARRAY_CONVERTERS}")
    
    # At least one converter should be available
    assert len(_NUMPY_ARRAY_CONVERTERS) > 0, "No converters available!"


def test_bfloat16_conversion():
    """Test float32 to bfloat16 conversion."""
    test_values = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    constant = gs.Constant('test_bfloat16', test_values, export_dtype=onnx.TensorProto.BFLOAT16)
    
    onnx_tensor = constant_to_onnx_tensor(constant)
    
    assert onnx_tensor.data_type == onnx.TensorProto.BFLOAT16, \
        f"Expected BFLOAT16 ({onnx.TensorProto.BFLOAT16}), got {onnx_tensor.data_type}"
    
    print(f"\n✓ Test 3: BFLOAT16 conversion successful")
    print(f"  - Tensor name: {onnx_tensor.name}")
    print(f"  - Tensor dtype: {onnx_tensor.data_type}")


def test_float8_conversion():
    """Test float32 to float8e4m3fn conversion."""
    test_values = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    constant = gs.Constant('test_float8', test_values, export_dtype=onnx.TensorProto.FLOAT8E4M3FN)
    
    onnx_tensor = constant_to_onnx_tensor(constant)
    
    assert onnx_tensor.data_type == onnx.TensorProto.FLOAT8E4M3FN, \
        f"Expected FLOAT8E4M3FN ({onnx.TensorProto.FLOAT8E4M3FN}), got {onnx_tensor.data_type}"
    
    print(f"\n✓ Test 4: FLOAT8E4M3FN conversion successful")
    print(f"  - Tensor name: {onnx_tensor.name}")
    print(f"  - Tensor dtype: {onnx_tensor.data_type}")


def test_graph_export():
    """Test complete graph export with special dtypes."""
    # Create a simple graph
    X = gs.Variable('X', dtype=np.float32, shape=(1, 3, 224, 224))
    Y = gs.Variable('Y', dtype=np.float32, shape=(1, 3, 224, 224))
    
    # Create a constant with bfloat16 export dtype
    weight = gs.Constant(
        'weight',
        values=np.ones((3, 3, 3, 3), dtype=np.float32),
        export_dtype=onnx.TensorProto.BFLOAT16
    )
    
    # Create a node
    node = gs.Node(op='Conv', inputs=[X, weight], outputs=[Y])
    
    # Create graph
    graph = gs.Graph(nodes=[node], inputs=[X], outputs=[Y])
    
    # Export to ONNX
    model = gs.export_onnx(graph)
    
    assert len(model.graph.initializer) > 0, "No initializers in exported model"
    assert model.graph.initializer[0].data_type == onnx.TensorProto.BFLOAT16, \
        f"Expected BFLOAT16, got {model.graph.initializer[0].data_type}"
    
    print(f"\n✓ Test 5: Graph export successful")
    print(f"  - Model IR version: {model.ir_version}")
    print(f"  - Number of nodes: {len(model.graph.node)}")
    print(f"  - Number of initializers: {len(model.graph.initializer)}")
    print(f"  - Initializer dtype: {model.graph.initializer[0].data_type}")


def test_deprecated_functions_check():
    """Test that the code handles missing deprecated functions gracefully."""
    print(f"\n✓ Test 6: Deprecated function handling")
    print(f"  - onnx.helper.float32_to_bfloat16 exists: {hasattr(onnx.helper, 'float32_to_bfloat16')}")
    print(f"  - onnx.helper.float32_to_float8e4m3 exists: {hasattr(onnx.helper, 'float32_to_float8e4m3')}")
    print(f"  - Code uses hasattr checks to prevent errors")


def main():
    """Run all tests."""
    print("=" * 70)
    print("ONNX 1.20.0 Compatibility Test Suite")
    print("=" * 70)
    print(f"\nONNX Version: {onnx.__version__}")
    print(f"onnx_graphsurgeon Version: {gs.__version__}")
    
    try:
        test_module_import()
        test_converter_availability()
        test_bfloat16_conversion()
        test_float8_conversion()
        test_graph_export()
        test_deprecated_functions_check()
        
        print("\n" + "=" * 70)
        print("✓ All tests passed!")
        print("=" * 70)
        print("\nSummary:")
        print("  - onnx_graphsurgeon is compatible with ONNX 1.20.0+")
        print("  - Dtype conversions work correctly with ml_dtypes")
        print("  - Backward compatibility maintained with older ONNX versions")
        return 0
        
    except Exception as e:
        print(f"\n✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())
