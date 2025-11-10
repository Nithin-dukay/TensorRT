#!/usr/bin/env python3
"""
Test script to verify the enhanced debug precision functionality.

This script creates a simple ONNX model and tests the precision debugging tool
to ensure layer information is properly collected and displayed.
"""

import numpy as np
import sys
import os

# Add Polygraphy to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../.."))

try:
    import onnx
    from onnx import helper, TensorProto
    import tensorrt as trt
    from polygraphy import mod
    from polygraphy.backend.trt import CreateNetwork, CreateConfig
    from polygraphy.logger import G_LOGGER
    
    trt_util = mod.lazy_import("polygraphy.backend.trt.util")
    
    print("✓ All required imports successful")
except ImportError as e:
    print(f"✗ Import error: {e}")
    print("Note: This test requires ONNX, TensorRT, and Polygraphy to be installed")
    sys.exit(1)


def create_simple_model():
    """Create a simple ONNX model for testing."""
    # Input
    input_tensor = helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 3, 224, 224])
    
    # Output
    output_tensor = helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 10])
    
    # Create nodes
    nodes = []
    
    # Conv layer
    conv_weights = helper.make_tensor(
        'conv_weights',
        TensorProto.FLOAT,
        [16, 3, 3, 3],
        np.random.randn(16, 3, 3, 3).astype(np.float32).flatten().tolist()
    )
    nodes.append(helper.make_node('Conv', ['input', 'conv_weights'], ['conv_out'], 
                                   name='Conv_0', kernel_shape=[3, 3], pads=[1, 1, 1, 1]))
    
    # ReLU
    nodes.append(helper.make_node('Relu', ['conv_out'], ['relu_out'], name='Relu_1'))
    
    # MaxPool
    nodes.append(helper.make_node('MaxPool', ['relu_out'], ['pool_out'], 
                                   name='MaxPool_2', kernel_shape=[2, 2], strides=[2, 2]))
    
    # Flatten
    nodes.append(helper.make_node('Flatten', ['pool_out'], ['flatten_out'], 
                                   name='Flatten_3', axis=1))
    
    # Gemm (Fully Connected)
    fc_weights = helper.make_tensor(
        'fc_weights',
        TensorProto.FLOAT,
        [10, 175616],  # Approximate size after pooling
        np.random.randn(10, 175616).astype(np.float32).flatten().tolist()
    )
    fc_bias = helper.make_tensor(
        'fc_bias',
        TensorProto.FLOAT,
        [10],
        np.random.randn(10).astype(np.float32).tolist()
    )
    nodes.append(helper.make_node('Gemm', ['flatten_out', 'fc_weights', 'fc_bias'], ['output'], 
                                   name='Gemm_4'))
    
    # Create graph
    graph = helper.make_graph(
        nodes,
        'test_model',
        [input_tensor],
        [output_tensor],
        [conv_weights, fc_weights, fc_bias]
    )
    
    # Create model
    model = helper.make_model(graph, producer_name='test_precision_debug')
    model.opset_import[0].version = 11
    
    return model


def test_layer_info_collection():
    """Test that layer information is properly collected."""
    print("\n" + "="*80)
    print("TEST: Layer Information Collection")
    print("="*80)
    
    try:
        # Create a simple model
        model = create_simple_model()
        model_path = '/tmp/test_model.onnx'
        onnx.save(model, model_path)
        print(f"✓ Created test ONNX model: {model_path}")
        
        # Parse with TensorRT
        with CreateNetwork() as network:
            parser = trt.OnnxParser(network[1], trt_util.get_trt_logger())
            
            with open(model_path, 'rb') as f:
                if not parser.parse(f.read()):
                    for i in range(parser.num_errors):
                        print(f"✗ Parser error: {parser.get_error(i)}")
                    return False
            
            print(f"✓ Parsed ONNX model into TensorRT network")
            print(f"  Network has {len(network[1])} layers")
            
            # Collect layer information (simulating what precision.py does)
            layer_info = []
            for index, layer in enumerate(network[1]):
                input_names, _ = trt_util.get_layer_input_names_meta(layer)
                output_names, _ = trt_util.get_layer_output_names_meta(layer)
                layer_info.append({
                    'index': index,
                    'name': layer.name,
                    'type': str(layer.type).replace('LayerType.', ''),
                    'inputs': input_names,
                    'outputs': output_names
                })
            
            print(f"✓ Collected information for {len(layer_info)} layers")
            
            # Display layer information
            print(f"\n{'Index':<8} | {'Layer Name':<40} | {'Layer Type':<20}")
            print(f"{'-'*8}-+-{'-'*40}-+-{'-'*20}")
            for info in layer_info:
                print(f"{info['index']:<8} | {info['name']:<40} | {info['type']:<20}")
            
            # Verify we have the expected layers
            expected_types = ['CONVOLUTION', 'ACTIVATION', 'POOLING']
            found_types = [info['type'] for info in layer_info[:3]]
            
            if all(expected in found_types for expected in expected_types):
                print(f"\n✓ Found expected layer types: {expected_types}")
            else:
                print(f"\n✗ Expected layer types {expected_types}, but found {found_types}")
                return False
            
            # Test JSON serialization
            import json
            json_str = json.dumps(layer_info, indent=2)
            print(f"\n✓ Layer information is JSON serializable")
            print(f"  JSON size: {len(json_str)} bytes")
            
            return True
            
    except Exception as e:
        print(f"✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_marker_functionality():
    """Test the marker classes with layer information."""
    print("\n" + "="*80)
    print("TEST: Marker Functionality")
    print("="*80)
    
    try:
        # Import the precision module
        from polygraphy.tools.debug.subtool.precision import BisectMarker, LinearMarker
        
        # Create mock layer info
        layer_info = [
            {'index': i, 'name': f'Layer_{i}', 'type': 'CONVOLUTION', 
             'inputs': [f'input_{i}'], 'outputs': [f'output_{i}']}
            for i in range(10)
        ]
        
        # Test BisectMarker
        print("\nTesting BisectMarker:")
        marker = BisectMarker(max_layers=10, direction='forward')
        marker.set_layer_info(layer_info)
        marker.precision_name = 'float32'
        marker.output_file = None
        
        print(f"✓ Created BisectMarker with {marker.max_layers} layers")
        print(f"  Initial num_layers_to_mark: {marker.num_layers_to_mark}")
        
        # Simulate finding the right number of layers
        marker.good = 5
        print(f"✓ Set good value to {marker.good}")
        
        # Test LinearMarker
        print("\nTesting LinearMarker:")
        marker2 = LinearMarker(max_layers=10, direction='reverse')
        marker2.set_layer_info(layer_info)
        marker2.precision_name = 'float32'
        marker2.output_file = None
        
        print(f"✓ Created LinearMarker with {marker2.max_layers} layers")
        print(f"  Initial num_layers_to_mark: {marker2.num_layers_to_mark}")
        
        return True
        
    except Exception as e:
        print(f"✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print("="*80)
    print("Enhanced Polygraphy Debug Precision - Test Suite")
    print("="*80)
    
    results = []
    
    # Run tests
    results.append(("Layer Info Collection", test_layer_info_collection()))
    results.append(("Marker Functionality", test_marker_functionality()))
    
    # Print summary
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    
    for test_name, passed in results:
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"{test_name:<40} {status}")
    
    all_passed = all(result[1] for result in results)
    
    print("="*80)
    if all_passed:
        print("✓ All tests passed!")
        return 0
    else:
        print("✗ Some tests failed")
        return 1


if __name__ == '__main__':
    sys.exit(main())
