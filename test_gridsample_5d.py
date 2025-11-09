#!/usr/bin/env python3
"""
Test script to verify GridSample 5D input validation.
This script creates ONNX models with both 4D and 5D GridSample operations
and attempts to parse them with TensorRT to verify error handling.
"""

import sys

try:
    import onnx
    from onnx import helper, TensorProto
except ImportError:
    print("Installing onnx...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "onnx"])
    import onnx
    from onnx import helper, TensorProto

def create_gridsample_onnx_model(input_shape, grid_shape, output_path):
    """
    Create an ONNX model with GridSample operation.
    
    Args:
        input_shape: Shape of input tensor (e.g., [1, 1, 512, 32, 32] for 5D)
        grid_shape: Shape of grid tensor (e.g., [1, 512, 32, 32, 3] for 5D)
        output_path: Path to save the ONNX model
    """
    # Create input tensors
    input_tensor = helper.make_tensor_value_info('input', TensorProto.FLOAT, input_shape)
    grid_tensor = helper.make_tensor_value_info('grid', TensorProto.FLOAT, grid_shape)
    
    # Create output tensor (shape depends on input and grid)
    output_shape = list(input_shape)
    if len(grid_shape) == 4:
        output_shape[2] = grid_shape[1]  # H
        output_shape[3] = grid_shape[2]  # W
    elif len(grid_shape) == 5:
        output_shape[2] = grid_shape[1]  # D
        output_shape[3] = grid_shape[2]  # H
        output_shape[4] = grid_shape[3]  # W
    
    output_tensor = helper.make_tensor_value_info('output', TensorProto.FLOAT, output_shape)
    
    # Create GridSample node
    gridsample_node = helper.make_node(
        'GridSample',
        inputs=['input', 'grid'],
        outputs=['output'],
        mode='bilinear',
        padding_mode='zeros',
        align_corners=0
    )
    
    # Create graph
    graph = helper.make_graph(
        [gridsample_node],
        'GridSampleTest',
        [input_tensor, grid_tensor],
        [output_tensor]
    )
    
    # Create model
    model = helper.make_model(graph, producer_name='test')
    model.opset_import[0].version = 16  # GridSample is available from opset 16
    
    # Save model
    onnx.save(model, output_path)
    print(f"Created ONNX model: {output_path}")
    print(f"  Input shape: {input_shape}")
    print(f"  Grid shape: {grid_shape}")
    print(f"  Output shape: {output_shape}")
    return output_path

def test_with_tensorrt(onnx_path):
    """
    Try to parse the ONNX model with TensorRT.
    
    Args:
        onnx_path: Path to ONNX model
        
    Returns:
        True if parsing succeeded, False otherwise
    """
    try:
        import tensorrt as trt
    except ImportError:
        print("TensorRT Python package not available. Skipping TensorRT test.")
        print("To test with TensorRT, install it with: pip install tensorrt")
        return None
    
    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    
    try:
        # Create builder and network
        builder = trt.Builder(TRT_LOGGER)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        parser = trt.OnnxParser(network, TRT_LOGGER)
        
        # Parse ONNX model
        with open(onnx_path, 'rb') as model_file:
            if not parser.parse(model_file.read()):
                print(f"\nFailed to parse {onnx_path}")
                for i in range(parser.num_errors):
                    error = parser.get_error(i)
                    print(f"  Error {i}: {error}")
                return False
        
        print(f"\nSuccessfully parsed {onnx_path}")
        return True
        
    except Exception as e:
        print(f"\nException while parsing {onnx_path}: {e}")
        return False

def main():
    print("=" * 80)
    print("GridSample 5D Input Validation Test")
    print("=" * 80)
    
    # Test 1: Create 4D GridSample model (should work)
    print("\n[Test 1] Creating 4D GridSample model (should be supported)...")
    model_4d = create_gridsample_onnx_model(
        input_shape=[1, 1, 32, 32],
        grid_shape=[1, 16, 16, 2],
        output_path='/tmp/gridsample_4d.onnx'
    )
    
    # Test 2: Create 5D GridSample model (should fail with clear error)
    print("\n[Test 2] Creating 5D GridSample model (should fail with validation error)...")
    model_5d = create_gridsample_onnx_model(
        input_shape=[1, 1, 512, 32, 32],
        grid_shape=[1, 512, 32, 32, 3],
        output_path='/tmp/gridsample_5d.onnx'
    )
    
    # Test with TensorRT if available
    print("\n" + "=" * 80)
    print("Testing with TensorRT Parser")
    print("=" * 80)
    
    result_4d = test_with_tensorrt(model_4d)
    result_5d = test_with_tensorrt(model_5d)
    
    # Summary
    print("\n" + "=" * 80)
    print("Test Summary")
    print("=" * 80)
    if result_4d is not None and result_5d is not None:
        print(f"4D GridSample: {'PASS' if result_4d else 'FAIL'} (expected: PASS)")
        print(f"5D GridSample: {'FAIL' if not result_5d else 'PASS'} (expected: FAIL with clear error)")
        
        if result_4d and not result_5d:
            print("\n✓ All tests passed! The fix is working correctly.")
            print("  - 4D GridSample is supported")
            print("  - 5D GridSample fails with a clear error message")
            return 0
        else:
            print("\n✗ Tests did not pass as expected.")
            return 1
    else:
        print("TensorRT not available - only ONNX model creation was tested.")
        print("Models created successfully:")
        print(f"  - 4D model: {model_4d}")
        print(f"  - 5D model: {model_5d}")
        return 0

if __name__ == "__main__":
    sys.exit(main())
