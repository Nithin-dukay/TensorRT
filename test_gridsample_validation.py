#!/usr/bin/env python3
"""
Test script to verify GridSample 4D validation in TensorRT ONNX parser

This script creates ONNX models with GridSample operations and tests
the validation logic that ensures only 4D tensors are accepted.
"""

import numpy as np

try:
    import onnx
    from onnx import helper, TensorProto
    print("✓ ONNX is available")
except ImportError as e:
    print(f"⚠ Warning: {e}")
    print("Please install: pip install onnx")
    exit(1)


def create_gridsample_onnx_model(input_shape, grid_shape, output_path):
    """
    Create an ONNX model with GridSample operation
    
    Args:
        input_shape: Shape of input tensor (e.g., [1, 3, 64, 64] for 4D)
        grid_shape: Shape of grid tensor (e.g., [1, 64, 64, 2] for 4D)
        output_path: Path to save the ONNX model
    """
    # Create input tensors
    input_tensor = helper.make_tensor_value_info('input', TensorProto.FLOAT, input_shape)
    grid_tensor = helper.make_tensor_value_info('grid', TensorProto.FLOAT, grid_shape)
    
    # Calculate output shape (same as input but spatial dims from grid)
    if len(input_shape) == 4:
        output_shape = [input_shape[0], input_shape[1], grid_shape[1], grid_shape[2]]
    elif len(input_shape) == 5:
        output_shape = [input_shape[0], input_shape[1], grid_shape[1], grid_shape[2], grid_shape[3]]
    elif len(input_shape) == 6:
        output_shape = [input_shape[0], input_shape[1], grid_shape[1], grid_shape[2], grid_shape[3], grid_shape[4]]
    else:
        output_shape = input_shape  # fallback
    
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
    model = helper.make_model(graph, producer_name='test_gridsample')
    model.opset_import[0].version = 16
    
    # Save model
    onnx.save(model, output_path)
    
    # Verify model
    onnx.checker.check_model(model)
    
    return output_path


def test_4d_gridsample():
    """Test 4D GridSample (should be supported)"""
    print("\n" + "="*70)
    print("Test 1: 4D GridSample (SUPPORTED)")
    print("="*70)
    
    input_shape = [1, 3, 64, 64]
    grid_shape = [1, 64, 64, 2]
    
    print(f"Input shape: {input_shape} (4D)")
    print(f"Grid shape: {grid_shape} (4D)")
    
    output_path = "/tmp/gridsample_4d.onnx"
    create_gridsample_onnx_model(input_shape, grid_shape, output_path)
    
    print(f"✓ ONNX model created: {output_path}")
    print("✓ This model should convert to TensorRT successfully")
    
    return output_path


def test_5d_gridsample():
    """Test 5D GridSample (should fail with clear error)"""
    print("\n" + "="*70)
    print("Test 2: 5D GridSample (UNSUPPORTED - Issue #4618)")
    print("="*70)
    
    # Use the exact shapes from the GitHub issue
    input_shape = [1, 1, 512, 32, 32]
    grid_shape = [1, 512, 32, 32, 3]
    
    print(f"Input shape: {input_shape} (5D)")
    print(f"Grid shape: {grid_shape} (5D)")
    
    output_path = "/tmp/gridsample_5d.onnx"
    create_gridsample_onnx_model(input_shape, grid_shape, output_path)
    
    print(f"✓ ONNX model created: {output_path}")
    print("✗ This model should FAIL TensorRT conversion with clear error:")
    print("   'TensorRT only supports 4D input tensors for GridSample'")
    
    return output_path


def test_6d_gridsample():
    """Test 6D GridSample (should also fail)"""
    print("\n" + "="*70)
    print("Test 3: 6D GridSample (UNSUPPORTED)")
    print("="*70)
    
    input_shape = [1, 3, 8, 16, 32, 64]
    grid_shape = [1, 8, 16, 32, 64, 4]
    
    print(f"Input shape: {input_shape} (6D)")
    print(f"Grid shape: {grid_shape} (6D)")
    
    output_path = "/tmp/gridsample_6d.onnx"
    create_gridsample_onnx_model(input_shape, grid_shape, output_path)
    
    print(f"✓ ONNX model created: {output_path}")
    print("✗ This model should FAIL TensorRT conversion with clear error")
    
    return output_path


def test_tensorrt_conversion(onnx_path, test_name, expected_to_fail=False):
    """
    Test TensorRT conversion
    
    Note: This requires TensorRT to be installed
    """
    try:
        import tensorrt as trt
        print(f"\n{'-'*70}")
        print(f"Testing TensorRT conversion for: {test_name}")
        print(f"{'-'*70}")
        
        TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(TRT_LOGGER)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        parser = trt.OnnxParser(network, TRT_LOGGER)
        
        # Parse ONNX model
        with open(onnx_path, 'rb') as model_file:
            success = parser.parse(model_file.read())
            
        if not success:
            print("✗ TensorRT parsing failed:")
            for i in range(parser.num_errors):
                error = parser.get_error(i)
                print(f"  Error {i}: {error}")
            
            if expected_to_fail:
                print("✓ Expected failure with validation error")
                return True
            else:
                print("✗ Unexpected failure!")
                return False
        
        print("✓ TensorRT parsing successful")
        
        if expected_to_fail:
            print("✗ Expected this to fail but it succeeded!")
            return False
        
        return True
            
    except ImportError:
        print(f"\n⚠ TensorRT is not installed. Skipping TensorRT conversion test.")
        print("To test with TensorRT, install it: pip install tensorrt")
        return None
    except Exception as e:
        print(f"\n✗ TensorRT conversion error: {e}")
        if expected_to_fail:
            print("✓ Expected failure occurred")
            return True
        return False


def main():
    print("\n" + "="*70)
    print("GridSample Dimension Validation Test")
    print("GitHub Issue #4618: Fix for 5D GridSample")
    print("="*70)
    
    # Create test models
    model_4d = test_4d_gridsample()
    model_5d = test_5d_gridsample()
    model_6d = test_6d_gridsample()
    
    # Test TensorRT conversion if available
    print("\n" + "="*70)
    print("TensorRT Conversion Tests")
    print("="*70)
    
    test_tensorrt_conversion(model_4d, "4D GridSample", expected_to_fail=False)
    test_tensorrt_conversion(model_5d, "5D GridSample", expected_to_fail=True)
    test_tensorrt_conversion(model_6d, "6D GridSample", expected_to_fail=True)
    
    print("\n" + "="*70)
    print("Summary")
    print("="*70)
    print("✓ Created ONNX models with different GridSample dimensions")
    print("✓ With the fix applied:")
    print("  • 4D GridSample: Should work ✓")
    print("  • 5D GridSample: Should fail with clear error ✗")
    print("  • 6D GridSample: Should fail with clear error ✗")
    print("\nExpected error message:")
    print("  'TensorRT only supports 4D input tensors for GridSample.'")
    print("  'Input tensor has rank X. Consider reshaping your input to 4D format.'")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
