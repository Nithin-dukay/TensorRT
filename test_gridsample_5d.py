#!/usr/bin/env python3
"""
Test script to reproduce GitHub Issue #4618: GridSample with 5D input failure

This script creates an ONNX model with GridSample using 5D tensors and attempts
to convert it to TensorRT. With the fix, it should provide a clear error message
indicating that only 4D tensors are supported.
"""

import torch
import torch.nn as nn
import numpy as np

try:
    import onnx
    import onnxruntime as ort
    print("✓ ONNX and ONNXRuntime are available")
except ImportError as e:
    print(f"⚠ Warning: {e}")
    print("Please install: pip install onnx onnxruntime")
    exit(1)


class GridSample5DModel(nn.Module):
    """Model with 5D GridSample operation (unsupported by TensorRT)"""
    def forward(self, img, grid):
        return torch.nn.functional.grid_sample(img, grid, align_corners=False)


class GridSample4DModel(nn.Module):
    """Model with 4D GridSample operation (supported by TensorRT)"""
    def forward(self, img, grid):
        return torch.nn.functional.grid_sample(img, grid, align_corners=False)


def create_5d_onnx_model():
    """Create ONNX model with 5D GridSample (should fail with clear error)"""
    print("\n" + "="*70)
    print("Test 1: Creating ONNX model with 5D GridSample (UNSUPPORTED)")
    print("="*70)
    
    model = GridSample5DModel()
    model.eval()
    
    # 5D input as reported in the issue
    img = torch.ones((1, 1, 512, 32, 32), dtype=torch.float32)
    grid = torch.ones((1, 512, 32, 32, 3), dtype=torch.float32)
    
    print(f"Input shape: {img.shape} (5D)")
    print(f"Grid shape: {grid.shape} (5D)")
    
    # Export to ONNX
    onnx_path = "/tmp/gridsample_5d.onnx"
    torch.onnx.export(
        model,
        (img, grid),
        onnx_path,
        input_names=['input', 'grid'],
        output_names=['output'],
        opset_version=16,
        do_constant_folding=False
    )
    
    print(f"✓ ONNX model exported to: {onnx_path}")
    
    # Verify ONNX model
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    print("✓ ONNX model is valid")
    
    # Test with ONNX Runtime
    try:
        ort_session = ort.InferenceSession(onnx_path)
        outputs = ort_session.run(
            None,
            {'input': img.numpy(), 'grid': grid.numpy()}
        )
        print(f"✓ ONNX Runtime inference successful, output shape: {outputs[0].shape}")
    except Exception as e:
        print(f"✗ ONNX Runtime inference failed: {e}")
    
    return onnx_path


def create_4d_onnx_model():
    """Create ONNX model with 4D GridSample (should work)"""
    print("\n" + "="*70)
    print("Test 2: Creating ONNX model with 4D GridSample (SUPPORTED)")
    print("="*70)
    
    model = GridSample4DModel()
    model.eval()
    
    # 4D input (standard case)
    img = torch.ones((1, 3, 64, 64), dtype=torch.float32)
    grid = torch.ones((1, 64, 64, 2), dtype=torch.float32)
    
    print(f"Input shape: {img.shape} (4D)")
    print(f"Grid shape: {grid.shape} (4D)")
    
    # Export to ONNX
    onnx_path = "/tmp/gridsample_4d.onnx"
    torch.onnx.export(
        model,
        (img, grid),
        onnx_path,
        input_names=['input', 'grid'],
        output_names=['output'],
        opset_version=16,
        do_constant_folding=False
    )
    
    print(f"✓ ONNX model exported to: {onnx_path}")
    
    # Verify ONNX model
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    print("✓ ONNX model is valid")
    
    # Test with ONNX Runtime
    try:
        ort_session = ort.InferenceSession(onnx_path)
        outputs = ort_session.run(
            None,
            {'input': img.numpy(), 'grid': grid.numpy()}
        )
        print(f"✓ ONNX Runtime inference successful, output shape: {outputs[0].shape}")
    except Exception as e:
        print(f"✗ ONNX Runtime inference failed: {e}")
    
    return onnx_path


def test_tensorrt_conversion(onnx_path, expected_to_fail=False):
    """
    Test TensorRT conversion (requires TensorRT to be installed)
    
    Note: This function will only run if TensorRT is available.
    With the fix, 5D models should fail with a clear error message.
    """
    try:
        import tensorrt as trt
        print("\n" + "-"*70)
        print("Testing TensorRT conversion...")
        print("-"*70)
        
        TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(TRT_LOGGER)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        parser = trt.OnnxParser(network, TRT_LOGGER)
        
        # Parse ONNX model
        with open(onnx_path, 'rb') as model_file:
            if not parser.parse(model_file.read()):
                print("✗ TensorRT parsing failed:")
                for i in range(parser.num_errors):
                    error = parser.get_error(i)
                    print(f"  Error {i}: {error}")
                if expected_to_fail:
                    print("✓ Expected failure occurred with clear error message")
                    return False
                else:
                    print("✗ Unexpected failure!")
                    return False
        
        print("✓ TensorRT parsing successful")
        
        if expected_to_fail:
            print("✗ Expected this to fail but it succeeded!")
            return False
        
        # Build engine
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1GB
        
        serialized_engine = builder.build_serialized_network(network, config)
        if serialized_engine:
            print("✓ TensorRT engine built successfully")
            return True
        else:
            print("✗ Failed to build TensorRT engine")
            return False
            
    except ImportError:
        print("\n⚠ TensorRT is not installed. Skipping TensorRT conversion test.")
        print("To test with TensorRT, install it: pip install tensorrt")
        return None
    except Exception as e:
        print(f"\n✗ TensorRT conversion error: {e}")
        if expected_to_fail:
            print("✓ Expected failure occurred")
            return False
        return False


def main():
    print("\n" + "="*70)
    print("GridSample 5D Input Validation Test")
    print("GitHub Issue #4618")
    print("="*70)
    
    # Test 1: 5D GridSample (should fail in TensorRT with clear error)
    onnx_5d_path = create_5d_onnx_model()
    test_tensorrt_conversion(onnx_5d_path, expected_to_fail=True)
    
    # Test 2: 4D GridSample (should work in TensorRT)
    onnx_4d_path = create_4d_onnx_model()
    test_tensorrt_conversion(onnx_4d_path, expected_to_fail=False)
    
    print("\n" + "="*70)
    print("Summary")
    print("="*70)
    print("With the fix applied:")
    print("  • 5D GridSample models will fail with a clear error message")
    print("  • 4D GridSample models will continue to work correctly")
    print("  • Error message: 'TensorRT only supports 4D input tensors for GridSample'")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
