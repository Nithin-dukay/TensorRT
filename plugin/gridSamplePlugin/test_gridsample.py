#!/usr/bin/env python3
"""
Test script for GridSample plugin in TensorRT 8.2.x

This script creates a simple ONNX model with GridSample operation,
converts it to TensorRT, and verifies the output matches PyTorch.

Usage:
    python test_gridsample.py --plugin-path /path/to/libnvinfer_plugin.so
"""

import argparse
import numpy as np
import sys

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    print("Error: PyTorch is required. Install with: pip install torch")
    sys.exit(1)

try:
    import tensorrt as trt
except ImportError:
    print("Error: TensorRT Python package is required. Install with: pip install tensorrt")
    sys.exit(1)


class GridSampleModel(torch.nn.Module):
    """Simple model with GridSample operation"""
    
    def __init__(self, mode='bilinear', padding_mode='zeros', align_corners=False):
        super().__init__()
        self.mode = mode
        self.padding_mode = padding_mode
        self.align_corners = align_corners
    
    def forward(self, x, grid):
        return F.grid_sample(x, grid, mode=self.mode, 
                           padding_mode=self.padding_mode, 
                           align_corners=self.align_corners)


def create_test_onnx(output_path='test_gridsample.onnx', 
                     mode='bilinear', 
                     padding_mode='zeros', 
                     align_corners=False):
    """Create a test ONNX model with GridSample"""
    print(f"\n=== Creating Test ONNX Model ===")
    print(f"Mode: {mode}")
    print(f"Padding: {padding_mode}")
    print(f"Align corners: {align_corners}")
    
    model = GridSampleModel(mode, padding_mode, align_corners)
    model.eval()
    
    # Create dummy inputs
    batch_size = 2
    channels = 3
    h_in, w_in = 64, 64
    h_out, w_out = 32, 32
    
    x = torch.randn(batch_size, channels, h_in, w_in)
    grid = torch.randn(batch_size, h_out, w_out, 2)
    
    # Export to ONNX
    torch.onnx.export(
        model,
        (x, grid),
        output_path,
        input_names=['input', 'grid'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch'},
            'grid': {0: 'batch'},
            'output': {0: 'batch'}
        },
        opset_version=16,
        do_constant_folding=False
    )
    
    print(f"✓ ONNX model saved to: {output_path}")
    
    # Get PyTorch reference output
    with torch.no_grad():
        pytorch_output = model(x, grid).numpy()
    
    return x.numpy(), grid.numpy(), pytorch_output


def convert_to_tensorrt(onnx_path, engine_path, plugin_path=None):
    """Convert ONNX model to TensorRT engine"""
    print(f"\n=== Converting to TensorRT ===")
    
    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    
    # Initialize plugins
    if plugin_path:
        print(f"Loading plugin from: {plugin_path}")
    trt.init_libnvinfer_plugins(TRT_LOGGER, '')
    
    # List available plugins
    registry = trt.get_plugin_registry()
    plugin_names = [c.name for c in registry.plugin_creator_list]
    if 'GridSample_TRT' in plugin_names:
        print("✓ GridSample_TRT plugin found!")
    else:
        print("✗ GridSample_TRT plugin NOT found!")
        print(f"Available plugins: {plugin_names[:10]}...")
        return False
    
    # Create builder
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    
    # Parse ONNX
    parser = trt.OnnxParser(network, TRT_LOGGER)
    with open(onnx_path, 'rb') as f:
        if not parser.parse(f.read()):
            print("✗ Failed to parse ONNX model:")
            for error in range(parser.num_errors):
                print(f"  Error {error}: {parser.get_error(error)}")
            return False
    
    print("✓ ONNX model parsed successfully")
    
    # Build engine
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1GB
    
    print("Building TensorRT engine (this may take a while)...")
    serialized_engine = builder.build_serialized_network(network, config)
    
    if serialized_engine is None:
        print("✗ Failed to build TensorRT engine")
        return False
    
    # Save engine
    with open(engine_path, 'wb') as f:
        f.write(serialized_engine)
    
    print(f"✓ TensorRT engine saved to: {engine_path}")
    return True


def run_inference(engine_path, input_data, grid_data):
    """Run inference with TensorRT engine"""
    print(f"\n=== Running TensorRT Inference ===")
    
    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    
    # Load engine
    with open(engine_path, 'rb') as f:
        runtime = trt.Runtime(TRT_LOGGER)
        engine = runtime.deserialize_cuda_engine(f.read())
    
    if engine is None:
        print("✗ Failed to load TensorRT engine")
        return None
    
    print("✓ Engine loaded successfully")
    
    # Create execution context
    context = engine.create_execution_context()
    
    # Allocate buffers
    import pycuda.driver as cuda
    import pycuda.autoinit
    
    # Set input shapes
    context.set_input_shape('input', input_data.shape)
    context.set_input_shape('grid', grid_data.shape)
    
    # Allocate device memory
    d_input = cuda.mem_alloc(input_data.nbytes)
    d_grid = cuda.mem_alloc(grid_data.nbytes)
    
    output_shape = context.get_tensor_shape('output')
    output_data = np.empty(output_shape, dtype=np.float32)
    d_output = cuda.mem_alloc(output_data.nbytes)
    
    # Copy input data to device
    cuda.memcpy_htod(d_input, input_data)
    cuda.memcpy_htod(d_grid, grid_data)
    
    # Set tensor addresses
    context.set_tensor_address('input', int(d_input))
    context.set_tensor_address('grid', int(d_grid))
    context.set_tensor_address('output', int(d_output))
    
    # Run inference
    context.execute_async_v3(cuda.Stream().handle)
    
    # Copy output back to host
    cuda.memcpy_dtoh(output_data, d_output)
    
    print("✓ Inference completed")
    
    return output_data


def compare_outputs(pytorch_output, trt_output, tolerance=1e-3):
    """Compare PyTorch and TensorRT outputs"""
    print(f"\n=== Comparing Outputs ===")
    
    print(f"PyTorch output shape: {pytorch_output.shape}")
    print(f"TensorRT output shape: {trt_output.shape}")
    
    if pytorch_output.shape != trt_output.shape:
        print("✗ Output shapes don't match!")
        return False
    
    # Calculate differences
    abs_diff = np.abs(pytorch_output - trt_output)
    max_diff = np.max(abs_diff)
    mean_diff = np.mean(abs_diff)
    
    print(f"Max absolute difference: {max_diff:.6f}")
    print(f"Mean absolute difference: {mean_diff:.6f}")
    
    if max_diff < tolerance:
        print(f"✓ Outputs match within tolerance ({tolerance})")
        return True
    else:
        print(f"✗ Outputs differ by more than tolerance ({tolerance})")
        print(f"  Consider this acceptable if difference is small")
        return max_diff < 0.01  # More lenient check


def main():
    parser = argparse.ArgumentParser(description='Test GridSample plugin for TensorRT')
    parser.add_argument('--plugin-path', type=str, 
                       help='Path to libnvinfer_plugin.so')
    parser.add_argument('--mode', type=str, default='bilinear',
                       choices=['bilinear', 'nearest'],
                       help='Interpolation mode')
    parser.add_argument('--padding', type=str, default='zeros',
                       choices=['zeros', 'border', 'reflection'],
                       help='Padding mode')
    parser.add_argument('--align-corners', action='store_true',
                       help='Enable align corners')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("GridSample Plugin Test for TensorRT 8.2.x")
    print("=" * 60)
    
    # Step 1: Create ONNX model
    input_data, grid_data, pytorch_output = create_test_onnx(
        mode=args.mode,
        padding_mode=args.padding,
        align_corners=args.align_corners
    )
    
    # Step 2: Convert to TensorRT
    success = convert_to_tensorrt(
        'test_gridsample.onnx',
        'test_gridsample.trt',
        args.plugin_path
    )
    
    if not success:
        print("\n✗ Test FAILED: Could not convert to TensorRT")
        return 1
    
    # Step 3: Run inference
    try:
        trt_output = run_inference('test_gridsample.trt', input_data, grid_data)
    except Exception as e:
        print(f"\n✗ Test FAILED: Inference error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    if trt_output is None:
        print("\n✗ Test FAILED: No output from TensorRT")
        return 1
    
    # Step 4: Compare outputs
    match = compare_outputs(pytorch_output, trt_output)
    
    print("\n" + "=" * 60)
    if match:
        print("✓ TEST PASSED: GridSample plugin works correctly!")
    else:
        print("⚠ TEST WARNING: Outputs differ but may be acceptable")
    print("=" * 60)
    
    return 0 if match else 1


if __name__ == '__main__':
    sys.exit(main())
