#!/usr/bin/env python3
"""
Test script to reproduce GitHub Issue #4551: Incorrect CumSum outputs since TensorRT 10.8+

This script creates a TensorRT network with multiple cumulative layers on different axes
and verifies if the outputs are correct.
"""

import tensorrt as trt
import numpy as np
import torch


def create_cumsum_engine(input_shape=(4, 2)):
    """Create TensorRT engine with cumsum operations using add_cumulative layer"""
    logger = trt.Logger(trt.Logger.WARNING)

    builder = trt.Builder(logger)
    network = builder.create_network(0)

    # Input tensor
    input_tensor = network.add_input("data", trt.float32, input_shape)

    # Create scalar axis tensors for cumulative operations (must be 0D/scalar)
    axis_0_tensor = network.add_constant(shape=(), weights=np.array(0, dtype=np.int32))
    axis_1_tensor = network.add_constant(shape=(), weights=np.array(1, dtype=np.int32))

    # Add cumulative layer for axis=0
    cumulative_0 = network.add_cumulative(
        input_tensor,
        axis_0_tensor.get_output(0),
        trt.CumulativeOperation.SUM,
        exclusive=False,
        reverse=False,
    )
    output_0 = cumulative_0.get_output(0)

    # Add cumulative layer for axis=1
    cumulative_1 = network.add_cumulative(
        input_tensor,
        axis_1_tensor.get_output(0),
        trt.CumulativeOperation.SUM,
        exclusive=False,
        reverse=False,
    )
    output_1 = cumulative_1.get_output(0)

    # Mark outputs
    network.mark_output(output_0)
    network.mark_output(output_1)
    output_0.name = "cumsum_axis_0"
    output_1.name = "cumsum_axis_1"

    # Build engine
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 20) # 1 MiB
    serialized_engine = builder.build_serialized_network(network, config)

    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(serialized_engine)
    return engine


def run_tensorrt_inference(engine, input_tensor: torch.tensor):
    """Run inference using TensorRT engine"""
    context = engine.create_execution_context()

    # Set tensor addresses for v3 API
    context.set_tensor_address("data", input_tensor.data_ptr())

    # Allocate output tensors as torch CUDA tensors
    output_0_tensor = torch.empty_like(input_tensor)
    output_1_tensor = torch.empty_like(input_tensor)

    context.set_tensor_address("cumsum_axis_0", output_0_tensor.data_ptr())
    context.set_tensor_address("cumsum_axis_1", output_1_tensor.data_ptr())

    # Run inference
    context.execute_async_v3(stream_handle=0)

    # Copy outputs back to CPU numpy arrays
    output_0 = output_0_tensor.cpu().numpy()
    output_1 = output_1_tensor.cpu().numpy()

    return output_0, output_1


def test_cumsum_implementations():
    """Test and compare different cumsum implementations"""
    print("Testing cumsum implementations...")

    # Test data
    input_shape = (4, 2)
    test_data = np.ones(input_shape, dtype=np.float32)

    print(f"Input data:\n{test_data}\n")

    # NumPy reference
    np_cumsum_0 = np.cumsum(test_data, axis=0)
    np_cumsum_1 = np.cumsum(test_data, axis=1)

    print("NumPy cumsum axis=0:")
    print(np_cumsum_0)
    print("\nNumPy cumsum axis=1:")
    print(np_cumsum_1)

    # Test TensorRT implementation with add_cumulative
    print("\n" + "=" * 50)
    print("Testing TensorRT add_cumulative approach...")

    engine = create_cumsum_engine(input_shape)
    test_tensor = torch.from_numpy(test_data).float().cuda()
    trt_out_0, trt_out_1 = run_tensorrt_inference(engine, test_tensor)

    print("TensorRT cumsum axis=0:")
    print(trt_out_0)
    print("\nTensorRT cumsum axis=1:")
    print(trt_out_1)

    # Check for correctness
    print("\n" + "=" * 50)
    print("Verification:")
    axis_0_correct = np.allclose(np_cumsum_0, trt_out_0)
    axis_1_correct = np.allclose(np_cumsum_1, trt_out_1)
    
    print(f"Axis 0 correct: {axis_0_correct}")
    print(f"Axis 1 correct: {axis_1_correct}")
    
    if not axis_0_correct:
        print(f"Axis 0 error: max diff = {np.max(np.abs(np_cumsum_0 - trt_out_0))}")
    if not axis_1_correct:
        print(f"Axis 1 error: max diff = {np.max(np.abs(np_cumsum_1 - trt_out_1))}")
    
    return axis_0_correct and axis_1_correct


if __name__ == "__main__":
    test_cumsum_implementations()
