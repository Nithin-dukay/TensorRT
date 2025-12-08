#!/usr/bin/env python3
"""
TensorRT ONNX Quick Start Example

This example demonstrates how to:
1. Create a simple ONNX model
2. Convert it to TensorRT engine
3. Run inference with the engine
4. Compare performance

Requirements:
    pip install tensorrt onnx numpy

Usage:
    python3 quickstart_onnx.py
"""

import os
import time
import numpy as np

def create_sample_onnx_model(filename="simple_model.onnx"):
    """
    Create a simple ONNX model for demonstration.
    Model: Y = (X * 2) + 1
    """
    try:
        import onnx
        from onnx import helper, TensorProto
    except ImportError:
        print("Error: ONNX is not installed. Install with: pip install onnx")
        return False
    
    print("\n" + "=" * 70)
    print("Step 1: Creating Sample ONNX Model")
    print("=" * 70)
    
    # Define input and output
    X = helper.make_tensor_value_info('X', TensorProto.FLOAT, [1, 3, 224, 224])
    Y = helper.make_tensor_value_info('Y', TensorProto.FLOAT, [1, 3, 224, 224])
    
    # Create nodes: Y = (X * 2) + 1
    mul_node = helper.make_node(
        'Mul',
        inputs=['X', 'two'],
        outputs=['mul_out'],
        name='multiply'
    )
    
    add_node = helper.make_node(
        'Add',
        inputs=['mul_out', 'one'],
        outputs=['Y'],
        name='add'
    )
    
    # Create constant tensors
    two = helper.make_tensor('two', TensorProto.FLOAT, [1], [2.0])
    one = helper.make_tensor('one', TensorProto.FLOAT, [1], [1.0])
    
    # Create graph
    graph = helper.make_graph(
        nodes=[mul_node, add_node],
        name='simple_model',
        inputs=[X],
        outputs=[Y],
        initializer=[two, one]
    )
    
    # Create model
    model = helper.make_model(graph, producer_name='tensorrt-quickstart')
    model.opset_import[0].version = 13
    
    # Check model
    try:
        onnx.checker.check_model(model)
        print(f"✅ ONNX model created and validated")
    except Exception as e:
        print(f"❌ Model validation failed: {e}")
        return False
    
    # Save model
    onnx.save(model, filename)
    print(f"✅ Model saved to: {filename}")
    print(f"   Input shape: [1, 3, 224, 224]")
    print(f"   Output shape: [1, 3, 224, 224]")
    print(f"   Operation: Y = (X * 2) + 1")
    
    return True

def build_tensorrt_engine(onnx_file, engine_file="simple_model.engine", use_fp16=True):
    """
    Build TensorRT engine from ONNX model.
    
    Args:
        onnx_file: Path to ONNX model
        engine_file: Path to save TensorRT engine
        use_fp16: Enable FP16 precision (faster on modern GPUs)
    """
    try:
        import tensorrt as trt
    except ImportError:
        print("Error: TensorRT is not installed. Install with: pip install tensorrt")
        return None
    
    print("\n" + "=" * 70)
    print("Step 2: Building TensorRT Engine")
    print("=" * 70)
    
    # Create logger
    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    
    # Create builder
    builder = trt.Builder(TRT_LOGGER)
    
    # Create network with explicit batch
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    
    # Create ONNX parser
    parser = trt.OnnxParser(network, TRT_LOGGER)
    
    # Parse ONNX model
    print(f"📖 Parsing ONNX model: {onnx_file}")
    with open(onnx_file, 'rb') as model_file:
        if not parser.parse(model_file.read()):
            print("❌ Failed to parse ONNX model")
            for error_idx in range(parser.num_errors):
                print(f"   Error {error_idx}: {parser.get_error(error_idx)}")
            return None
    
    print(f"✅ ONNX model parsed successfully")
    print(f"   Network inputs: {network.num_inputs}")
    print(f"   Network outputs: {network.num_outputs}")
    print(f"   Network layers: {network.num_layers}")
    
    # Create builder config
    config = builder.create_builder_config()
    
    # Set memory pool limit (1 GB workspace)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    
    # Enable FP16 if supported and requested
    if use_fp16 and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
        print("✅ FP16 mode enabled")
    else:
        print("ℹ️  Using FP32 mode")
    
    # Build engine
    print("🔨 Building TensorRT engine... (this may take a minute)")
    start_time = time.time()
    
    serialized_engine = builder.build_serialized_network(network, config)
    
    if serialized_engine is None:
        print("❌ Failed to build TensorRT engine")
        return None
    
    build_time = time.time() - start_time
    print(f"✅ Engine built successfully in {build_time:.2f} seconds")
    
    # Save engine
    with open(engine_file, 'wb') as f:
        f.write(serialized_engine)
    
    engine_size = os.path.getsize(engine_file) / (1024 * 1024)  # MB
    print(f"✅ Engine saved to: {engine_file}")
    print(f"   Engine size: {engine_size:.2f} MB")
    
    return serialized_engine

def run_inference_with_tensorrt(engine_file, num_iterations=100):
    """
    Run inference using TensorRT engine.
    
    Args:
        engine_file: Path to TensorRT engine
        num_iterations: Number of inference iterations for benchmarking
    """
    try:
        import tensorrt as trt
        import pycuda.driver as cuda
        import pycuda.autoinit
    except ImportError as e:
        print(f"Error: Required package not installed: {e}")
        print("Install with: pip install pycuda")
        return None
    
    print("\n" + "=" * 70)
    print("Step 3: Running Inference with TensorRT")
    print("=" * 70)
    
    # Create logger
    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    
    # Load engine
    print(f"📖 Loading engine: {engine_file}")
    with open(engine_file, 'rb') as f:
        runtime = trt.Runtime(TRT_LOGGER)
        engine = runtime.deserialize_cuda_engine(f.read())
    
    if engine is None:
        print("❌ Failed to load engine")
        return None
    
    print(f"✅ Engine loaded successfully")
    
    # Create execution context
    context = engine.create_execution_context()
    
    # Get input/output information
    input_name = engine.get_tensor_name(0)
    output_name = engine.get_tensor_name(1)
    input_shape = engine.get_tensor_shape(input_name)
    output_shape = engine.get_tensor_shape(output_name)
    
    print(f"   Input: {input_name}, shape: {input_shape}")
    print(f"   Output: {output_name}, shape: {output_shape}")
    
    # Allocate host and device buffers
    input_size = trt.volume(input_shape)
    output_size = trt.volume(output_shape)
    
    # Create input data
    h_input = np.random.randn(input_size).astype(np.float32)
    h_output = np.empty(output_size, dtype=np.float32)
    
    # Allocate device memory
    d_input = cuda.mem_alloc(h_input.nbytes)
    d_output = cuda.mem_alloc(h_output.nbytes)
    
    # Create stream
    stream = cuda.Stream()
    
    # Warm-up run
    cuda.memcpy_htod_async(d_input, h_input, stream)
    context.set_tensor_address(input_name, int(d_input))
    context.set_tensor_address(output_name, int(d_output))
    context.execute_async_v3(stream_handle=stream.handle)
    cuda.memcpy_dtoh_async(h_output, d_output, stream)
    stream.synchronize()
    
    print(f"✅ Warm-up inference completed")
    
    # Benchmark
    print(f"🔥 Running {num_iterations} iterations for benchmarking...")
    
    start_time = time.time()
    for _ in range(num_iterations):
        cuda.memcpy_htod_async(d_input, h_input, stream)
        context.execute_async_v3(stream_handle=stream.handle)
        cuda.memcpy_dtoh_async(h_output, d_output, stream)
        stream.synchronize()
    
    total_time = time.time() - start_time
    avg_time = (total_time / num_iterations) * 1000  # ms
    throughput = num_iterations / total_time
    
    print(f"✅ Benchmark completed")
    print(f"   Total time: {total_time:.3f} seconds")
    print(f"   Average inference time: {avg_time:.3f} ms")
    print(f"   Throughput: {throughput:.2f} inferences/second")
    
    # Verify output
    h_input_reshaped = h_input.reshape(input_shape)
    h_output_reshaped = h_output.reshape(output_shape)
    expected_output = (h_input_reshaped * 2.0) + 1.0
    
    if np.allclose(h_output_reshaped, expected_output, rtol=1e-3):
        print(f"✅ Output verification passed (Y = X * 2 + 1)")
    else:
        print(f"⚠️  Output verification failed")
        max_diff = np.max(np.abs(h_output_reshaped - expected_output))
        print(f"   Max difference: {max_diff}")
    
    return avg_time

def run_inference_with_onnx(onnx_file, num_iterations=100):
    """
    Run inference using ONNX Runtime for comparison.
    
    Args:
        onnx_file: Path to ONNX model
        num_iterations: Number of inference iterations
    """
    try:
        import onnxruntime as ort
    except ImportError:
        print("\nℹ️  ONNX Runtime not installed, skipping comparison")
        print("   Install with: pip install onnxruntime")
        return None
    
    print("\n" + "=" * 70)
    print("Step 4: Running Inference with ONNX Runtime (for comparison)")
    print("=" * 70)
    
    # Create session
    session = ort.InferenceSession(onnx_file, providers=['CPUExecutionProvider'])
    
    input_name = session.get_inputs()[0].name
    input_shape = session.get_inputs()[0].shape
    
    # Create input data
    input_data = np.random.randn(*input_shape).astype(np.float32)
    
    # Warm-up
    session.run(None, {input_name: input_data})
    
    # Benchmark
    print(f"🔥 Running {num_iterations} iterations for benchmarking...")
    
    start_time = time.time()
    for _ in range(num_iterations):
        session.run(None, {input_name: input_data})
    
    total_time = time.time() - start_time
    avg_time = (total_time / num_iterations) * 1000  # ms
    throughput = num_iterations / total_time
    
    print(f"✅ Benchmark completed")
    print(f"   Total time: {total_time:.3f} seconds")
    print(f"   Average inference time: {avg_time:.3f} ms")
    print(f"   Throughput: {throughput:.2f} inferences/second")
    
    return avg_time

def print_summary(trt_time, onnx_time):
    """Print performance summary"""
    print("\n" + "=" * 70)
    print("Performance Summary")
    print("=" * 70)
    
    if trt_time:
        print(f"TensorRT average inference time: {trt_time:.3f} ms")
    
    if onnx_time:
        print(f"ONNX Runtime average inference time: {onnx_time:.3f} ms")
    
    if trt_time and onnx_time:
        speedup = onnx_time / trt_time
        print(f"\n🚀 TensorRT is {speedup:.2f}x faster than ONNX Runtime!")
    
    print("\n" + "=" * 70)
    print("✅ Quick Start Example Completed Successfully!")
    print("=" * 70)
    print("\nNext Steps:")
    print("  1. Try with your own ONNX models")
    print("  2. Explore TensorRT samples: samples/python/")
    print("  3. Check out demos: demo/BERT/, demo/Diffusion/")
    print("  4. Read the developer guide: https://docs.nvidia.com/deeplearning/tensorrt/")
    print("\nFor more information, see: TENSORRT_SETUP_GUIDE.md")

def main():
    """Main function"""
    print("\n" + "=" * 70)
    print("TensorRT ONNX Quick Start Example")
    print("=" * 70)
    print("\nThis example demonstrates:")
    print("  1. Creating a simple ONNX model")
    print("  2. Converting it to TensorRT engine")
    print("  3. Running inference with TensorRT")
    print("  4. Comparing performance with ONNX Runtime")
    
    # File paths
    onnx_file = "simple_model.onnx"
    engine_file = "simple_model.engine"
    
    # Step 1: Create ONNX model
    if not create_sample_onnx_model(onnx_file):
        print("\n❌ Failed to create ONNX model")
        return 1
    
    # Step 2: Build TensorRT engine
    if not build_tensorrt_engine(onnx_file, engine_file):
        print("\n❌ Failed to build TensorRT engine")
        return 1
    
    # Step 3: Run inference with TensorRT
    trt_time = run_inference_with_tensorrt(engine_file, num_iterations=100)
    
    # Step 4: Run inference with ONNX Runtime (optional)
    onnx_time = run_inference_with_onnx(onnx_file, num_iterations=100)
    
    # Print summary
    print_summary(trt_time, onnx_time)
    
    return 0

if __name__ == "__main__":
    import sys
    sys.exit(main())
