# TensorRT ONNX Quick Start Example

This example demonstrates how to use TensorRT with ONNX models, including model conversion, engine building, and inference.

## Overview

This quick start example shows:
1. **Creating an ONNX model** - A simple model for demonstration
2. **Building a TensorRT engine** - Converting ONNX to optimized TensorRT format
3. **Running inference** - Using the TensorRT engine for fast inference
4. **Performance comparison** - Comparing TensorRT vs ONNX Runtime

## Prerequisites

### Required Packages
```bash
pip install tensorrt onnx numpy pycuda
```

### Optional Packages (for comparison)
```bash
pip install onnxruntime
```

### Hardware Requirements
- NVIDIA GPU with compute capability SM 7.5 or higher
- CUDA 12.9 or 13.0
- Latest NVIDIA drivers

## Quick Start

### 1. Run the Example
```bash
python3 quickstart_onnx.py
```

### 2. Expected Output
The script will:
- Create a simple ONNX model (`simple_model.onnx`)
- Build a TensorRT engine (`simple_model.engine`)
- Run inference and benchmark performance
- Compare with ONNX Runtime (if installed)

### 3. Example Output
```
======================================================================
  TensorRT ONNX Quick Start Example
======================================================================

Step 1: Creating Sample ONNX Model
✅ ONNX model created and validated
✅ Model saved to: simple_model.onnx

Step 2: Building TensorRT Engine
✅ ONNX model parsed successfully
✅ FP16 mode enabled
✅ Engine built successfully in 12.34 seconds
✅ Engine saved to: simple_model.engine

Step 3: Running Inference with TensorRT
✅ Engine loaded successfully
✅ Benchmark completed
   Average inference time: 0.523 ms
   Throughput: 1912.05 inferences/second

Step 4: Running Inference with ONNX Runtime
✅ Benchmark completed
   Average inference time: 2.145 ms
   Throughput: 466.20 inferences/second

Performance Summary
🚀 TensorRT is 4.10x faster than ONNX Runtime!
✅ Quick Start Example Completed Successfully!
```

## Understanding the Code

### Creating an ONNX Model
```python
def create_sample_onnx_model(filename="simple_model.onnx"):
    # Creates a simple model: Y = (X * 2) + 1
    # Input shape: [1, 3, 224, 224]
    # Output shape: [1, 3, 224, 224]
```

### Building TensorRT Engine
```python
def build_tensorrt_engine(onnx_file, engine_file, use_fp16=True):
    # 1. Create TensorRT builder
    # 2. Parse ONNX model
    # 3. Configure optimization (FP16, workspace size)
    # 4. Build and serialize engine
```

### Running Inference
```python
def run_inference_with_tensorrt(engine_file, num_iterations=100):
    # 1. Load engine
    # 2. Create execution context
    # 3. Allocate GPU memory
    # 4. Run inference
    # 5. Benchmark performance
```

## Using Your Own ONNX Models

### Step 1: Prepare Your ONNX Model
```python
# Export from PyTorch
import torch
model = YourModel()
dummy_input = torch.randn(1, 3, 224, 224)
torch.onnx.export(model, dummy_input, "your_model.onnx")

# Or export from TensorFlow
import tf2onnx
# ... (see tf2onnx documentation)
```

### Step 2: Build TensorRT Engine
```python
import tensorrt as trt

# Create logger and builder
logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)

# Create network with explicit batch
network = builder.create_network(
    1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
)

# Parse your ONNX model
parser = trt.OnnxParser(network, logger)
with open("your_model.onnx", 'rb') as model:
    parser.parse(model.read())

# Build engine
config = builder.create_builder_config()
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1GB

# Enable FP16 for faster inference
if builder.platform_has_fast_fp16:
    config.set_flag(trt.BuilderFlag.FP16)

# Build and save
engine = builder.build_serialized_network(network, config)
with open("your_model.engine", 'wb') as f:
    f.write(engine)
```

### Step 3: Run Inference
```python
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import numpy as np

# Load engine
with open("your_model.engine", 'rb') as f:
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(f.read())

# Create context
context = engine.create_execution_context()

# Prepare input/output
input_data = np.random.randn(1, 3, 224, 224).astype(np.float32)
output_data = np.empty((1, 1000), dtype=np.float32)  # Adjust shape

# Allocate GPU memory
d_input = cuda.mem_alloc(input_data.nbytes)
d_output = cuda.mem_alloc(output_data.nbytes)

# Copy input to GPU
cuda.memcpy_htod(d_input, input_data)

# Set tensor addresses
context.set_tensor_address("input", int(d_input))
context.set_tensor_address("output", int(d_output))

# Run inference
context.execute_async_v3(stream_handle=0)

# Copy output from GPU
cuda.memcpy_dtoh(output_data, d_output)

print(f"Output: {output_data}")
```

## Optimization Tips

### 1. Enable FP16 Precision
```python
if builder.platform_has_fast_fp16:
    config.set_flag(trt.BuilderFlag.FP16)
```
- **Benefit**: 2-4x faster inference on modern GPUs
- **Trade-off**: Slight accuracy loss (usually < 1%)

### 2. Enable INT8 Quantization
```python
if builder.platform_has_fast_int8:
    config.set_flag(trt.BuilderFlag.INT8)
    # Requires calibration data
```
- **Benefit**: 4-8x faster inference
- **Trade-off**: More accuracy loss, requires calibration

### 3. Optimize Workspace Size
```python
# Larger workspace = more optimization opportunities
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)  # 4GB
```

### 4. Use Dynamic Shapes (if needed)
```python
# For variable input sizes
profile = builder.create_optimization_profile()
profile.set_shape("input", min=(1,3,224,224), opt=(4,3,224,224), max=(8,3,224,224))
config.add_optimization_profile(profile)
```

### 5. Batch Multiple Inferences
```python
# Process multiple inputs together
batch_size = 8
input_data = np.random.randn(batch_size, 3, 224, 224).astype(np.float32)
```

## Troubleshooting

### Issue: "Failed to parse ONNX model"
**Solution**: Check ONNX opset version compatibility
```python
import tensorrt as trt
parser = trt.OnnxParser(network, logger)
print(f"Supported opset: {parser.get_supported_opset()}")
```

### Issue: "Out of memory during engine build"
**Solution**: Reduce workspace size
```python
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 512 << 20)  # 512MB
```

### Issue: "Unsupported ONNX operator"
**Solution**: 
1. Check [supported operators](https://github.com/onnx/onnx-tensorrt/blob/main/docs/operators.md)
2. Simplify ONNX model: `pip install onnx-simplifier`
3. Implement custom plugin (see `plugin/` directory)

### Issue: "PyCUDA not found"
**Solution**: Install PyCUDA
```bash
pip install pycuda
```

## Performance Benchmarking

### Using trtexec (Command-line Tool)
```bash
# Build engine
trtexec --onnx=model.onnx --saveEngine=model.engine --fp16

# Benchmark
trtexec --loadEngine=model.engine --iterations=1000 --avgRuns=100
```

### Using Python
```python
import time

# Warm-up
for _ in range(10):
    context.execute_async_v3(stream_handle=0)

# Benchmark
iterations = 1000
start = time.time()
for _ in range(iterations):
    context.execute_async_v3(stream_handle=0)
end = time.time()

avg_time = (end - start) / iterations * 1000  # ms
print(f"Average inference time: {avg_time:.3f} ms")
```

## Next Steps

1. **Explore More Examples**
   - BERT: `demo/BERT/`
   - Stable Diffusion: `demo/Diffusion/`
   - Object Detection: `demo/EfficientDet/`

2. **Read Documentation**
   - [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
   - [ONNX-TensorRT Documentation](https://github.com/onnx/onnx-tensorrt)
   - [Setup Guide](../../TENSORRT_SETUP_GUIDE.md)

3. **Try Advanced Features**
   - Dynamic shapes
   - INT8 quantization
   - Custom plugins
   - Multi-stream inference

4. **Optimize Your Models**
   - Profile with Nsight Systems
   - Use TensorRT's layer timing
   - Experiment with different precisions

## Additional Resources

- [TensorRT Samples](../../samples/)
- [TensorRT Python API](https://docs.nvidia.com/deeplearning/tensorrt/api/python_api/)
- [ONNX Model Zoo](https://github.com/onnx/models)
- [TensorRT Forums](https://forums.developer.nvidia.com/c/ai/tensorrt/)

## Support

For issues or questions:
- Check [GitHub Issues](https://github.com/NVIDIA/TensorRT/issues)
- Ask on [NVIDIA Forums](https://forums.developer.nvidia.com/c/ai/tensorrt/)
- Read [FAQ](../../TENSORRT_SETUP_GUIDE.md#troubleshooting)
