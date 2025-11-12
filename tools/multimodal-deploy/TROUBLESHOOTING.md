# Troubleshooting Guide

This guide covers common issues and solutions when deploying multi-modal models with TensorRT.

## Table of Contents

- [Environment Issues](#environment-issues)
- [ONNX Export Issues](#onnx-export-issues)
- [TensorRT Build Issues](#tensorrt-build-issues)
- [Triton Server Issues](#triton-server-issues)
- [Performance Issues](#performance-issues)
- [Docker Issues](#docker-issues)

## Environment Issues

### CUDA Not Available

**Symptoms:**
```
RuntimeError: CUDA is not available
```

**Solutions:**
1. Check NVIDIA driver installation:
   ```bash
   nvidia-smi
   ```

2. Verify CUDA installation:
   ```bash
   nvcc --version
   ```

3. Check PyTorch CUDA support:
   ```python
   import torch
   print(torch.cuda.is_available())
   print(torch.version.cuda)
   ```

4. Reinstall PyTorch with CUDA support:
   ```bash
   pip install torch --index-url https://download.pytorch.org/whl/cu121
   ```

### TensorRT Not Found

**Symptoms:**
```
ModuleNotFoundError: No module named 'tensorrt'
```

**Solutions:**
1. Install TensorRT Python package:
   ```bash
   pip install tensorrt>=10.0.0
   ```

2. For system-wide TensorRT installation, set environment variables:
   ```bash
   export LD_LIBRARY_PATH=/usr/local/tensorrt/lib:$LD_LIBRARY_PATH
   export PYTHONPATH=/usr/local/tensorrt/python:$PYTHONPATH
   ```

3. Verify installation:
   ```python
   import tensorrt as trt
   print(trt.__version__)
   ```

## ONNX Export Issues

### Unsupported Operators

**Symptoms:**
```
RuntimeError: ONNX export failed: Unsupported operator: OneHot
```

**Solutions:**
1. Use ONNX simplifier to optimize the graph:
   ```bash
   pip install onnx-simplifier
   python -m onnxsim model.onnx model_simplified.onnx
   ```

2. Update to a higher ONNX opset version:
   ```bash
   trt-multimodal-deploy --opset-version 17 ...
   ```

3. Use custom operator implementations:
   - Check if the operator is supported in newer TensorRT versions
   - Implement custom plugins for unsupported operators

### Dynamic Shape Issues

**Symptoms:**
```
RuntimeError: Dimension mismatch in dynamic axes
```

**Solutions:**
1. Explicitly define dynamic axes in configuration:
   ```yaml
   onnx:
     dynamic_axes:
       input_ids:
         0: batch
         1: sequence
   ```

2. Use fixed shapes for problematic dimensions:
   ```python
   # Instead of dynamic sequence length
   dummy_input = torch.zeros(1, 512)  # Fixed length
   ```

3. Verify ONNX model with shape inference:
   ```python
   import onnx
   from onnx import shape_inference
   
   model = onnx.load("model.onnx")
   inferred = shape_inference.infer_shapes(model)
   onnx.save(inferred, "model_inferred.onnx")
   ```

### Model Too Large

**Symptoms:**
```
MemoryError: Unable to allocate memory for ONNX export
```

**Solutions:**
1. Export model in parts (for multi-component models)
2. Use external data format:
   ```python
   torch.onnx.export(
       model, dummy_input, "model.onnx",
       export_params=True,
       do_constant_folding=True,
       use_external_data_format=True
   )
   ```

3. Reduce precision during export:
   ```python
   model = model.half()  # Convert to FP16
   ```

## TensorRT Build Issues

### Operator Not Supported

**Symptoms:**
```
[TensorRT] ERROR: Unsupported ONNX operator: IsNan
```

**Solutions:**
1. Check operator support:
   ```bash
   trt-multimodal-deploy --onnx-path model.onnx --verbose
   ```

2. Use Polygraphy to analyze:
   ```bash
   polygraphy inspect model model.onnx --show layers
   ```

3. Replace unsupported operators:
   - Modify ONNX graph using onnx-graphsurgeon
   - Use equivalent supported operators

4. Update TensorRT to latest version:
   ```bash
   pip install --upgrade tensorrt
   ```

### Out of Memory During Build

**Symptoms:**
```
[TensorRT] ERROR: CUDA out of memory
```

**Solutions:**
1. Reduce workspace size:
   ```bash
   trt-multimodal-deploy --workspace-size 2 ...  # Reduce from 4GB to 2GB
   ```

2. Build on a GPU with more memory

3. Use builder optimization level:
   ```python
   config.builder_optimization_level = 3  # Lower level = less memory
   ```

4. Disable timing cache:
   ```bash
   trt-multimodal-deploy --force ...
   ```

### Optimization Profile Errors

**Symptoms:**
```
[TensorRT] ERROR: Profile min/max values are invalid
```

**Solutions:**
1. Verify profile shapes are valid:
   - min_shape ≤ opt_shape ≤ max_shape
   - All dimensions must be positive

2. Check configuration:
   ```yaml
   optimization_profiles:
     - name: "default"
       inputs:
         input_ids:
           min_shape: [1, 128]
           opt_shape: [1, 512]
           max_shape: [4, 2048]
   ```

3. Use auto-profile generation:
   ```bash
   trt-multimodal-deploy --auto-profiles ...
   ```

## Triton Server Issues

### Model Failed to Load

**Symptoms:**
```
[Triton] ERROR: failed to load model 'model_name'
```

**Solutions:**
1. Validate model repository structure:
   ```
   model_repository/
   └── model_name/
       ├── config.pbtxt
       └── 1/
           └── model.plan
   ```

2. Check config.pbtxt syntax:
   ```bash
   # Validate with Triton
   tritonserver --model-repository=/path/to/repo --strict-model-config=true
   ```

3. Verify engine file:
   ```bash
   ls -lh model_repository/model_name/1/model.plan
   ```

4. Check Triton logs:
   ```bash
   docker logs trt-triton-server
   ```

### Input/Output Mismatch

**Symptoms:**
```
[Triton] ERROR: input 'input_name' has incorrect shape
```

**Solutions:**
1. Verify input/output names match engine:
   ```python
   from multimodal_deploy import TRTBuilder
   
   builder = TRTBuilder()
   info = builder.get_engine_info("model.plan")
   print(info['bindings'])
   ```

2. Update config.pbtxt with correct shapes:
   ```protobuf
   input [
     {
       name: "input_ids"
       data_type: TYPE_INT32
       dims: [ 512 ]
     }
   ]
   ```

3. Remove batch dimension from dims in config

### Dynamic Batching Not Working

**Symptoms:**
- Requests are not batched
- Low throughput

**Solutions:**
1. Enable dynamic batching in config.pbtxt:
   ```protobuf
   dynamic_batching {
     preferred_batch_size: [ 1, 2, 4, 8 ]
     max_queue_delay_microseconds: 100
   }
   ```

2. Ensure max_batch_size is set:
   ```protobuf
   max_batch_size: 16
   ```

3. Send concurrent requests to trigger batching

## Performance Issues

### Low Throughput

**Solutions:**
1. Enable dynamic batching
2. Increase instance count:
   ```protobuf
   instance_group [
     {
       count: 2
       kind: KIND_GPU
     }
   ]
   ```

3. Use FP16 precision:
   ```bash
   trt-multimodal-deploy --precision fp16 ...
   ```

4. Optimize workspace size:
   ```bash
   trt-multimodal-deploy --workspace-size 8 ...
   ```

5. Enable CUDA graphs:
   ```protobuf
   optimization {
     cuda {
       graphs: true
     }
   }
   ```

### High Latency

**Solutions:**
1. Reduce max_queue_delay:
   ```protobuf
   dynamic_batching {
     max_queue_delay_microseconds: 50
   }
   ```

2. Use smaller batch sizes
3. Optimize model architecture
4. Use INT8 quantization (with calibration)

### Memory Leaks

**Solutions:**
1. Update to latest TensorRT version
2. Properly destroy contexts:
   ```python
   context = engine.create_execution_context()
   # Use context
   del context
   ```

3. Monitor memory usage:
   ```bash
   nvidia-smi -l 1
   ```

## Docker Issues

### GPU Not Accessible in Container

**Symptoms:**
```
docker: Error response from daemon: could not select device driver
```

**Solutions:**
1. Install NVIDIA Container Toolkit:
   ```bash
   distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
   curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
   curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | \
     sudo tee /etc/apt/sources.list.d/nvidia-docker.list
   sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
   sudo systemctl restart docker
   ```

2. Use correct runtime:
   ```bash
   docker run --gpus all ...
   ```

3. Verify GPU access:
   ```bash
   docker run --gpus all nvidia/cuda:12.3.1-base-ubuntu22.04 nvidia-smi
   ```

### Container Build Fails

**Solutions:**
1. Check Docker version:
   ```bash
   docker --version  # Should be 19.03+
   ```

2. Increase Docker memory limit
3. Use BuildKit:
   ```bash
   DOCKER_BUILDKIT=1 docker build ...
   ```

4. Clear Docker cache:
   ```bash
   docker system prune -a
   ```

### Volume Permission Issues

**Symptoms:**
```
Permission denied: '/workspace/model.onnx'
```

**Solutions:**
1. Fix volume permissions:
   ```bash
   sudo chown -R $USER:$USER ./workspace
   ```

2. Run container with user:
   ```bash
   docker run --user $(id -u):$(id -g) ...
   ```

3. Use named volumes instead of bind mounts

## Getting Additional Help

If you continue to experience issues:

1. **Enable verbose logging:**
   ```bash
   trt-multimodal-deploy --verbose ...
   ```

2. **Check TensorRT documentation:**
   - [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
   - [Triton Server Documentation](https://docs.nvidia.com/deeplearning/triton-inference-server/)

3. **Search existing issues:**
   - [TensorRT GitHub Issues](https://github.com/NVIDIA/TensorRT/issues)

4. **Ask on forums:**
   - [NVIDIA Developer Forums](https://forums.developer.nvidia.com/c/ai/tensorrt/)

5. **Open a new issue:**
   - Provide full error logs
   - Include system information (GPU, CUDA version, TensorRT version)
   - Share minimal reproducible example
