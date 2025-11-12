# Troubleshooting Guide

This guide covers common issues and solutions for the TensorRT Multi-Modal Deployment Tool.

## Table of Contents

1. [Environment Issues](#environment-issues)
2. [ONNX Export Issues](#onnx-export-issues)
3. [TensorRT Conversion Issues](#tensorrt-conversion-issues)
4. [Triton Server Issues](#triton-server-issues)
5. [Performance Issues](#performance-issues)
6. [Docker Issues](#docker-issues)

---

## Environment Issues

### CUDA Not Available

**Symptom:**
```
CUDA is not available. GPU acceleration will not work.
```

**Solutions:**

1. **Check NVIDIA driver installation:**
   ```bash
   nvidia-smi
   ```
   If this fails, install/update NVIDIA drivers.

2. **Verify CUDA installation:**
   ```bash
   nvcc --version
   ```

3. **Check Docker GPU access:**
   ```bash
   docker run --rm --gpus all nvidia/cuda:12.0.0-base-ubuntu22.04 nvidia-smi
   ```

### TensorRT Not Found

**Symptom:**
```
TensorRT is not available. Please install TensorRT.
```

**Solutions:**

1. **Install TensorRT via pip:**
   ```bash
   pip install tensorrt
   ```

2. **Or use TensorRT container:**
   ```bash
   docker pull nvcr.io/nvidia/tensorrt:24.12-py3
   ```

3. **Verify installation:**
   ```python
   import tensorrt
   print(tensorrt.__version__)
   ```

---

## ONNX Export Issues

### Unsupported ONNX Operators

**Symptom:**
```
Found unsupported operators: OneHot, IsNan, NonZero
```

**Solutions:**

1. **Try different opset version:**
   ```yaml
   conversion:
     opset_version: 16  # Try 13, 14, 15, 16, 17
   ```

2. **Use ONNX simplifier:**
   ```bash
   pip install onnx-simplifier
   ```
   The tool automatically uses it if available.

3. **Check TensorRT operator support:**
   - [TensorRT Operator Support Matrix](https://docs.nvidia.com/deeplearning/tensorrt/support-matrix/index.html)

### PyTorch Export Fails

**Symptom:**
```
PyTorch export requires model-specific implementation
```

**Solutions:**

1. **Use pre-exported ONNX models** if available from HuggingFace.

2. **Implement custom export script:**
   ```python
   import torch
   
   model = load_your_model()
   dummy_input = create_dummy_input()
   
   torch.onnx.export(
       model,
       dummy_input,
       "model.onnx",
       opset_version=17,
       input_names=['input'],
       output_names=['output'],
       dynamic_axes={'input': {0: 'batch'}, 'output': {0: 'batch'}}
   )
   ```

3. **Check model compatibility:**
   - Some models require specific export procedures
   - Refer to model documentation

### Dynamic Axes Configuration

**Symptom:**
```
Shape mismatch during ONNX export
```

**Solutions:**

1. **Specify dynamic axes correctly:**
   ```yaml
   conversion:
     dynamic_axes:
       input: [0, 2, 3]  # batch, height, width
       output: [0, 2, 3]
   ```

2. **Use fixed shapes for testing:**
   ```yaml
   conversion:
     dynamic_axes: {}  # Disable dynamic shapes
   ```

---

## TensorRT Conversion Issues

### Out of Memory During Build

**Symptom:**
```
CUDA out of memory
TensorRT engine build failed
```

**Solutions:**

1. **Reduce workspace size:**
   ```yaml
   tensorrt:
     max_workspace_size: 4294967296  # 4GB instead of 8GB
   ```

2. **Use smaller optimization profiles:**
   ```yaml
   tensorrt:
     profiles:
       - name: "default"
         max_shapes:
           input: [1, 3, 512, 512]  # Reduce from 2048x2048
   ```

3. **Enable INT8 quantization:**
   ```bash
   trt-multimodal-deploy --model flux --quantization int8
   ```

4. **Close other GPU applications:**
   ```bash
   nvidia-smi  # Check GPU memory usage
   ```

### Unsupported Layer Type

**Symptom:**
```
Unsupported ONNX operator: CustomOp
```

**Solutions:**

1. **Update TensorRT to latest version:**
   ```bash
   pip install --upgrade tensorrt
   ```

2. **Use TensorRT plugins:**
   - Check if plugin exists for the operator
   - Implement custom plugin if needed

3. **Simplify model:**
   - Remove unsupported operations
   - Use alternative implementations

### Dynamic Shape Errors

**Symptom:**
```
Shape mismatch during inference
Profile min/opt/max shapes are invalid
```

**Solutions:**

1. **Verify profile configuration:**
   ```yaml
   tensorrt:
     profiles:
       - name: "default"
         min_shapes:
           input: [1, 3, 224, 224]
         opt_shapes:
           input: [4, 3, 512, 512]
         max_shapes:
           input: [8, 3, 1024, 1024]
   ```
   Ensure: `min <= opt <= max` for all dimensions

2. **Use `--auto-profiles` flag:**
   ```bash
   trt-multimodal-deploy --model flux --auto-profiles
   ```

3. **Test with fixed shapes first:**
   ```yaml
   tensorrt:
     profiles:
       - name: "fixed"
         min_shapes:
           input: [1, 3, 512, 512]
         opt_shapes:
           input: [1, 3, 512, 512]
         max_shapes:
           input: [1, 3, 512, 512]
   ```

### Build Timeout

**Symptom:**
```
TensorRT engine build timed out after 1 hour
```

**Solutions:**

1. **Reduce optimization level:**
   ```yaml
   tensorrt:
     builder_optimization_level: 3  # Default is 5
   ```

2. **Reduce timing iterations:**
   ```yaml
   tensorrt:
     avg_timing_iterations: 2  # Default is 4
   ```

3. **Use FP32 instead of FP16 for faster build:**
   ```bash
   trt-multimodal-deploy --model flux --precision fp32
   ```

---

## Triton Server Issues

### Model Not Loading

**Symptom:**
```
Model flux is not ready
Failed to load model
```

**Solutions:**

1. **Check model repository structure:**
   ```
   triton_model_repository/
   └── flux/
       ├── config.pbtxt
       └── 1/
           └── model.plan
   ```

2. **Validate config.pbtxt:**
   ```bash
   cat triton_model_repository/flux/config.pbtxt
   ```

3. **Check Triton logs:**
   ```bash
   docker-compose logs triton
   ```

4. **Verify engine file:**
   ```bash
   ls -lh triton_model_repository/flux/1/model.plan
   ```

### Connection Refused

**Symptom:**
```
Failed to connect to Triton Server
Connection refused on localhost:8000
```

**Solutions:**

1. **Check if Triton is running:**
   ```bash
   docker ps | grep triton
   ```

2. **Verify port mapping:**
   ```bash
   docker-compose ps
   ```

3. **Check firewall settings:**
   ```bash
   sudo ufw status
   sudo ufw allow 8000/tcp
   ```

4. **Use correct URL:**
   ```python
   # Inside Docker network
   triton_url = "triton:8000"
   
   # From host
   triton_url = "localhost:8000"
   ```

### Input/Output Shape Mismatch

**Symptom:**
```
Invalid input shape
Expected shape [1, 3, 512, 512], got [1, 3, 224, 224]
```

**Solutions:**

1. **Check model metadata:**
   ```bash
   curl localhost:8000/v2/models/flux/config
   ```

2. **Verify input shapes in config.pbtxt:**
   ```
   input [
     {
       name: "input"
       dims: [ 3, -1, -1 ]  # -1 for dynamic dimensions
     }
   ]
   ```

3. **Use correct input shape in client:**
   ```python
   input_data = np.random.randn(1, 3, 512, 512).astype(np.float32)
   ```

---

## Performance Issues

### Slow Inference

**Symptom:**
- Inference takes longer than expected
- Low throughput

**Solutions:**

1. **Enable FP16 precision:**
   ```bash
   trt-multimodal-deploy --model flux --precision fp16
   ```

2. **Enable CUDA graphs:**
   ```yaml
   triton:
     optimization:
       cuda:
         graphs: true
   ```

3. **Configure dynamic batching:**
   ```yaml
   triton:
     dynamic_batching:
       preferred_batch_size: [1, 2, 4, 8]
       max_queue_delay_microseconds: 100
   ```

4. **Increase instance count:**
   ```yaml
   triton:
     instance_group:
       - count: 2  # Multiple instances
         kind: "KIND_GPU"
   ```

5. **Profile with trtexec:**
   ```bash
   trtexec --loadEngine=model.engine --verbose
   ```

### High Memory Usage

**Symptom:**
- GPU memory exhausted
- OOM errors during inference

**Solutions:**

1. **Reduce batch size:**
   ```yaml
   triton:
     max_batch_size: 1  # Reduce from 4 or 8
   ```

2. **Reduce workspace size:**
   ```yaml
   tensorrt:
     max_workspace_size: 2147483648  # 2GB
   ```

3. **Use INT8 quantization:**
   ```bash
   trt-multimodal-deploy --model flux --quantization int8
   ```

4. **Monitor GPU memory:**
   ```bash
   watch -n 1 nvidia-smi
   ```

---

## Docker Issues

### NVIDIA Docker Not Working

**Symptom:**
```
docker: Error response from daemon: could not select device driver "" with capabilities: [[gpu]]
```

**Solutions:**

1. **Install NVIDIA Container Toolkit:**
   ```bash
   distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
   curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
   curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | \
     sudo tee /etc/apt/sources.list.d/nvidia-docker.list
   sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
   sudo systemctl restart docker
   ```

2. **Verify installation:**
   ```bash
   docker run --rm --gpus all nvidia/cuda:12.0.0-base-ubuntu22.04 nvidia-smi
   ```

### Docker Build Fails

**Symptom:**
```
ERROR: failed to solve: process "/bin/sh -c ..." did not complete successfully
```

**Solutions:**

1. **Check Docker logs:**
   ```bash
   docker-compose logs --tail=100
   ```

2. **Build with no cache:**
   ```bash
   docker-compose build --no-cache
   ```

3. **Increase Docker memory:**
   - Docker Desktop: Settings → Resources → Memory (increase to 8GB+)

4. **Check disk space:**
   ```bash
   df -h
   docker system df
   docker system prune -a  # Clean up
   ```

### Container Exits Immediately

**Symptom:**
```
Container exits with code 1 or 137
```

**Solutions:**

1. **Check container logs:**
   ```bash
   docker logs trt-multimodal-triton
   ```

2. **Run interactively:**
   ```bash
   docker run -it --rm --gpus all trt-multimodal:latest bash
   ```

3. **Check for OOM (exit code 137):**
   ```bash
   dmesg | grep -i "out of memory"
   ```

---

## Getting Help

If you're still experiencing issues:

1. **Enable verbose logging:**
   ```bash
   trt-multimodal-deploy --model flux --verbose
   ```

2. **Check environment:**
   ```bash
   trt-multimodal-deploy --check-env
   ```

3. **Collect diagnostic information:**
   ```bash
   nvidia-smi
   docker --version
   python --version
   pip list | grep -E "tensorrt|triton|onnx"
   ```

4. **Report issues:**
   - GitHub Issues: https://github.com/NVIDIA/TensorRT/issues
   - Include: error messages, logs, environment info, config files

5. **Community resources:**
   - NVIDIA Developer Forums: https://forums.developer.nvidia.com/c/ai/tensorrt/
   - TensorRT Documentation: https://docs.nvidia.com/deeplearning/tensorrt/
