# Troubleshooting Guide

This guide covers common issues and solutions when using the TensorRT Multi-Modal Model Deployment Tool.

## Table of Contents

1. [Environment Issues](#environment-issues)
2. [ONNX Conversion Issues](#onnx-conversion-issues)
3. [TensorRT Build Issues](#tensorrt-build-issues)
4. [Triton Deployment Issues](#triton-deployment-issues)
5. [Performance Issues](#performance-issues)
6. [Docker Issues](#docker-issues)

---

## Environment Issues

### Issue: CUDA not detected

**Symptoms:**
```
WARNING: CUDA not detected. GPU acceleration may not be available.
```

**Solutions:**
1. Verify NVIDIA driver installation:
   ```bash
   nvidia-smi
   ```

2. Check NVIDIA Container Toolkit (for Docker):
   ```bash
   docker run --rm --gpus all nvidia/cuda:12.9.0-base-ubuntu22.04 nvidia-smi
   ```

3. Install NVIDIA Container Toolkit:
   ```bash
   distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
   curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
   curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | \
     sudo tee /etc/apt/sources.list.d/nvidia-docker.list
   sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
   sudo systemctl restart docker
   ```

### Issue: TensorRT not found

**Symptoms:**
```
ERROR: TensorRT not found. Please install TensorRT.
```

**Solutions:**
1. For Docker: Use the provided Dockerfile which includes TensorRT
2. For native installation:
   ```bash
   pip install tensorrt
   ```
   Or download from [NVIDIA Developer Zone](https://developer.nvidia.com/tensorrt)

### Issue: trtexec not found

**Symptoms:**
```
ERROR: trtexec not found. Please ensure TensorRT is properly installed.
```

**Solutions:**
1. Add TensorRT bin directory to PATH:
   ```bash
   export PATH=$PATH:/path/to/TensorRT/bin
   ```

2. For Docker: Already included in the image

---

## ONNX Conversion Issues

### Issue: Unsupported ONNX operators

**Symptoms:**
```
ERROR: Found unsupported operators: OneHot, IsNan
```

**Solutions:**
1. Update ONNX opset version in config:
   ```yaml
   conversion:
     onnx:
       opset_version: 17  # Try higher version
   ```

2. Use model-specific export scripts that handle operator compatibility

3. Replace unsupported operators with TensorRT-compatible alternatives

4. Use Polygraphy to analyze and modify the ONNX graph:
   ```bash
   polygraphy inspect model model.onnx --show layers
   ```

### Issue: Dynamic axes configuration error

**Symptoms:**
```
ERROR: Dynamic axes not properly configured
```

**Solutions:**
1. Explicitly define dynamic axes in config:
   ```yaml
   conversion:
     onnx:
       dynamic_axes:
         input_ids: {0: 'batch', 1: 'sequence'}
         attention_mask: {0: 'batch', 1: 'sequence'}
   ```

2. Use `--auto-profiles` flag to auto-detect shapes

### Issue: Model export fails

**Symptoms:**
```
ERROR: Failed to export model to ONNX
```

**Solutions:**
1. Ensure model is in evaluation mode (PyTorch):
   ```python
   model.eval()
   ```

2. Provide example inputs with correct shapes

3. Check for custom operators that need registration

4. Use `torch.onnx.export` with `opset_version=17` or higher

---

## TensorRT Build Issues

### Issue: Engine build fails with shape errors

**Symptoms:**
```
ERROR: [TensorRT] INVALID_ARGUMENT: Cannot infer shapes with dynamic dimensions
```

**Solutions:**
1. Define shape profiles in config:
   ```yaml
   conversion:
     tensorrt:
       min_shapes:
         input: [1, 1, 224, 224]
       opt_shapes:
         input: [4, 3, 224, 224]
       max_shapes:
         input: [16, 3, 224, 224]
   ```

2. Use `--auto-profiles` to auto-detect shapes

3. Verify ONNX model has correct dynamic dimensions:
   ```bash
   polygraphy inspect model model.onnx --show layers
   ```

### Issue: Out of memory during engine build

**Symptoms:**
```
ERROR: CUDA out of memory
```

**Solutions:**
1. Increase workspace size:
   ```bash
   trt-multimodal-deploy --model <model> --workspace-size 8192
   ```

2. Enable FP16 to reduce memory:
   ```bash
   trt-multimodal-deploy --model <model> --fp16
   ```

3. Build on a GPU with more memory

4. Reduce max batch size in config

### Issue: Unsupported layer type

**Symptoms:**
```
ERROR: [TensorRT] Unsupported layer type: <LayerType>
```

**Solutions:**
1. Update to latest TensorRT version

2. Use TensorRT plugins for custom layers

3. Simplify the ONNX graph using Polygraphy:
   ```bash
   polygraphy surgeon sanitize model.onnx --fold-constants -o model_folded.onnx
   ```

4. Check TensorRT operator support matrix

---

## Triton Deployment Issues

### Issue: Model fails to load in Triton

**Symptoms:**
```
ERROR: Model failed to load: Invalid model configuration
```

**Solutions:**
1. Verify config.pbtxt syntax:
   ```bash
   cat /models/<model_name>/config.pbtxt
   ```

2. Check input/output names match engine:
   ```bash
   trtexec --loadEngine=model.engine --dumpLayerInfo
   ```

3. Validate model repository structure:
   ```
   /models/
   └── model_name/
       ├── config.pbtxt
       └── 1/
           └── model.plan
   ```

4. Check Triton logs:
   ```bash
   docker logs trt-multimodal-triton
   ```

### Issue: Inference request fails

**Symptoms:**
```
ERROR: Inference failed with status 400
```

**Solutions:**
1. Verify input shapes match model configuration

2. Check data types (FP32 vs FP16 vs INT32)

3. Ensure batch size is within max_batch_size

4. Use the example client to test:
   ```bash
   python examples/client_example.py --model <model_name>
   ```

### Issue: Triton server not ready

**Symptoms:**
```
ERROR: Triton server is not ready
```

**Solutions:**
1. Wait for server startup (can take 1-2 minutes)

2. Check server health:
   ```bash
   curl http://localhost:8000/v2/health/ready
   ```

3. Verify model repository path:
   ```bash
   docker exec trt-multimodal-triton ls -la /models
   ```

4. Check for model loading errors in logs

---

## Performance Issues

### Issue: Slow inference

**Solutions:**
1. Enable FP16 precision:
   ```bash
   trt-multimodal-deploy --model <model> --fp16
   ```

2. Enable CUDA graphs in Triton config:
   ```yaml
   optimization:
     cuda:
       graphs: true
   ```

3. Increase instance count for higher throughput:
   ```yaml
   triton:
     instance_count: 2
   ```

4. Use dynamic batching (enabled by default)

5. Profile with Nsight Systems:
   ```bash
   nsys profile -o profile.qdrep tritonserver --model-repository=/models
   ```

### Issue: High memory usage

**Solutions:**
1. Enable INT8 quantization:
   ```bash
   trt-multimodal-deploy --model <model> --int8 --calibration-data ./calib
   ```

2. Reduce max batch size

3. Reduce instance count

4. Use model parallelism for large models

---

## Docker Issues

### Issue: Docker build fails

**Symptoms:**
```
ERROR: failed to solve: process "/bin/sh -c ..." did not complete successfully
```

**Solutions:**
1. Check Docker version (>= 19.03 required):
   ```bash
   docker --version
   ```

2. Increase Docker memory limit (Settings → Resources)

3. Clean Docker cache:
   ```bash
   docker system prune -a
   ```

4. Build with verbose output:
   ```bash
   docker build --progress=plain -t trt-multimodal:latest .
   ```

### Issue: Container fails to start

**Symptoms:**
```
ERROR: could not select device driver "" with capabilities: [[gpu]]
```

**Solutions:**
1. Install NVIDIA Container Toolkit (see Environment Issues)

2. Verify GPU access:
   ```bash
   docker run --rm --gpus all nvidia/cuda:12.9.0-base-ubuntu22.04 nvidia-smi
   ```

3. Check Docker daemon configuration:
   ```bash
   cat /etc/docker/daemon.json
   ```
   Should include:
   ```json
   {
     "runtimes": {
       "nvidia": {
         "path": "nvidia-container-runtime",
         "runtimeArgs": []
       }
     }
   }
   ```

### Issue: Volume mount permission denied

**Symptoms:**
```
ERROR: Permission denied: '/models'
```

**Solutions:**
1. Fix directory permissions:
   ```bash
   sudo chown -R $USER:$USER ./models
   chmod -R 755 ./models
   ```

2. Run container with user ID:
   ```bash
   docker run --user $(id -u):$(id -g) ...
   ```

---

## Getting Help

If you encounter issues not covered in this guide:

1. **Check logs**: Enable verbose/debug logging:
   ```bash
   trt-multimodal-deploy --model <model> --debug
   ```

2. **GitHub Issues**: [TensorRT Issues](https://github.com/NVIDIA/TensorRT/issues)

3. **Forums**: [TensorRT Discussion Forums](https://devtalk.nvidia.com/default/board/304/tensorrt/)

4. **Documentation**:
   - [TensorRT Documentation](https://docs.nvidia.com/deeplearning/tensorrt/)
   - [Triton Documentation](https://github.com/triton-inference-server/server)

5. **Email**: tensorrt@nvidia.com

---

## Reporting Bugs

When reporting issues, please include:

1. **Environment**:
   - OS and version
   - CUDA version (`nvidia-smi`)
   - TensorRT version
   - Docker version (if applicable)
   - GPU model

2. **Command used**:
   ```bash
   trt-multimodal-deploy --model <model> --verbose
   ```

3. **Full error message and stack trace**

4. **Model information**:
   - Model name/ID
   - Framework (PyTorch, TensorFlow, etc.)
   - Model size

5. **Logs**:
   - Tool output with `--debug` flag
   - Triton server logs (if applicable)
   - Docker logs (if applicable)

---

**Last Updated**: 2024-11-12
