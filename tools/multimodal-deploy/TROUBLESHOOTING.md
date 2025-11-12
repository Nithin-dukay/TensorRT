# Troubleshooting Guide

This guide covers common issues and solutions when deploying multi-modal models with TensorRT.

## Table of Contents

1. [Installation Issues](#installation-issues)
2. [Model Download Issues](#model-download-issues)
3. [ONNX Export Issues](#onnx-export-issues)
4. [TensorRT Conversion Issues](#tensorrt-conversion-issues)
5. [Triton Deployment Issues](#triton-deployment-issues)
6. [Performance Issues](#performance-issues)
7. [GPU and Memory Issues](#gpu-and-memory-issues)

---

## Installation Issues

### Issue: Docker build fails with CUDA version mismatch

**Symptoms:**
```
ERROR: CUDA version mismatch
```

**Solution:**
```bash
# Check your NVIDIA driver version
nvidia-smi

# Use appropriate CUDA version in Dockerfile
# Edit Dockerfile and change ARG CUDA_VERSION to match your driver
docker build --build-arg CUDA_VERSION=12.9.0 -t tensorrt-multimodal-deploy .
```

### Issue: NVIDIA Container Toolkit not found

**Symptoms:**
```
docker: Error response from daemon: could not select device driver "" with capabilities: [[gpu]]
```

**Solution:**
```bash
# Install NVIDIA Container Toolkit
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | \
  sudo tee /etc/apt/sources.list.d/nvidia-docker.list

sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo systemctl restart docker
```

---

## Model Download Issues

### Issue: HuggingFace authentication required

**Symptoms:**
```
HTTPError: 401 Client Error: Unauthorized
```

**Solution:**
```bash
# Login to HuggingFace
huggingface-cli login

# Or set token as environment variable
export HF_TOKEN=your_token_here

# Run deployment with token
docker run --gpus all -e HF_TOKEN=$HF_TOKEN \
  tensorrt-multimodal-deploy:latest \
  trt-multimodal-deploy --model <model>
```

### Issue: Model download timeout

**Symptoms:**
```
TimeoutError: Download timed out
```

**Solution:**
```bash
# Increase timeout and retry
export HF_HUB_DOWNLOAD_TIMEOUT=600

# Or download model separately first
huggingface-cli download <model-id> --local-dir ./models/<model-name>

# Then skip download step
trt-multimodal-deploy --model <model> --skip-download
```

---

## ONNX Export Issues

### Issue: Unsupported operator (OneHot, IsNan, etc.)

**Symptoms:**
```
RuntimeError: ONNX export failed: Unsupported operator: OneHot
```

**Solution:**
```bash
# Use higher ONNX opset version (17 or 18)
# Edit the converter file or model profile to use opset 17+

# For custom models, export with:
torch.onnx.export(model, inputs, output_path, opset_version=17)
```

### Issue: Dynamic shape export fails

**Symptoms:**
```
RuntimeError: Exporting dynamic shapes failed
```

**Solution:**
```bash
# Explicitly specify dynamic axes in converter
dynamic_axes = {
    'input_ids': {0: 'batch', 1: 'sequence'},
    'output': {0: 'batch', 1: 'sequence'}
}

# Or use static shapes for problematic dimensions
# Edit model profile to use fixed shapes
```

### Issue: Model has unsupported architecture

**Symptoms:**
```
NotImplementedError: Model architecture not supported
```

**Solution:**
```bash
# Create custom converter for your model
# 1. Copy converters/generic_converter.py
# 2. Modify for your model architecture
# 3. Create corresponding model profile

# Or export manually:
python -c "
import torch
from transformers import AutoModel

model = AutoModel.from_pretrained('your-model')
dummy_input = torch.randint(0, 1000, (1, 128))
torch.onnx.export(model, dummy_input, 'model.onnx', opset_version=17)
"

# Then use with --skip-onnx
trt-multimodal-deploy --model <model> --skip-onnx
```

---

## TensorRT Conversion Issues

### Issue: Out of memory during engine build

**Symptoms:**
```
[TensorRT] ERROR: CUDA out of memory
```

**Solution:**
```bash
# Increase workspace size
trt-multimodal-deploy --model <model> --workspace 8192

# Use FP16 to reduce memory
trt-multimodal-deploy --model <model> --fp16 --workspace 8192

# Or build with smaller batch size
trt-multimodal-deploy --model <model> --max-batch-size 1
```

### Issue: Unsupported layer or operator

**Symptoms:**
```
[TensorRT] ERROR: UnsupportedNode: Assertion failed: node.op() == "Constant"
```

**Solution:**
```bash
# Simplify ONNX model first
pip install onnx-simplifier
python -m onnxsim model.onnx model_simplified.onnx

# Use Polygraphy to debug
polygraphy surgeon sanitize model.onnx --output model_sanitized.onnx

# Then convert the simplified model
trtexec --onnx=model_simplified.onnx --saveEngine=model.plan
```

### Issue: Dynamic shape profile errors

**Symptoms:**
```
[TensorRT] ERROR: Profile 0: min, opt, and max shapes must be specified
```

**Solution:**
```bash
# Explicitly specify all shape profiles
trt-multimodal-deploy --model <model> \
  --min-shapes "input:1x3x224x224" \
  --opt-shapes "input:4x3x224x224" \
  --max-shapes "input:8x3x224x224"

# For multiple inputs, separate with commas
trt-multimodal-deploy --model <model> \
  --min-shapes "input_ids:1x1,pixel_values:1x3x224x224" \
  --opt-shapes "input_ids:1x512,pixel_values:1x3x448x448" \
  --max-shapes "input_ids:1x2048,pixel_values:1x3x448x448"
```

### Issue: INT8 calibration fails

**Symptoms:**
```
[TensorRT] ERROR: Calibration failed
```

**Solution:**
```bash
# Generate calibration cache first
# Use TensorRT's calibration tools or create custom calibrator

# For now, use FP16 instead
trt-multimodal-deploy --model <model> --fp16

# Or use PTQ (Post-Training Quantization) tools
# See: tools/pytorch-quantization/
```

---

## Triton Deployment Issues

### Issue: Triton server fails to load model

**Symptoms:**
```
E1112 10:00:00.000000 1 model_repository_manager.cc:1234] failed to load 'model_name'
```

**Solution:**
```bash
# Check model repository structure
ls -R triton_model_repository/

# Should be:
# triton_model_repository/
#   model_name/
#     config.pbtxt
#     1/
#       model.plan

# Verify config.pbtxt is valid
cat triton_model_repository/model_name/config.pbtxt

# Check Triton logs
docker logs triton-inference-server
```

### Issue: Input/output tensor mismatch

**Symptoms:**
```
Invalid argument: unexpected number of inputs
```

**Solution:**
```bash
# Inspect TensorRT engine to verify inputs/outputs
polygraphy inspect model model.plan

# Update config.pbtxt to match engine specifications
# Regenerate config:
python triton_config_generator.py \
  --model-name <model> \
  --engine model.plan \
  --output config.pbtxt
```

### Issue: Triton server port conflicts

**Symptoms:**
```
Error: bind: address already in use
```

**Solution:**
```bash
# Check what's using the ports
sudo lsof -i :8000
sudo lsof -i :8001

# Kill conflicting processes or use different ports
docker run --gpus all -p 8010:8000 -p 8011:8001 -p 8012:8002 \
  nvcr.io/nvidia/tritonserver:24.07-py3 \
  tritonserver --model-repository=/models
```

---

## Performance Issues

### Issue: Inference is slower than expected

**Symptoms:**
- High latency
- Low throughput

**Solution:**
```bash
# 1. Enable CUDA graphs
trt-multimodal-deploy --model <model> --fp16

# 2. Increase batch size
trt-multimodal-deploy --model <model> --max-batch-size 16

# 3. Use multiple instances
trt-multimodal-deploy --model <model> --instance-count 2

# 4. Profile the model
trtexec --loadEngine=model.plan --warmUp=1000 --iterations=1000

# 5. Check GPU utilization
nvidia-smi dmon -s u
```

### Issue: Dynamic batching not working

**Symptoms:**
- Batch size always 1
- Low GPU utilization

**Solution:**
```bash
# Edit config.pbtxt to tune dynamic batching
dynamic_batching {
  preferred_batch_size: [ 1, 2, 4, 8, 16 ]
  max_queue_delay_microseconds: 1000  # Increase delay
}

# Or use sequence batching for sequential models
```

---

## GPU and Memory Issues

### Issue: CUDA out of memory during inference

**Symptoms:**
```
RuntimeError: CUDA out of memory
```

**Solution:**
```bash
# 1. Reduce batch size
trt-multimodal-deploy --model <model> --max-batch-size 1

# 2. Use FP16 precision
trt-multimodal-deploy --model <model> --fp16

# 3. Reduce max sequence length (for language models)
# Edit model profile to use smaller max_shapes

# 4. Use model parallelism (for very large models)
# Split model across multiple GPUs

# 5. Monitor GPU memory
nvidia-smi --query-gpu=memory.used,memory.free --format=csv -l 1
```

### Issue: Multiple GPU support

**Symptoms:**
- Only using one GPU
- Want to use multiple GPUs

**Solution:**
```bash
# For Triton, use multiple instances
instance_group [
  {
    count: 2
    kind: KIND_GPU
    gpus: [ 0, 1 ]  # Use GPU 0 and 1
  }
]

# Or run multiple Triton containers
docker run --gpus '"device=0"' ... tritonserver ...
docker run --gpus '"device=1"' ... tritonserver ...
```

### Issue: GPU not detected

**Symptoms:**
```
RuntimeError: No CUDA GPUs are available
```

**Solution:**
```bash
# Check GPU visibility
nvidia-smi

# Verify Docker can access GPU
docker run --rm --gpus all nvidia/cuda:12.9.0-base-ubuntu22.04 nvidia-smi

# Check NVIDIA Container Toolkit
sudo systemctl status nvidia-container-toolkit

# Restart Docker daemon
sudo systemctl restart docker
```

---

## Advanced Debugging

### Enable verbose logging

```bash
# For deployment tool
trt-multimodal-deploy --model <model> --verbose

# For TensorRT
trtexec --onnx=model.onnx --verbose --saveEngine=model.plan

# For Triton
tritonserver --model-repository=/models --log-verbose=1
```

### Inspect ONNX model

```bash
# View model structure
pip install netron
netron model.onnx

# Or use Polygraphy
polygraphy inspect model model.onnx --show layers
```

### Profile TensorRT engine

```bash
# Detailed profiling
trtexec --loadEngine=model.plan \
  --dumpProfile \
  --dumpLayerInfo \
  --exportProfile=profile.json

# Analyze with Nsight Systems
nsys profile -o profile.qdrep \
  trtexec --loadEngine=model.plan --iterations=100
```

---

## Getting Help

If you're still experiencing issues:

1. **Check logs**: Always check verbose logs first
2. **Search issues**: Look for similar issues on [GitHub](https://github.com/NVIDIA/TensorRT/issues)
3. **Forum**: Post on [NVIDIA Developer Forums](https://forums.developer.nvidia.com/c/ai/tensorrt/18)
4. **Documentation**: Review [TensorRT Documentation](https://docs.nvidia.com/deeplearning/tensorrt/)

When reporting issues, include:
- Full error message and stack trace
- Model name and version
- TensorRT version
- CUDA version
- GPU model
- Command used
- Relevant logs

---

## Quick Reference

### Common Commands

```bash
# Check versions
nvidia-smi
trtexec --version
python -c "import tensorrt; print(tensorrt.__version__)"

# Inspect models
polygraphy inspect model model.onnx
polygraphy inspect model model.plan

# Test Triton
curl http://localhost:8000/v2/health/ready

# Monitor GPU
watch -n 1 nvidia-smi

# Check Docker GPU access
docker run --rm --gpus all nvidia/cuda:12.9.0-base-ubuntu22.04 nvidia-smi
```

### Environment Variables

```bash
# HuggingFace
export HF_TOKEN=your_token
export HF_HOME=/path/to/cache

# CUDA
export CUDA_VISIBLE_DEVICES=0,1
export CUDA_LAUNCH_BLOCKING=1

# TensorRT
export TRT_LOGGER_VERBOSITY=VERBOSE
```

---

**Last Updated**: November 2024
