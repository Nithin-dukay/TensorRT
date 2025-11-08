# TensorRT Memory Management Tools

This directory contains utilities to help diagnose and resolve memory-related issues when building TensorRT engines from ONNX models.

## Tools Overview

### 1. check_gpu_memory.py

A Python utility that analyzes available GPU memory and recommends optimal TensorRT build settings.

**Features:**
- Queries GPU memory information using nvidia-smi
- Analyzes ONNX model size
- Estimates memory requirements for engine building
- Recommends workspace size, optimization level, and other settings
- Generates ready-to-use trtexec commands

**Usage:**

```bash
# Basic usage - check GPU memory
python check_gpu_memory.py

# Analyze specific ONNX model
python check_gpu_memory.py --onnx model.onnx

# Check specific GPU device
python check_gpu_memory.py --onnx model.onnx --gpu-id 1
```

**Example Output:**

```
======================================================================
TensorRT Engine Build - GPU Memory Analysis
======================================================================

GPU: NVIDIA GeForce RTX 3090
Total GPU Memory:     24.00 GB
Used GPU Memory:      2.50 GB
Free GPU Memory:      21.50 GB

ONNX Model Size:      3.50 GB

RECOMMENDED SETTINGS
----------------------------------------------------------------------
Workspace Size:       8.60 GB
Optimization Level:   1 (0=fastest build, 5=best performance)
Max Tactics:          20
Precision:            fp16

RECOMMENDED COMMAND
----------------------------------------------------------------------
trtexec \
    --onnx=model.onnx \
    --saveEngine=model.engine \
    --fp16 \
    --memPoolSize=workspace:8806M \
    --builderOptimizationLevel=1 \
    --maxTactics=20
```

### 2. build_large_model_engine.sh

A bash script that simplifies building TensorRT engines with memory-optimized settings.

**Features:**
- Automatic workspace size calculation based on GPU memory
- Preset configurations for different GPU memory sizes
- Timing cache support for faster subsequent builds
- Verbose error messages with troubleshooting suggestions
- GPU memory validation before building

**Usage:**

```bash
# Basic usage with defaults (FP16, auto workspace)
./build_large_model_engine.sh model.onnx

# Specify GPU memory and optimization level
./build_large_model_engine.sh llava.onnx --gpu-memory 24 --opt-level 1

# Use custom workspace size
./build_large_model_engine.sh model.onnx --workspace 4G --precision fp16

# Build with INT8 precision
./build_large_model_engine.sh model.onnx --precision int8 --workspace 2G

# Maximum optimization (requires more memory)
./build_large_model_engine.sh model.onnx --opt-level 3 --workspace 12G
```

**Options:**

```
Required Arguments:
  <onnx_file>                Path to the ONNX model file

Optional Arguments:
  -o, --output <file>        Output engine file (default: <onnx_file>.engine)
  -g, --gpu-memory <GB>      Available GPU memory in GB (default: 24)
  -l, --opt-level <0-5>      Builder optimization level (default: 1)
  -p, --precision <type>     Precision: fp32, fp16, int8, best (default: fp16)
  -w, --workspace <size>     Workspace size (e.g., 4G, 2048M) (default: auto)
  -t, --max-tactics <num>    Maximum number of tactics to evaluate (default: 20)
  -c, --timing-cache <file>  Timing cache file (default: <onnx_file>.cache)
  --no-cache                 Disable timing cache
  -v, --verbose              Enable verbose output
  -h, --help                 Show this help message
```

## Common Use Cases

### Case 1: Building Large Models on RTX 3090 (24GB)

```bash
# Check memory and get recommendations
python check_gpu_memory.py --onnx llava.onnx

# Build with recommended settings
./build_large_model_engine.sh llava.onnx \
    --gpu-memory 24 \
    --opt-level 1 \
    --precision fp16 \
    --workspace 8G
```

### Case 2: Memory-Constrained Environment

```bash
# Use minimal settings
./build_large_model_engine.sh model.onnx \
    --opt-level 0 \
    --workspace 2G \
    --max-tactics 10 \
    --precision fp16
```

### Case 3: Optimizing for Best Performance

```bash
# Use higher optimization (requires more memory)
./build_large_model_engine.sh model.onnx \
    --opt-level 3 \
    --workspace 16G \
    --max-tactics 50 \
    --precision best
```

### Case 4: Iterative Development with Timing Cache

```bash
# First build - creates timing cache
./build_large_model_engine.sh model_v1.onnx \
    --timing-cache model.cache

# Subsequent builds - reuses cache (faster)
./build_large_model_engine.sh model_v2.onnx \
    --timing-cache model.cache
```

## Troubleshooting

### Issue: "Out of memory" during build

**Solutions:**
1. Reduce workspace size: `--workspace 2G`
2. Lower optimization level: `--opt-level 0`
3. Reduce max tactics: `--max-tactics 10`
4. Use FP16 precision: `--precision fp16`
5. Close other GPU applications

### Issue: "Could not find any implementation for node"

This is usually a **secondary symptom** of memory exhaustion. Try the solutions above.

### Issue: Build takes too long

**Solutions:**
1. Lower optimization level: `--opt-level 0` or `--opt-level 1`
2. Reduce max tactics: `--max-tactics 10`
3. Use timing cache: `--timing-cache model.cache`
4. Disable certain tactic sources (advanced):
   ```bash
   trtexec --onnx=model.onnx --tacticSources=-CUDNN,-CUBLAS_LT ...
   ```

### Issue: Engine performance is poor

**Solutions:**
1. Increase optimization level: `--opt-level 3`
2. Increase max tactics: `--max-tactics 50`
3. Use best precision: `--precision best`
4. Build on a system with more GPU memory

## Memory Requirements by Model Size

| Model Size | Min GPU Memory | Recommended Workspace | Opt Level |
|------------|----------------|----------------------|-----------|
| < 1 GB     | 4 GB          | 2 GB                 | 2-3       |
| 1-3 GB     | 8 GB          | 4 GB                 | 1-2       |
| 3-7 GB     | 16 GB         | 6-8 GB               | 1         |
| 7-13 GB    | 24 GB         | 8-12 GB              | 0-1       |
| > 13 GB    | 40+ GB        | 16+ GB               | 0         |

*Note: These are rough estimates. Actual requirements vary based on model architecture.*

## GPU-Specific Recommendations

### RTX 3090 / RTX 4090 (24GB)
```bash
./build_large_model_engine.sh model.onnx \
    --gpu-memory 24 \
    --opt-level 1 \
    --workspace 8G \
    --precision fp16
```

### RTX 3080 / RTX 4080 (10-16GB)
```bash
./build_large_model_engine.sh model.onnx \
    --gpu-memory 16 \
    --opt-level 0 \
    --workspace 4G \
    --precision fp16
```

### A100 (40GB/80GB)
```bash
./build_large_model_engine.sh model.onnx \
    --gpu-memory 40 \
    --opt-level 3 \
    --workspace 16G \
    --precision best
```

### Tesla T4 (16GB)
```bash
./build_large_model_engine.sh model.onnx \
    --gpu-memory 16 \
    --opt-level 0 \
    --workspace 4G \
    --precision fp16
```

## Additional Resources

- **Detailed Troubleshooting Guide**: `../documents/troubleshooting_memory_issues.md`
- **TensorRT Developer Guide**: https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/
- **trtexec Documentation**: https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#trtexec
- **ONNX-TensorRT Parser**: https://github.com/onnx/onnx-tensorrt

## Contributing

If you encounter issues or have suggestions for improving these tools, please:
1. Check the troubleshooting guide first
2. Open an issue on the TensorRT GitHub repository
3. Include GPU model, CUDA version, TensorRT version, and error messages

## License

These tools are part of the TensorRT OSS project and are licensed under Apache 2.0.
