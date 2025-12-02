# TensorRT Setup Guide for NVIDIA Hardware (SM 7.5+) with ONNX Support

This guide provides step-by-step instructions for setting up NVIDIA TensorRT on systems with NVIDIA hardware supporting SM 7.5 or higher (e.g., Turing architecture GPUs like RTX 20 series and newer). It includes ONNX parser support for converting ONNX models to TensorRT engines.

## Prerequisites

- **NVIDIA GPU**: With compute capability SM 7.5 or higher.
- **Operating System**: Linux (Ubuntu, Rocky Linux, etc.), Windows, or macOS (with limitations).
- **CUDA Toolkit**: Version 12.9 or 13.0 (recommended).
- **cuDNN**: Version 8.9 (optional, but recommended for better performance).
- **Python**: Version 3.10 to 3.13.x (Note: Python 3.9 and earlier are not supported).
- **Pip**: Version 19.0 or higher.

## Option 1: Easy Installation via Pip (Recommended)

For most users, the prebuilt TensorRT Python package is the simplest way to get started.

1. **Install TensorRT Python Package**:
   ```bash
   pip install tensorrt
   ```

2. **Verify Installation**:
   ```python
   import tensorrt as trt
   print(f"TensorRT version: {trt.__version__}")
   ```

3. **ONNX Support**: The ONNX parser is included. To use it:
   ```python
   import tensorrt as trt
   from tensorrt import parsers

   # Example: Create ONNX parser
   parser = parsers.onnx.OnnxParser(network, logger)
   ```

This option includes all necessary components, including the ONNX parser, and works out-of-the-box with your NVIDIA hardware.

## Option 2: Build from Source (Advanced)

If you need the latest features or custom builds, build TensorRT OSS from source.

### Step 1: Download TensorRT GA Release

Download the TensorRT GA build matching your CUDA version:

- For CUDA 13.0: [TensorRT 10.13.3.9 for Linux x86_64](https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/10.13.3/tars/TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-13.0.tar.gz)
- For CUDA 12.9: [TensorRT 10.13.3.9 for Linux x86_64](https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/10.13.3/tars/TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-12.9.tar.gz)

Extract and set the path:
```bash
tar -xvzf TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-13.0.tar.gz
export TRT_LIBPATH=$(pwd)/TensorRT-10.13.3.9
```

### Step 2: Clone TensorRT OSS Repository

```bash
git clone -b main https://github.com/nvidia/TensorRT TensorRT
cd TensorRT
git submodule update --init --recursive
```

### Step 3: Install System Dependencies

For Amazon Linux 2023 (dnf package manager):
```bash
sudo dnf update
sudo dnf install -y cmake make gcc gcc-c++ python3 python3-pip git wget pkgconfig
# Install CUDA if not present (check with nvidia-smi)
# Note: In sandbox environments, CUDA may not be available
```

### Step 4: Build TensorRT OSS

```bash
cd TensorRT
mkdir -p build && cd build
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=$(pwd)/out -DGPU_ARCHS="75 80 86 89 90"
make -j$(nproc)
```

- `-DGPU_ARCHS="75 80 86 89 90"`: Targets SM 7.5 (Turing) and newer architectures.

### Step 5: Install Built Components

```bash
cd build
make install
```

### Step 6: Verify ONNX Support

The ONNX parser is built by default. Test it:
```python
import tensorrt as trt
from tensorrt.parsers.onnx import OnnxParser

# Create logger and network
logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))

# Parse ONNX model
parser = OnnxParser(network, logger)
success = parser.parse_from_file("model.onnx")
if not success:
    for error in range(parser.num_errors):
        print(parser.get_error(error))
```

## Troubleshooting

- **CUDA Not Found**: Ensure CUDA is installed and `nvcc` is in PATH.
- **SM Architecture**: Confirm your GPU's compute capability with `nvidia-smi --query-gpu=compute_cap --format=csv`.
- **Python Version**: Use Python 3.10-3.13.x.
- **Permissions**: Run with appropriate permissions for GPU access.

## Additional Resources

- [TensorRT Documentation](https://docs.nvidia.com/deeplearning/sdk/tensorrt-developer-guide/index.html)
- [ONNX to TensorRT Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#onnx)
- [NVIDIA Developer Forums](https://devtalk.nvidia.com/default/board/304/tensorrt/)

For issues specific to your setup, provide details about your OS, CUDA version, and error messages.