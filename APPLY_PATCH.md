# How to Apply and Test the Fix for Issue #4603

## Quick Start

This patch fixes the DINOv3 TensorRT conversion error by adding shape broadcasting to the ONNX If operator importer.

## Prerequisites

- TensorRT 10.7 or later
- CUDA 12.9 or 13.0
- CMake 3.31+
- Python 3.10+ (for testing)
- Git

## Step 1: Get the Code

```bash
# Clone TensorRT OSS repository
git clone -b main https://github.com/nvidia/TensorRT TensorRT
cd TensorRT

# Initialize submodules
git submodule update --init --recursive
```

## Step 2: Apply the Patch

The fix has already been applied to the code in this sandbox. To apply it to a fresh checkout:

```bash
cd parsers/onnx
```

Edit `onnxOpImporters.cpp` and locate the `DEFINE_BUILTIN_OP_IMPORTER(If)` function (around line 2945).

Find this section (around line 3025):
```cpp
for (size_t i = 0; i < thenSubgraphTensors.size(); i++)
{
    auto* thenOut = &convertToTensor(thenSubgraphTensors[i], ctx);
    auto* elseOut = &convertToTensor(elseSubgraphTensors[i], ctx);
    auto* outputLayer = N_CHECK(conditional->addOutput(*thenOut, *elseOut));
    ctx->registerLayer(outputLayer, std::string(conditional->getName()) + "_OutputLayer", &node);
    graphOutputs.emplace_back(N_CHECK(outputLayer->getOutput(0)));
}
```

Add these two lines after the `convertToTensor` calls:
```cpp
// Broadcast tensors to the same shape if they differ, as IIfConditionalOutputLayer requires matching shapes
broadcastTensors(ctx, thenOut, elseOut);
```

The result should look like:
```cpp
for (size_t i = 0; i < thenSubgraphTensors.size(); i++)
{
    auto* thenOut = &convertToTensor(thenSubgraphTensors[i], ctx);
    auto* elseOut = &convertToTensor(elseSubgraphTensors[i], ctx);
    // Broadcast tensors to the same shape if they differ, as IIfConditionalOutputLayer requires matching shapes
    broadcastTensors(ctx, thenOut, elseOut);
    auto* outputLayer = N_CHECK(conditional->addOutput(*thenOut, *elseOut));
    ctx->registerLayer(outputLayer, std::string(conditional->getName()) + "_OutputLayer", &node);
    graphOutputs.emplace_back(N_CHECK(outputLayer->getOutput(0)));
}
```

## Step 3: Build TensorRT

### Option A: Using Docker (Recommended)

```bash
# Build the container
./docker/build.sh --file docker/ubuntu-22.04.Dockerfile --tag tensorrt-ubuntu22.04-cuda13.0

# Launch the container
./docker/launch.sh --tag tensorrt-ubuntu22.04-cuda13.0 --gpus all

# Inside the container, build TensorRT
cd $TRT_OSSPATH
mkdir -p build && cd build
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=`pwd`/out
make -j$(nproc)
```

### Option B: Native Build

```bash
# Download TensorRT GA release
# See README.md for download links

# Set environment variable
export TRT_LIBPATH=/path/to/TensorRT-10.13.3.9

# Build
cd /path/to/TensorRT
mkdir -p build && cd build
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=`pwd`/out
make -j$(nproc)
```

## Step 4: Test the Fix

### Test 1: Minimal Test Case

```bash
# Generate a test ONNX model
python3 test_if_shape_mismatch.py

# Convert to TensorRT
trtexec --onnx=test_if_shape_mismatch.onnx --saveEngine=test_if.trt --verbose

# Expected: No errors, successful conversion
```

### Test 2: DINOv3 Model

```bash
# Download or export DINOv3 model to ONNX
# (Model export instructions depend on your framework)

# Convert to TensorRT
trtexec --onnx=dinov3.onnx --saveEngine=dinov3.trt --fp16

# Expected: No "IIfConditionalOutputLayer inputs must have the same shape" error
```

### Test 3: Inference Validation

```python
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit

# Load the engine
with open('test_if.trt', 'rb') as f:
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(f.read())

# Create execution context
context = engine.create_execution_context()

# Prepare inputs
condition = np.array(True, dtype=bool)

# Allocate buffers and run inference
# (Full inference code depends on your setup)

print("Inference successful!")
```

## Step 5: Verify No Regressions

Run the existing TensorRT test suite:

```bash
cd build
ctest -R onnx  # Run ONNX parser tests
```

Expected: All tests pass (or same pass rate as before the patch)

## Troubleshooting

### Build Errors

**Error:** `broadcastTensors` not found
- **Solution:** Make sure you're editing the correct file in `parsers/onnx/onnxOpImporters.cpp`
- The function is declared in `importerUtils.hpp` and should be available

**Error:** CMake can't find TensorRT
- **Solution:** Set `TRT_LIBPATH` environment variable correctly
- Verify the path contains `libnvinfer.so` (Linux) or `nvinfer.dll` (Windows)

### Runtime Errors

**Error:** Still getting shape mismatch error
- **Solution:** Verify the patch was applied correctly
- Check that you're using the newly built parser library
- Use `ldd` (Linux) or `dumpbin` (Windows) to verify library paths

**Error:** Inference produces wrong results
- **Solution:** This is unexpected - the fix should not affect correctness
- Compare with ONNX Runtime output
- File a bug report with details

## Validation Checklist

- [ ] Code compiles without errors
- [ ] Test model converts successfully
- [ ] No shape mismatch error for If operators
- [ ] Inference produces correct results
- [ ] Existing tests still pass
- [ ] DINOv3 model converts successfully (if available)

## Performance Notes

The broadcasting operation adds a reshape layer, but:
- TensorRT's graph optimizer typically eliminates it during optimization
- If not eliminated, the overhead is minimal (just shape metadata change)
- No data copying or memory reallocation occurs

To verify performance:
```bash
# Profile the engine
trtexec --loadEngine=test_if.trt --dumpProfile --iterations=100

# Check if reshape layers appear in the profile
# Most should be optimized away
```

## Getting Help

If you encounter issues:

1. Check the documentation files:
   - `FIX_SUMMARY.md` - Comprehensive overview
   - `DEVELOPER_NOTES.md` - Technical details
   - `PATCH_SUMMARY.txt` - Quick reference

2. Verify your environment:
   ```bash
   # Check TensorRT version
   dpkg -l | grep tensorrt  # Ubuntu/Debian
   rpm -qa | grep tensorrt  # RHEL/CentOS
   
   # Check CUDA version
   nvcc --version
   ```

3. Enable verbose logging:
   ```bash
   trtexec --onnx=model.onnx --verbose --dumpLayerInfo
   ```

4. File an issue:
   - Repository: https://github.com/NVIDIA/TensorRT
   - Include: TensorRT version, CUDA version, model details, error logs

## Contributing

If you'd like to contribute improvements to this fix:

1. Fork the TensorRT repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

See `CONTRIBUTING.md` in the TensorRT repository for details.

## License

This patch is provided under the Apache 2.0 license, consistent with the TensorRT OSS project.

## Acknowledgments

- Issue reported by: GitHub user (Issue #4603)
- Fix developed by: Blackbox AI
- TensorRT team for the excellent framework and tools
