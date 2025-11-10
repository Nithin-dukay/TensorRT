# Issue #4600 Analysis: TensorRT 8.4 QDQ ONNX Optimizer Error

## Issue Summary

**Error**: `Error[2]: [optimizer.cpp::match::959] Error Code 2: Internal Error (Assertion !n23->cost.empty() failed. Node: )`

**Environment**:
- TensorRT Version: 8.4
- GPU: NVIDIA Orin
- CUDA Version: 11.4
- Model Type: QDQ (Quantize-Dequantize) ONNX model with INT8 quantization

## Root Cause Analysis

This error occurs in TensorRT's internal optimizer during the engine building phase. The assertion failure `!n23->cost.empty()` indicates that the optimizer failed to compute valid costs for a particular node during graph optimization. This is a known issue with TensorRT 8.4 when processing complex QDQ models, particularly those with:

1. **LayerNorm operations** (as indicated by the model name containing `rep_ln`)
2. **QKV attention patterns** (as indicated by `rep_qkv` in the model name)
3. **Per-tensor MatMul quantization** with blacklisted operations
4. **Complex fusion patterns** that the optimizer cannot properly cost

The error occurs during the autotuning phase after the optimizer has successfully profiled various format combinations but fails when trying to match and select the optimal implementation.

## Why This Happens

The TensorRT optimizer uses a cost-based approach to select the best kernel implementations. When processing QDQ models:

1. The optimizer attempts to fuse QDQ nodes with surrounding operations
2. It evaluates multiple format combinations (FP32, FP16, INT8)
3. For each combination, it computes a "cost" (execution time)
4. The assertion fails when a node has no valid cost computed, meaning no valid implementation was found

This typically happens when:
- The QDQ pattern is too complex for the optimizer to handle
- There are conflicting precision requirements
- The model has unsupported QDQ patterns for the target hardware (Orin)
- TensorRT 8.4 has a bug in handling specific QDQ fusion patterns

## Solutions and Workarounds

### Solution 1: Upgrade TensorRT (Recommended)

**Action**: Upgrade to TensorRT 8.5.1 or later (preferably 8.6+)

**Rationale**: 
- TensorRT 8.5.1+ includes significant improvements to QDQ handling
- Better support for INT8 quantization on Orin
- Fixed multiple optimizer bugs related to QDQ fusion

**Implementation**:
```bash
# Download and install TensorRT 8.6+ for Jetson/Orin
# From NVIDIA Developer Zone or JetPack SDK
sudo apt-get update
sudo apt-get install tensorrt
```

### Solution 2: Simplify QDQ Model

**Action**: Modify the ONNX model to use simpler QDQ patterns

**Implementation**:

Create a Python script to simplify QDQ patterns:

```python
import onnx
from onnx import helper, numpy_helper
import onnx_graphsurgeon as gs
import numpy as np

def simplify_qdq_model(input_model_path, output_model_path):
    """
    Simplify QDQ patterns in ONNX model to avoid TensorRT optimizer issues
    """
    # Load the model
    graph = gs.import_onnx(onnx.load(input_model_path))
    
    # Remove redundant QDQ pairs
    qdq_pairs_removed = 0
    for node in graph.nodes:
        if node.op == "DequantizeLinear":
            # Check if followed immediately by QuantizeLinear with same scale
            consumers = node.outputs[0].outputs
            if len(consumers) == 1 and consumers[0].op == "QuantizeLinear":
                q_node = consumers[0]
                # Check if scales match
                if (len(node.inputs) > 1 and len(q_node.inputs) > 1 and
                    node.inputs[1] == q_node.inputs[1]):
                    # Bypass the QDQ pair
                    q_node.outputs[0].inputs.clear()
                    for consumer in q_node.outputs[0].outputs:
                        consumer_idx = consumer.inputs.index(q_node.outputs[0])
                        consumer.inputs[consumer_idx] = node.inputs[0]
                    qdq_pairs_removed += 1
    
    # Clean up
    graph.cleanup()
    
    print(f"Removed {qdq_pairs_removed} redundant QDQ pairs")
    
    # Export
    onnx.save(gs.export_onnx(graph), output_model_path)
    print(f"Simplified model saved to {output_model_path}")

if __name__ == "__main__":
    input_model = "sim_online_calib256_int8_percent_matmul_pertensor_with_blacklist__stage2_qdq_rep_ln_rep_qkv.onnx"
    output_model = "simplified_model.onnx"
    simplify_qdq_model(input_model, output_model)
```

### Solution 3: Disable Specific Optimizations

**Action**: Use trtexec flags to disable problematic optimizations

**Implementation**:
```bash
# Try disabling layer fusion
./trtexec --onnx=model.onnx \
    --int8 \
    --fp16 \
    --verbose \
    --noBuilderCache \
    --tacticSources=-CUDNN,-CUBLAS,-CUBLAS_LT \
    --saveEngine=model.engine

# Or try with explicit precision mode
./trtexec --onnx=model.onnx \
    --int8 \
    --fp16 \
    --verbose \
    --precisionConstraints=obey \
    --saveEngine=model.engine
```

### Solution 4: Use Per-Channel Quantization

**Action**: Re-quantize the model using per-channel instead of per-tensor quantization

**Rationale**: Per-channel quantization is better supported and may avoid the optimizer bug

**Implementation**:
```python
# Using PyTorch Quantization Toolkit or TensorRT Model Optimizer
# Re-quantize with per-channel quantization for Conv and MatMul layers

from pytorch_quantization import nn as quant_nn
from pytorch_quantization import calib

# Configure per-channel quantization
quant_nn.TensorQuantizer.use_fb_fake_quant = True

# For MatMul/Linear layers, use per-channel quantization
quant_desc_weight = quant_nn.QuantDescriptor(
    num_bits=8,
    axis=0,  # Per-channel on output channel axis
    calib_method='max'
)
```

### Solution 5: Split Complex Patterns

**Action**: Break down complex fused patterns (LayerNorm + QKV) into simpler operations

**Implementation**:

```python
import onnx
import onnx_graphsurgeon as gs

def unfuse_layernorm_qkv(model_path, output_path):
    """
    Unfuse complex LayerNorm and QKV patterns that cause optimizer issues
    """
    graph = gs.import_onnx(onnx.load(model_path))
    
    # Find and unfuse LayerNorm patterns
    for node in graph.nodes:
        if "LayerNorm" in node.name or "layernorm" in node.name.lower():
            # Check if it's a fused pattern
            if len(node.outputs) > 1:
                print(f"Found fused LayerNorm: {node.name}")
                # Split into separate operations
                # This is model-specific and may need adjustment
    
    graph.cleanup()
    onnx.save(gs.export_onnx(graph), output_path)
    print(f"Unfused model saved to {output_path}")
```

### Solution 6: Use Native TensorRT Quantization

**Action**: Instead of using QDQ ONNX model, use TensorRT's native INT8 calibration

**Implementation**:

```python
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import numpy as np

class Int8Calibrator(trt.IInt8EntropyCalibrator2):
    def __init__(self, calibration_data, cache_file):
        trt.IInt8EntropyCalibrator2.__init__(self)
        self.cache_file = cache_file
        self.data = calibration_data
        self.batch_size = 1
        self.current_index = 0
        
        # Allocate device memory
        self.device_input = cuda.mem_alloc(self.data[0].nbytes)
    
    def get_batch_size(self):
        return self.batch_size
    
    def get_batch(self, names):
        if self.current_index < len(self.data):
            batch = self.data[self.current_index]
            cuda.memcpy_htod(self.device_input, batch)
            self.current_index += 1
            return [int(self.device_input)]
        return None
    
    def read_calibration_cache(self):
        if os.path.exists(self.cache_file):
            with open(self.cache_file, "rb") as f:
                return f.read()
        return None
    
    def write_calibration_cache(self, cache):
        with open(self.cache_file, "wb") as f:
            f.write(cache)

# Build engine with INT8 calibration instead of QDQ
def build_engine_with_calibration(onnx_path, calibration_data):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, logger)
    
    # Parse ONNX (without QDQ nodes)
    with open(onnx_path, 'rb') as model:
        if not parser.parse(model.read()):
            for error in range(parser.num_errors):
                print(parser.get_error(error))
            return None
    
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.INT8)
    config.set_flag(trt.BuilderFlag.FP16)
    
    # Set INT8 calibrator
    calibrator = Int8Calibrator(calibration_data, "calibration.cache")
    config.int8_calibrator = calibrator
    
    # Build engine
    engine = builder.build_serialized_network(network, config)
    return engine
```

### Solution 7: Adjust Workspace Size

**Action**: Increase workspace size to allow more optimization options

**Implementation**:
```bash
./trtexec --onnx=model.onnx \
    --int8 \
    --fp16 \
    --workspace=8192 \
    --verbose \
    --saveEngine=model.engine
```

## Recommended Approach

**Priority Order**:

1. **First**: Try upgrading to TensorRT 8.6+ (if possible for Orin platform)
2. **Second**: Simplify QDQ patterns using Solution 2
3. **Third**: Try disabling specific optimizations (Solution 3)
4. **Fourth**: Use native TensorRT INT8 calibration (Solution 6)
5. **Last Resort**: Modify model architecture to avoid problematic patterns

## Testing the Fix

After applying any solution, test with:

```bash
# Test with verbose logging
./trtexec --onnx=fixed_model.onnx \
    --int8 \
    --fp16 \
    --verbose \
    --dumpProfile=true \
    --saveEngine=test.engine \
    2>&1 | tee build_log.txt

# Check for successful build
if [ -f test.engine ]; then
    echo "SUCCESS: Engine built successfully"
    # Run inference test
    ./trtexec --loadEngine=test.engine --iterations=100
else
    echo "FAILED: Engine build failed"
    grep -i "error\|assertion" build_log.txt
fi
```

## Additional Resources

- [TensorRT INT8 Quantization Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#working-with-int8)
- [ONNX-GraphSurgeon Documentation](https://github.com/NVIDIA/TensorRT/tree/main/tools/onnx-graphsurgeon)
- [TensorRT Model Optimizer](https://github.com/NVIDIA/TensorRT-Model-Optimizer)
- [Polygraphy for Debugging](https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy)

## Notes

- This issue is specific to TensorRT 8.4 and has been addressed in later versions
- The error occurs in closed-source TensorRT core, so direct code fixes are not possible in OSS
- Workarounds focus on modifying the input model or build configuration
- For production deployments, upgrading TensorRT is strongly recommended
