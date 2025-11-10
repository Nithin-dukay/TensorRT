# Fix for Issue #4600: TensorRT 8.4 QDQ ONNX Optimizer Error

## Quick Start

If you're experiencing the error:
```
Error[2]: [optimizer.cpp::match::959] Error Code 2: Internal Error 
(Assertion !n23->cost.empty() failed. Node: )
```

Follow these steps:

### Step 1: Try the Automated Fix

```bash
# Install dependencies
pip install onnx onnx-graphsurgeon numpy

# Fix the model
python fix_qdq_model.py your_model.onnx fixed_model.onnx

# Test the fixed model
chmod +x test_qdq_fix.sh
./test_qdq_fix.sh fixed_model.onnx
```

### Step 2: If Step 1 Fails, Try Manual Workarounds

#### Option A: Disable Specific Tactics
```bash
./trtexec --onnx=your_model.onnx \
    --int8 \
    --fp16 \
    --tacticSources=-CUDNN,-CUBLAS,-CUBLAS_LT \
    --saveEngine=model.engine
```

#### Option B: Use Precision Constraints
```bash
./trtexec --onnx=your_model.onnx \
    --int8 \
    --fp16 \
    --precisionConstraints=obey \
    --saveEngine=model.engine
```

#### Option C: Increase Workspace
```bash
./trtexec --onnx=your_model.onnx \
    --int8 \
    --fp16 \
    --workspace=8192 \
    --saveEngine=model.engine
```

### Step 3: If All Else Fails

**Upgrade TensorRT** (Recommended)
- This issue is fixed in TensorRT 8.6+
- For Jetson Orin, upgrade via JetPack SDK

## Detailed Information

### What Causes This Error?

The error occurs in TensorRT 8.4's optimizer when processing QDQ (Quantize-Dequantize) ONNX models with:
- Complex fusion patterns (LayerNorm, QKV attention)
- Per-tensor MatMul quantization
- Certain combinations of INT8 and FP16 operations

The optimizer fails to compute valid execution costs for some nodes, causing the assertion failure.

### Files Provided

1. **ISSUE_4600_ANALYSIS.md** - Detailed technical analysis
2. **fix_qdq_model.py** - Automated model fixing script
3. **test_qdq_fix.sh** - Comprehensive testing script
4. **This README** - Quick start guide

### Understanding the Fix Script

The `fix_qdq_model.py` script applies several strategies:

1. **Remove Redundant QDQ Pairs**: Eliminates unnecessary Quantize→Dequantize sequences
2. **Simplify QDQ Patterns**: Reduces complex quantization patterns
3. **Unfuse Complex Operations**: Breaks down fused LayerNorm and attention patterns
4. **Fold Constants**: Simplifies constant operations
5. **Graph Cleanup**: Removes unused nodes and optimizes topology

### Testing Strategy

The `test_qdq_fix.sh` script runs multiple tests:

1. Original configuration (INT8 + FP16)
2. FP16 only (to isolate INT8 issues)
3. Disabled tactics
4. Explicit precision constraints
5. Increased workspace
6. Disabled builder cache
7. FP32 fallback

Each test provides diagnostic information to identify the root cause.

## Advanced Solutions

### Solution 1: Re-quantize with Per-Channel Quantization

```python
# Using PyTorch Quantization Toolkit
from pytorch_quantization import nn as quant_nn

# Configure per-channel quantization
quant_desc_weight = quant_nn.QuantDescriptor(
    num_bits=8,
    axis=0,  # Per-channel
    calib_method='max'
)

# Apply to your model
# ... (model-specific code)
```

### Solution 2: Use TensorRT Native INT8 Calibration

Instead of QDQ ONNX, use TensorRT's calibration API:

```python
import tensorrt as trt

class Int8Calibrator(trt.IInt8EntropyCalibrator2):
    def __init__(self, calibration_data, cache_file):
        trt.IInt8EntropyCalibrator2.__init__(self)
        self.cache_file = cache_file
        self.data = calibration_data
        # ... (implementation)
    
    def get_batch(self, names):
        # Return calibration batches
        pass
    
    def read_calibration_cache(self):
        # Read cached calibration data
        pass
    
    def write_calibration_cache(self, cache):
        # Write calibration data
        pass

# Build engine with calibrator
config = builder.create_builder_config()
config.set_flag(trt.BuilderFlag.INT8)
config.int8_calibrator = Int8Calibrator(data, "calibration.cache")
engine = builder.build_serialized_network(network, config)
```

### Solution 3: Modify Model Architecture

If the model has custom LayerNorm or QKV fusion:

```python
import onnx
import onnx_graphsurgeon as gs

def unfuse_custom_ops(model_path, output_path):
    graph = gs.import_onnx(onnx.load(model_path))
    
    # Find custom ops
    custom_ops = [n for n in graph.nodes if n.op not in STANDARD_OPS]
    
    # Replace with standard ops
    for node in custom_ops:
        if "LayerNorm" in node.op:
            # Replace with standard LayerNorm decomposition
            # ... (implementation)
            pass
    
    graph.cleanup()
    onnx.save(gs.export_onnx(graph), output_path)
```

## Debugging Tips

### 1. Enable Verbose Logging

```bash
./trtexec --onnx=model.onnx \
    --int8 \
    --fp16 \
    --verbose \
    --dumpProfile=true \
    2>&1 | tee build_log.txt
```

### 2. Use Polygraphy for Debugging

```bash
# Install Polygraphy
pip install polygraphy

# Debug the model
polygraphy run model.onnx \
    --trt \
    --int8 \
    --fp16 \
    --verbose \
    --save-tactics replay.json
```

### 3. Inspect the Model

```python
import onnx
from onnx import helper

model = onnx.load("model.onnx")

# Count QDQ nodes
qdq_count = sum(1 for node in model.graph.node 
                if node.op_type in ["QuantizeLinear", "DequantizeLinear"])
print(f"QDQ nodes: {qdq_count}")

# Find problematic patterns
for node in model.graph.node:
    if "LayerNorm" in node.op_type or "Attention" in node.op_type:
        print(f"Found: {node.op_type} - {node.name}")
```

### 4. Check TensorRT Version

```bash
# Check TensorRT version
trtexec --version

# Check CUDA version
nvcc --version

# Check GPU info
nvidia-smi
```

## Known Limitations

1. **TensorRT 8.4 Specific**: This issue is specific to TensorRT 8.4
2. **Orin Platform**: More common on Jetson Orin due to hardware constraints
3. **Complex Models**: More likely with transformer-based models
4. **QDQ Patterns**: Specific to models with explicit QDQ nodes

## Success Criteria

After applying the fix, you should see:

```
[08/01/2024-21:54:24] [I] Engine built successfully
[08/01/2024-21:54:24] [I] Serialized engine saved to: model.engine
```

Instead of:

```
[08/01/2024-21:54:24] [E] Error[2]: [optimizer.cpp::match::959] Error Code 2: Internal Error (Assertion !n23->cost.empty() failed. Node: )
```

## Performance Considerations

After fixing the model:

1. **Latency**: May increase slightly due to less aggressive fusion
2. **Throughput**: Should remain similar
3. **Accuracy**: Should be identical (verify with test data)
4. **Memory**: May increase slightly

Benchmark before and after:

```bash
# Before fix
./trtexec --loadEngine=original.engine --iterations=1000

# After fix
./trtexec --loadEngine=fixed.engine --iterations=1000
```

## Getting Help

If the fix doesn't work:

1. **Check the log file**: Look for specific error messages
2. **Try different strategies**: Use individual fix strategies
3. **Upgrade TensorRT**: Best long-term solution
4. **Contact NVIDIA**: Report with detailed logs

### Reporting Issues

Include:
- TensorRT version (`trtexec --version`)
- CUDA version (`nvcc --version`)
- GPU model (`nvidia-smi`)
- Model architecture (number of layers, operations)
- Full build log
- Output of `fix_qdq_model.py`

## References

- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [TensorRT INT8 Quantization](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#working-with-int8)
- [ONNX-GraphSurgeon](https://github.com/NVIDIA/TensorRT/tree/main/tools/onnx-graphsurgeon)
- [Polygraphy](https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy)
- [TensorRT Model Optimizer](https://github.com/NVIDIA/TensorRT-Model-Optimizer)

## License

These fix scripts are provided under the same license as TensorRT OSS (Apache 2.0).

## Contributing

If you find improvements or additional workarounds, please contribute back to the TensorRT OSS repository.
