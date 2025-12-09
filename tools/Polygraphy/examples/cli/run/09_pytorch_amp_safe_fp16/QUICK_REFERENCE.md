# Quick Reference: PyTorch AMP Safe FP16 Conversion

## One-Line Summary
Extract precision constraints from PyTorch AMP training and apply them to TensorRT FP16 conversion to prevent numerical overflow.

## Quick Commands

### 1. Extract Constraints from Your Model
```bash
python3 extract_amp_precision.py \
    --model your_model.py \
    --onnx your_model.onnx \
    --output amp_constraints.json \
    --input-shape 1 3 224 224
```

### 2. Convert to TensorRT with Constraints
```bash
polygraphy run your_model.onnx \
    --trt --fp16 \
    --precision-constraints obey \
    --trt-network-postprocess-script apply_amp_constraints.py
```

### 3. Compare Accuracy
```bash
# Generate reference outputs
polygraphy run your_model.onnx --onnxrt \
    --save-inputs inputs.json --save-outputs outputs.json

# Test TensorRT with constraints
polygraphy run your_model.onnx \
    --trt --fp16 \
    --precision-constraints obey \
    --trt-network-postprocess-script apply_amp_constraints.py \
    --load-inputs inputs.json --load-outputs outputs.json
```

## File Structure

```
your_project/
├── your_model.py              # PyTorch model definition
├── your_model.onnx            # Exported ONNX model
├── amp_constraints.json       # Generated constraints (auto)
├── extract_amp_precision.py   # Copy from this example
└── apply_amp_constraints.py   # Copy from this example
```

## Common Issues & Solutions

| Issue | Solution |
|-------|----------|
| Still have accuracy issues | Add more ops to constraints manually |
| Model too slow | Use `--precision-constraints prefer` instead of `obey` |
| NaN/Inf in outputs | Check intermediate outputs with `--onnx-outputs mark all --validate` |
| Import errors | Ensure PyTorch, ONNX, TensorRT, Polygraphy are installed |

## Operations That Commonly Need FP32

- **Normalization**: LayerNorm, BatchNorm, GroupNorm
- **Softmax**: Softmax, LogSoftmax
- **Math**: Exp, Log, Sqrt, Pow, Div
- **Reductions**: ReduceMean, ReduceSum
- **Attention**: Q·K^T, attention scores

## Manual Override

Edit `amp_constraints.json` to add/remove constraints:

```json
{
  "op_type_constraints": {
    "Softmax": "fp32",
    "Add": "fp32",      // Add this
    "Mul": "fp16"       // Or remove FP32 constraint
  }
}
```

## Python API Usage

```python
from polygraphy.backend.trt import *
from apply_amp_constraints import postprocess

engine = engine_from_network(
    NetworkFromOnnxPath("model.onnx"),
    config=CreateConfig(fp16=True, precision_constraints="obey"),
    network_postprocess=postprocess
)
```

## Performance Tips

1. **Start minimal**: Only constrain operations that truly need FP32
2. **Profile**: Use `trtexec` to measure actual performance impact
3. **Iterate**: Add constraints incrementally until accuracy is acceptable
4. **Consider INT8**: For less sensitive ops, INT8 may be faster than FP16

## Debugging Commands

```bash
# Check for NaN/Inf in intermediate outputs
polygraphy run model.onnx --trt --fp16 \
    --trt-network-postprocess-script apply_amp_constraints.py \
    --onnx-outputs mark all --validate

# Use Polygraphy's precision debugging tool
polygraphy debug precision model.onnx --fp16 \
    --check polygraphy run model.onnx --onnxrt

# Inspect TensorRT network
polygraphy inspect model model.onnx --mode=full
```

## Example Workflow

```bash
# 1. Train with AMP
python train.py --use-amp

# 2. Export to ONNX
python export_onnx.py --model checkpoint.pth --output model.onnx

# 3. Extract constraints
python extract_amp_precision.py --model model_def.py --onnx model.onnx

# 4. Test accuracy
polygraphy run model.onnx --onnxrt --save-outputs ref.json
polygraphy run model.onnx --trt --fp16 \
    --trt-network-postprocess-script apply_amp_constraints.py \
    --load-outputs ref.json

# 5. Build engine
polygraphy convert model.onnx --fp16 \
    --trt-network-postprocess-script apply_amp_constraints.py \
    -o model.engine

# 6. Benchmark
trtexec --loadEngine=model.engine --avgRuns=100
```

## Need More Help?

- Full documentation: `README.md`
- Run example: `./run_example.sh`
- Test suite: `python test_basic.py`
- TensorRT docs: https://docs.nvidia.com/deeplearning/tensorrt/
