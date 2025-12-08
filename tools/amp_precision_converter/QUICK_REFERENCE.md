# Quick Reference Guide

## TL;DR - Fix Numerical Overflow in 3 Steps

```bash
# 1. Analyze your ONNX model
python amp_to_trt_precision.py --onnx-model model.onnx --output-script trt_precision.py

# 2. Build TensorRT FP16 engine with constraints
polygraphy run model.onnx --trt --fp16 --precision-constraints obey \
    --trt-network-postprocess-script trt_precision.py --save-engine model.engine

# 3. Validate accuracy
polygraphy run model.onnx --onnxrt --trt --fp16 --precision-constraints obey \
    --trt-network-postprocess-script trt_precision.py --atol 1e-2 --rtol 1e-2
```

## Common Use Cases

### Basic Usage
```bash
python amp_to_trt_precision.py \
    --onnx-model model.onnx \
    --output-script trt_precision.py
```

### With Precision Report
```bash
python amp_to_trt_precision.py \
    --onnx-model model.onnx \
    --output-script trt_precision.py \
    --report precision_report.json
```

### Add Custom FP32 Operations
```bash
python amp_to_trt_precision.py \
    --onnx-model model.onnx \
    --output-script trt_precision.py \
    --add-fp32-ops Gelu Swish Mish
```

### Remove Operations from FP32 List (Use with Caution!)
```bash
python amp_to_trt_precision.py \
    --onnx-model model.onnx \
    --output-script trt_precision.py \
    --remove-fp32-ops Sigmoid Tanh
```

## Python API

### Basic
```python
from amp_to_trt_precision import AMPPrecisionAnalyzer

analyzer = AMPPrecisionAnalyzer()
analyzer.analyze_onnx_model("model.onnx")
analyzer.generate_trt_network_script("trt_precision.py")
```

### With Custom Operations
```python
from amp_to_trt_precision import AMPPrecisionAnalyzer

analyzer = AMPPrecisionAnalyzer()
analyzer.add_custom_fp32_ops(['Gelu', 'Swish'])
analyzer.analyze_onnx_model("model.onnx")
analyzer.generate_trt_network_script("trt_precision.py")
analyzer.generate_precision_report("report.json")
```

## Default FP32 Operations

The tool automatically keeps these in FP32:

| Category | Operations |
|----------|-----------|
| **Normalization** | LayerNorm, BatchNorm, InstanceNorm, GroupNorm |
| **Activations** | Softmax, LogSoftmax, Sigmoid, Tanh |
| **Math** | Exp, Log, Sqrt, Pow, Reciprocal |
| **Reductions** | ReduceSum, ReduceMean, ReduceL2 |
| **Attention** | Attention, MultiHeadAttention |

## Precision Constraint Modes

| Mode | Behavior |
|------|----------|
| `obey` | TensorRT **must** respect constraints (recommended) |
| `prefer` | TensorRT **prefers** constraints but may ignore if needed |
| `none` | Constraints are **hints only** |

## Troubleshooting

### Still Getting Numerical Overflow?

1. Check precision report: `--report report.json`
2. Add more operations to FP32: `--add-fp32-ops Add Sub Mul`
3. Use stricter constraints: `--precision-constraints obey`

### Poor Performance?

1. Review how many layers are FP32 in the report
2. Carefully remove non-critical ops: `--remove-fp32-ops Sigmoid`
3. Always validate accuracy after changes

### Build Fails?

1. Verify ONNX model: `polygraphy inspect model model.onnx`
2. Try `prefer` mode: `--precision-constraints prefer`
3. Check TensorRT logs for specific errors

## File Locations

```
tools/amp_precision_converter/
├── amp_to_trt_precision.py      # Main tool
├── README.md                     # Full documentation
├── SOLUTION_SUMMARY.md          # Solution overview
├── QUICK_REFERENCE.md           # This file
└── examples/
    ├── complete_example.py       # Full example
    └── quick_start.py            # API examples
```

## Examples

Run the examples:
```bash
cd examples
python quick_start.py      # See API usage
python complete_example.py # Full workflow
```

## Getting Help

- Full documentation: `README.md`
- Solution overview: `SOLUTION_SUMMARY.md`
- Run tests: `python test_amp_to_trt_precision.py`
- CLI help: `python amp_to_trt_precision.py --help`

## Key Points

✅ Prevents numerical overflow in FP16 conversion  
✅ Maintains performance by allowing safe ops to use FP16  
✅ Easy to use with simple CLI and Python API  
✅ Customizable for your specific model needs  
✅ Works seamlessly with Polygraphy and TensorRT  
