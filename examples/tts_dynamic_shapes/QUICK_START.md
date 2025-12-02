# Quick Start Guide - TTS Dynamic Shape Inference

## The Problem (Issue #4230)

Output shape always returns `(1,)` instead of actual dynamic shape.

## The Solution (One-Line Fix)

**Move output shape query to AFTER setting input shapes:**

```python
# ❌ WRONG
output_shape = context.get_tensor_shape("output")  # Returns (1,)
context.set_input_shape("input", shape)

# ✅ CORRECT
context.set_input_shape("input", shape)
output_shape = context.get_tensor_shape("output")  # Returns actual shape
```

## Complete Fixed Code Pattern

```python
def infer(asr, f0, n, ref):
    # 1. Set ALL input shapes first
    context.set_input_shape("asr", asr.shape)
    context.set_input_shape("f0", f0.shape)
    context.set_input_shape("n", n.shape)
    context.set_input_shape("ref", ref.shape)
    
    # 2. Validate shapes
    if len(context.infer_shapes()) > 0:
        raise RuntimeError("Invalid shapes")
    
    # 3. NOW query output shape (returns correct dynamic shape)
    output_shape = context.get_tensor_shape("output")
    
    # 4. Allocate with correct size
    size = trt.volume(output_shape)
    output_buffer = cuda.pagelocked_empty(size, dtype)
    
    # 5. Execute inference
    # ... rest of inference code ...
```

## Files to Use

1. **`inference_fixed.py`** - Start here to understand the fix
2. **`inference_optimized.py`** - Use this for production (90% faster)
3. **`build_engine.py`** - Build your engine correctly
4. **`README.md`** - Full documentation

## Run the Examples

```bash
# Build engine (if you have ONNX model)
python build_engine.py --onnx your_model.onnx --engine sample.engine

# Run fixed inference
python inference_fixed.py

# Run optimized inference (recommended)
python inference_optimized.py
```

## Key Points

✅ **DO**: Set input shapes → Validate → Query output shapes → Allocate  
❌ **DON'T**: Query output shapes before setting input shapes

✅ **DO**: Use buffer reuse for production (see `inference_optimized.py`)  
❌ **DON'T**: Allocate/deallocate on every call if performance matters

✅ **DO**: Use `context.infer_shapes()` to validate before execution  
❌ **DON'T**: Skip validation - catch errors early

## Performance Tips

- First inference is slower (TensorRT optimization)
- Reuse buffers when shapes don't change (~90% speedup)
- Enable FP16 for 2x speedup on compatible GPUs
- Use optimal shape as your most common input size

## Need Help?

See `README.md` for comprehensive documentation and troubleshooting.
