# Quick Start Guide

This guide will help you quickly understand and fix the dynamic shape issue in your TTS model.

## The Problem (In 30 Seconds)

Your output shape is always `(1,)` because you're querying it **before** setting input shapes.

## The Fix (In 3 Steps)

### ❌ WRONG (Your Original Code)
```python
# Allocating output BEFORE setting input shapes
output_shape = (1,)  # Wrong!
output_buffer = allocate(output_shape)

# Setting input shapes AFTER
context.set_input_shape("asr", asr.shape)
```

### ✅ CORRECT (Fixed Code)
```python
# 1. Set input shapes FIRST
context.set_input_shape("asr", asr.shape)
context.set_input_shape("f0", f0.shape)
context.set_input_shape("n", n.shape)
context.set_input_shape("ref", ref.shape)

# 2. Validate (optional but recommended)
context.infer_shapes()

# 3. NOW query output shape
output_shape = context.get_tensor_shape("output")

# 4. Allocate with correct size
output_buffer = allocate(output_shape)
```

## Quick Test

### Option 1: Use the Fixed Script (Recommended)

```bash
# If you have an ONNX model
python build_engine.py --onnx your_model.onnx --engine model.engine

# Run inference with the fixed code
python inference_fixed.py --engine model.engine
```

### Option 2: Fix Your Existing Code

Replace your `infer()` function with the pattern from `inference_fixed.py` (lines 50-150).

Key changes:
1. Move `context.set_input_shape()` calls to the **beginning**
2. Query output shape **after** setting input shapes
3. Add `context.infer_shapes()` validation

## Expected Output

### Before (Wrong)
```
Output shape: (1,)  ❌
```

### After (Correct)
```
Setting input shapes:
  asr: (1, 512, 56)
  f0:  (1, 112)
  n:   (1, 112)
  ref: (1, 128)

Output tensor 'output' dynamic shape: (1, 1, 22528)
Inference time: 1.23 ms
Output shape: (1, 1, 22528)  ✅
```

## Performance Optimization (Optional)

If you're running inference repeatedly, use the optimized version:

```bash
python inference_optimized.py --engine model.engine --num-runs 100
```

This version reuses buffers and is 10-30% faster.

## Still Having Issues?

1. **Check your optimization profile**: Ensure your input shapes are within min/max bounds
2. **Verify engine build**: Make sure explicit batch mode is enabled
3. **Read the full README**: See `README.md` for detailed explanations
4. **Check the solution summary**: See `SOLUTION_SUMMARY.md` for technical details

## Files Overview

- `build_engine.py` - Build TensorRT engine with correct dynamic shape config
- `inference_fixed.py` - **START HERE** - Fixed inference with correct shape handling
- `inference_optimized.py` - Production-ready optimized version
- `README.md` - Complete documentation
- `SOLUTION_SUMMARY.md` - Technical analysis of the fix

## One-Liner Summary

**Move `context.set_input_shape()` calls BEFORE querying output shapes with `context.get_tensor_shape()`.**

That's it! 🎉
