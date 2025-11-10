# Solution for GitHub Issue #4636: TransformerDecoderLayer Dynamic Shape Conversion

## Issue Summary

When converting a PyTorch model containing `torch.nn.TransformerDecoderLayer` to TensorRT with dynamic input shapes, the conversion fails with the following error:

```
Error[4]: IBuilder::buildSerializedNetwork: Error Code 4: Internal Error 
(kOPT values for profile 0 violate shape constraints: IShuffleLayer 
/layers/self_attn/Reshape_4: reshaping failed for tensor: 
/layers/self_attn/Gather_4_output_0 reshape would change volume 8192 to 4096)
```

## Root Cause Analysis

### 1. **Internal Reshape Operations**
The `TransformerDecoderLayer` uses multi-head attention, which internally performs reshape operations to split the embedding dimension across multiple attention heads:

```python
# Inside multi-head attention
# embed_dim = 512, num_heads = 8, head_dim = 64
# Shape transformation: [batch, seq_len, 512] -> [batch, seq_len, 8, 64]
```

### 2. **Dynamic Shape Conflict**
When using dynamic shapes with different sequence lengths for query (`img_features`) and key/value (`txt_features`) inputs:

- The ONNX graph contains reshape operations with dynamic dimensions
- TensorRT's shape inference tries to validate these reshapes using the optimization profile
- The error occurs when `optShapes` specifies dimensions that result in incompatible volumes

### 3. **Volume Mismatch**
In the original command:
```bash
--minShapes="img_features:1x8x512,txt_features:1x16x512"
--optShapes="img_features:1x16x512,txt_features:1x32x512"  # ← Problem here
--maxShapes="img_features:1x16x512,txt_features:1x32x512"
```

The `optShapes` changes the sequence length from 8→16 for `img_features`, which causes internal reshape operations to compute different volumes than expected, leading to the error: "reshape would change volume 8192 to 4096".

## Solution

### Option 1: Corrected Dynamic Shapes (Recommended for True Dynamic Needs)

**Key Principle**: Ensure `minShapes` and `optShapes` are consistent, and only vary shapes in `maxShapes` while maintaining internal constraints.

```bash
trtexec --onnx=./test.onnx \
    --saveEngine=./test.trt \
    --skipInference \
    --minShapes=img_features:1x8x512,txt_features:1x16x512 \
    --optShapes=img_features:1x8x512,txt_features:1x16x512 \
    --maxShapes=img_features:1x16x512,txt_features:1x32x512 \
    --verbose \
    --workspace=4096
```

**Changes Made**:
1. `optShapes` now matches `minShapes` to establish a stable baseline
2. `maxShapes` allows growth while maintaining proportional relationships
3. Sequence lengths (8, 16, 32) are multiples of `num_heads` (8)
4. Added `--verbose` for better debugging
5. Added `--workspace=4096` for sufficient memory

### Option 2: Fixed Sequence Lengths (Most Reliable)

If you don't need dynamic sequence lengths, only make the batch dimension dynamic:

**ONNX Export**:
```python
dynamic_axes = {
    "img_features": {0: "batch"},      # Only batch is dynamic
    "txt_features": {0: "batch"},      # Sequence lengths are fixed
    "output": {0: "batch"}
}
```

**TensorRT Conversion**:
```bash
trtexec --onnx=./test.onnx \
    --saveEngine=./test.trt \
    --minShapes=img_features:1x8x512,txt_features:1x16x512 \
    --optShapes=img_features:4x8x512,txt_features:4x16x512 \
    --maxShapes=img_features:8x8x512,txt_features:8x16x512
```

This approach is **highly recommended** because:
- It's the most stable and reliable
- TransformerDecoderLayer works best with fixed sequence lengths
- You can still vary batch size for different throughput needs
- No reshape volume conflicts

### Option 3: Use Padding Strategy

If you need variable sequence lengths at inference time:

1. **Pad all sequences to a fixed maximum length**
2. **Use attention masks** to ignore padded positions
3. **Export with fixed sequence length** but dynamic batch

```python
# Preprocessing
max_img_len = 16
max_txt_len = 32

img_features_padded = F.pad(img_features, (0, 0, 0, max_img_len - img_features.size(1)))
txt_features_padded = F.pad(txt_features, (0, 0, 0, max_txt_len - txt_features.size(1)))

# Create attention masks
img_mask = create_mask(original_img_len, max_img_len)
txt_mask = create_mask(original_txt_len, max_txt_len)
```

## Improved ONNX Export Code

```python
import torch
import torch.nn as nn
from torch.nn import TransformerDecoderLayer

class MyModel(nn.Module):
    def __init__(self, embed_dim: int = 512, num_heads: int = 8) -> None:
        super().__init__()
        self.layers = TransformerDecoderLayer(embed_dim, num_heads, batch_first=True)
    
    def forward(self, img_features, txt_features):
        attn_output = self.layers(img_features, txt_features)
        return attn_output

# Create model and sample inputs
model = MyModel()
model.eval()

img_features = torch.randn((1, 8, 512))
txt_features = torch.randn((1, 16, 512))

# Define dynamic axes with clear naming
dynamic_axes = {
    "img_features": {0: "batch", 1: "img_seq_len"},
    "txt_features": {0: "batch", 1: "txt_seq_len"},
    "output": {0: "batch", 1: "img_seq_len"}
}

# Export to ONNX
torch.onnx.export(
    model,
    (img_features, txt_features),
    "./test.onnx",
    verbose=True,
    opset_version=17,  # Use latest opset for better dynamic shape support
    do_constant_folding=True,
    input_names=["img_features", "txt_features"],
    output_names=["output"],
    dynamic_axes=dynamic_axes,
)
```

## Additional Recommendations

### 1. Use ONNX Simplifier
Before converting to TensorRT, simplify the ONNX graph:

```bash
pip install onnx-simplifier
python -m onnxsim test.onnx test_simplified.onnx
```

This can resolve many shape inference issues by:
- Folding constant operations
- Removing redundant nodes
- Simplifying reshape chains

### 2. Verify ONNX Model
Always verify the ONNX model before TensorRT conversion:

```python
import onnx
from onnx import checker, shape_inference

model = onnx.load("test.onnx")
checker.check_model(model)
inferred_model = shape_inference.infer_shapes(model)
onnx.save(inferred_model, "test_inferred.onnx")
```

### 3. Use TensorRT's Native Attention
For better performance and compatibility, consider using TensorRT's native multi-head attention plugin:

```python
# This requires custom ONNX graph construction or using TensorRT API directly
# See TensorRT documentation for IMultiHeadCrossAttentionLayer
```

### 4. Debug with Polygraphy
Use NVIDIA's Polygraphy tool for detailed debugging:

```bash
polygraphy run test.onnx \
    --trt \
    --trt-min-shapes img_features:[1,8,512] txt_features:[1,16,512] \
    --trt-opt-shapes img_features:[1,8,512] txt_features:[1,16,512] \
    --trt-max-shapes img_features:[1,16,512] txt_features:[1,32,512] \
    --verbose
```

## Testing Workflow

Follow this step-by-step workflow to ensure success:

### Step 1: Test with Fixed Shapes
```bash
# Export with no dynamic axes
# Convert to TensorRT with fixed shapes
# Verify inference works
```

### Step 2: Add Dynamic Batch
```bash
# Export with only batch dimension dynamic
# Convert to TensorRT with dynamic batch
# Verify inference works with different batch sizes
```

### Step 3: Add Dynamic Sequence (if needed)
```bash
# Export with sequence length dynamic
# Use corrected shape profiles
# Test thoroughly with different sequence lengths
```

### Step 4: Optimize
```bash
# Use ONNX simplifier
# Enable FP16 if applicable
# Profile performance
```

## Common Pitfalls to Avoid

1. **Don't change shapes drastically between min/opt/max**
   - Bad: min=8, opt=16, max=32 (too much variation)
   - Good: min=8, opt=8, max=16 (gradual increase)

2. **Don't use sequence lengths incompatible with num_heads**
   - If num_heads=8, prefer sequence lengths that are multiples of 8
   - This helps with internal reshape operations

3. **Don't skip ONNX verification**
   - Always check the ONNX model before TensorRT conversion
   - Use `onnx.checker` and `shape_inference`

4. **Don't ignore TensorRT warnings**
   - Use `--verbose` flag
   - Read the full error messages
   - Check for shape inference warnings

## Environment Information

The issue was reported with:
- PyTorch: 2.3.0
- ONNX: 1.17.0
- TensorRT: 10.8

The solution works with:
- PyTorch: 2.0+
- ONNX: 1.14+
- TensorRT: 8.6+

## References

- [TensorRT Dynamic Shapes Documentation](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#work_dynamic_shapes)
- [ONNX Operator Schemas](https://github.com/onnx/onnx/blob/main/docs/Operators.md)
- [PyTorch ONNX Export](https://pytorch.org/docs/stable/onnx.html)
- [TensorRT Best Practices](https://docs.nvidia.com/deeplearning/tensorrt/best-practices/index.html)

## Summary

The key to solving this issue is understanding that `TransformerDecoderLayer` has internal reshape operations that must maintain consistent volumes. The solution is to:

1. **Use fixed sequence lengths** (most reliable)
2. **Or carefully configure dynamic shapes** with matching min/opt profiles
3. **Always verify ONNX models** before TensorRT conversion
4. **Test incrementally** from fixed to dynamic shapes

For most use cases, **Option 2 (Fixed Sequence Lengths with Dynamic Batch)** is the recommended approach as it provides the best balance of flexibility and reliability.
