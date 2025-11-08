# Solution for GitHub Issue #4461: ConvNet FP8 Support

## Problem Analysis

The issue reports that when using FP8 quantization with ModelOpt (mtq) on Conv+BatchNorm layers:
1. Conv+BN cannot be fused with ReLU
2. Conv+BN kernel output type is always FP32, making it very slow (slower than FP16 and INT8)

## Root Cause

The problem occurs because the FP8 quantization configuration in the user's code is missing the `trt_high_precision_dtype` parameter. Without this parameter, TensorRT defaults to FP32 for the high-precision accumulation and output, which defeats the purpose of FP8 quantization.

## Solution

### 1. Update the FP8 Configuration

The user needs to add the `trt_high_precision_dtype` parameter to their quantization configuration. Here's the corrected code:

```python
import torch
import torchvision
import modelopt.torch.quantization as mtq

_default_disabled_quantizer_cfg = {
    "nn.BatchNorm1d": {"*": {"enable": False}},
    "nn.BatchNorm2d": {"*": {"enable": False}},
    "nn.BatchNorm3d": {"*": {"enable": False}},
    "nn.LeakyReLU": {"*": {"enable": False}},
    "*lm_head*": {"enable": False},
    "*proj_out.*": {"enable": False},
    "*block_sparse_moe.gate*": {"enable": False},
    "*router*": {"enable": False},
    "*mlp.gate.*": {"enable": False},
    "*mlp.shared_expert_gate.*": {"enable": False},
    "*output_layer*": {"enable": False},
    "output.*": {"enable": False},
    "default": {"enable": False},
}

# CORRECTED FP8 Configuration with trt_high_precision_dtype
FP8_DEFAULT_CFG = {
    "quant_cfg": {
        "*weight_quantizer": {
            "num_bits": (4, 3), 
            "axis": None,
            "trt_high_precision_dtype": "Half"  # ADD THIS LINE - Use "Half" for FP16 or "BFloat16" for BF16
        },
        "*input_quantizer": {
            "num_bits": (4, 3), 
            "axis": None,
            "trt_high_precision_dtype": "Half"  # ADD THIS LINE
        },
        "*output_quantizer": {"enable": False},
        **_default_disabled_quantizer_cfg,
    },
    "algorithm": "max",
}

def calib_loop():
    for _ in range(10):
        model(torch.randn(16, 3, 224, 224, device='cuda'))

dynamic_axes = {'input': {0: 'batch'}, 'output': {0: 'batch'}}
model = torchvision.models.resnet18(pretrained=True).cuda()
mtq.quantize(model, FP8_DEFAULT_CFG, forward_loop=calib_loop)
data = torch.randn(16, 3, 224, 224, device='cuda')
model.forward(data)

def generate_fp8_scales(unet):
    # temporary solution due to a known bug in torch.onnx._dynamo_export
    for _, module in unet.named_modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Conv2d)):
            module.input_quantizer._num_bits = 8
            module.weight_quantizer._num_bits = 8
            module.input_quantizer._amax = (module.input_quantizer._amax * 127) / 448.0
            module.weight_quantizer._amax = (module.weight_quantizer._amax * 127) / 448.0

generate_fp8_scales(model)

torch.onnx.export(
    model,
    data,
    'resnet18_fp8.onnx',
    opset_version=17,
    do_constant_folding=True
)
```

### 2. Configuration Options

You have three options for `trt_high_precision_dtype`:

1. **"Half" (FP16)** - Recommended for most GPUs (Ada, Hopper)
   - Best balance of performance and accuracy
   - Widely supported

2. **"BFloat16"** - Good for newer architectures
   - Better numerical stability than FP16
   - Supported on Ampere and newer

3. **"Float" (FP32)** - Not recommended for performance
   - Only use if accuracy is critical and performance is not

### 3. Additional Optimizations

For better Conv+BN fusion, consider:

```python
# Enable output quantization for better fusion
FP8_OPTIMIZED_CFG = {
    "quant_cfg": {
        "*weight_quantizer": {
            "num_bits": (4, 3), 
            "axis": None,
            "trt_high_precision_dtype": "Half"
        },
        "*input_quantizer": {
            "num_bits": (4, 3), 
            "axis": None,
            "trt_high_precision_dtype": "Half"
        },
        # Enable output quantizer for Conv layers to allow better fusion
        "*output_quantizer": {
            "num_bits": (4, 3),
            "axis": None,
            "trt_high_precision_dtype": "Half",
            "enable": True  # Enable for Conv layers
        },
        **_default_disabled_quantizer_cfg,
    },
    "algorithm": "max",
}
```

### 4. Verification

After applying the fix, verify the output types in your ONNX model:

```python
import onnx
import onnx_graphsurgeon as gs

# Load and inspect the ONNX model
onnx_model = onnx.load('resnet18_fp8.onnx')
graph = gs.import_onnx(onnx_model)

# Check Conv layer outputs
for node in graph.nodes:
    if node.op == 'Conv':
        print(f"Conv node: {node.name}")
        for output in node.outputs:
            print(f"  Output dtype: {output.dtype}")
            # Should be FLOAT16 or BFLOAT16, not FLOAT32
```

## Expected Performance Improvement

With the corrected configuration:
- Conv+BN layers will output FP16/BF16 instead of FP32
- Better fusion opportunities with ReLU and other activations
- Performance should be comparable to or better than INT8
- Significant speedup compared to the original FP32 output configuration

## Reference Implementation

See the working implementation in TensorRT OSS:
- File: `demo/Diffusion/demo_diffusion/utils_modelopt.py`
- Configurations: `SD_FP8_FP16_DEFAULT_CONFIG`, `SD_FP8_BF16_DEFAULT_CONFIG`

## Hardware Requirements

FP8 quantization requires:
- NVIDIA GPU with compute capability >= 8.9 (Ada Lovelace or Hopper architecture)
- TensorRT 8.6 or later
- CUDA 11.8 or later

## Additional Notes

1. **BatchNorm Fusion**: BatchNorm layers are typically fused into Conv layers during TensorRT engine building. The quantization should be applied after this fusion conceptually happens.

2. **Calibration**: Ensure you run sufficient calibration steps (the example uses 10, but 32-128 steps may give better results for production).

3. **ONNX Export**: The `generate_fp8_scales` function is a workaround for a known PyTorch ONNX export bug. Keep this in your code.

4. **Layer-wise Configuration**: You can selectively enable/disable quantization for specific layers if needed:

```python
FP8_SELECTIVE_CFG = {
    "quant_cfg": {
        # Quantize all Conv2d layers
        "*conv*weight_quantizer": {
            "num_bits": (4, 3), 
            "axis": None,
            "trt_high_precision_dtype": "Half"
        },
        "*conv*input_quantizer": {
            "num_bits": (4, 3), 
            "axis": None,
            "trt_high_precision_dtype": "Half"
        },
        # Disable specific layers if needed
        "*layer4*": {"enable": False},
        **_default_disabled_quantizer_cfg,
    },
    "algorithm": "max",
}
```

## Testing

To verify the fix works:

```python
# Build TensorRT engine and check layer precisions
import tensorrt as trt

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
with open('resnet18_fp8.onnx', 'rb') as f, \
     trt.Builder(TRT_LOGGER) as builder, \
     trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH as flag, \
     builder.create_network(flag) as network, \
     trt.OnnxParser(network, TRT_LOGGER) as parser:
    
    parser.parse(f.read())
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP16)  # Enable FP16
    
    # Build engine
    engine = builder.build_serialized_network(network, config)
    
    # Inspect layer precisions
    # Conv layers should now use FP16/FP8, not FP32
```

## Conclusion

The key fix is adding `"trt_high_precision_dtype": "Half"` (or `"BFloat16"`) to the quantizer configurations. This ensures that Conv+BN layers output FP16/BF16 instead of FP32, enabling proper fusion and achieving the expected FP8 performance benefits.
