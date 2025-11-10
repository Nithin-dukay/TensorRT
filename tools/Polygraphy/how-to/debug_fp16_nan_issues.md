# Debugging FP16 NaN Issues in TensorRT

## Introduction

When running models with FP16 precision in TensorRT, you may encounter NaN (Not a Number) values in the outputs. This guide provides a systematic approach to debugging such issues using Polygraphy.

NaN values in FP16 can occur due to:
- **Numerical overflow/underflow**: FP16 has a smaller dynamic range than FP32 (max ~65,504 vs ~3.4×10³⁸)
- **Invalid operations**: Division by zero, square root of negative numbers, etc.
- **Accumulation errors**: Repeated operations on small values can lead to precision loss
- **Layer fusion side effects**: Optimized fused operations may behave differently than separate operations

## Quick Diagnosis

First, verify that the NaN issue is specific to FP16 by comparing against FP32:

```bash
# Run with FP32 (default)
polygraphy run model.onnx --trt --onnxrt --data-loader-script loader.py --validate

# Run with FP16
polygraphy run model.onnx --trt --fp16 --onnxrt --data-loader-script loader.py --validate --fail-fast
```

If FP32 works but FP16 produces NaNs, continue with this guide.

## Debugging Workflow

### Step 1: Validate Outputs and Identify NaN Locations

Use the `--validate` flag to check for NaN/Inf values:

```bash
polygraphy run model.onnx --trt --fp16 --precision-constraints none \
    --data-loader-script loader.py -v --validate --fail-fast
```

The output will show which tensors contain NaN values. Use `-vv` for more detailed information:

```bash
polygraphy run model.onnx --trt --fp16 --precision-constraints none \
    --data-loader-script loader.py -vv --validate --fail-fast
```

This will display the exact locations of NaN values in the output tensors.

### Step 2: Compare Against ONNX-Runtime (FP32 Reference)

Generate golden outputs using ONNX-Runtime (which runs in FP32 by default):

```bash
# Generate golden outputs
polygraphy run model.onnx --onnxrt \
    --data-loader-script loader.py \
    --save-inputs inputs.json \
    --save-outputs golden_outputs.json
```

Then compare TensorRT FP16 outputs against the golden outputs:

```bash
polygraphy run model.onnx --trt --fp16 --precision-constraints none \
    --load-inputs inputs.json \
    --load-outputs golden_outputs.json \
    --validate
```

### Step 3: Attempt Layer-wise Comparison (If Possible)

Try to identify which layer first introduces NaN values by marking all outputs:

```bash
polygraphy run model.onnx --trt --fp16 --precision-constraints none \
    --trt-outputs mark all \
    --onnxrt --onnx-outputs mark all \
    --data-loader-script loader.py \
    --validate --fail-fast
```

**Important**: This approach may fail with errors like:
```
[E] Error Code 2: Internal Error ([ShapeHostToDeviceCopy 0] requires bool or uint8 I/O 
    but node can not be handled by Myelin. Operation is not supported.)
```

This error occurs because marking all outputs can:
- Disable TensorRT's layer fusion optimizations
- Create incompatibilities with the Myelin optimizer
- Change the execution graph in ways that prevent certain optimizations

**If this fails, proceed to Step 4 for alternative approaches.**

### Step 4: Alternative Debugging Strategies

When `--trt-outputs mark all` fails, use these alternative approaches:

#### Option A: Binary Search with Selective Output Marking

Instead of marking all outputs, selectively mark intermediate outputs to narrow down the problematic layer:

```bash
# First, inspect the model to see available tensors
polygraphy inspect model model.onnx --show layers

# Mark only specific intermediate outputs (replace with actual tensor names)
polygraphy run model.onnx --trt --fp16 --precision-constraints none \
    --trt-outputs output1 intermediate_tensor_1 intermediate_tensor_2 \
    --onnxrt --onnx-outputs mark all \
    --data-loader-script loader.py \
    --validate --fail-fast
```

Use a binary search approach:
1. Mark outputs at the middle of the network
2. If NaN appears, the problem is in the first half; otherwise, it's in the second half
3. Repeat until you narrow down to specific layers

#### Option B: Use Model Reduction

Reduce the model to isolate the problematic section:

```bash
# Step 1: Sanitize and fold constants
polygraphy surgeon sanitize model.onnx -o folded.onnx --fold-constants

# Step 2: Generate layer-wise golden outputs with ONNX-Runtime
polygraphy run folded.onnx --onnxrt \
    --save-inputs inputs.json \
    --onnx-outputs mark all \
    --save-outputs layerwise_golden.json

# Step 3: Combine inputs and outputs for reduction
polygraphy data to-input inputs.json layerwise_golden.json -o layerwise_inputs.json

# Step 4: Use debug reduce to find the minimal failing subgraph
polygraphy debug reduce folded.onnx -o reduced.onnx \
    --mode=bisect \
    --load-inputs layerwise_inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 --precision-constraints none \
        --load-inputs layerwise_inputs.json \
        --validate --fail-fast
```

The reduced model will contain the minimal subgraph that reproduces the NaN issue.

#### Option C: Extract and Test Subgraphs Manually

If you have a hypothesis about which layers might be problematic:

```bash
# Extract a subgraph (replace tensor names with actual values from your model)
polygraphy surgeon extract model.onnx -o subgraph.onnx \
    --inputs input_tensor_name \
    --outputs suspected_output_tensor_name

# Test the subgraph
polygraphy run subgraph.onnx --trt --fp16 --precision-constraints none \
    --onnxrt --validate --fail-fast
```

### Step 5: Apply Precision Constraints

Once you've identified the problematic layer(s), constrain them to FP32:

```bash
# Create a precision constraints script (precision_constraints.py)
cat > precision_constraints.py << 'EOF'
from polygraphy.backend.trt import Profile
import tensorrt as trt

def set_precision_constraints(network):
    """
    Set precision constraints for specific layers.
    """
    for layer_idx in range(network.num_layers):
        layer = network.get_layer(layer_idx)
        
        # Constrain specific layer types to FP32
        # Replace with actual layer names or types that cause NaN
        if "problematic_layer_name" in layer.name:
            layer.precision = trt.DataType.FLOAT
            layer.set_output_type(0, trt.DataType.FLOAT)
            print(f"Constraining layer {layer.name} to FP32")
        
        # Or constrain by layer type
        # if layer.type == trt.LayerType.CONVOLUTION:
        #     layer.precision = trt.DataType.FLOAT
EOF

# Run with precision constraints
polygraphy run model.onnx --trt --fp16 \
    --precision-constraints obey \
    --trt-config-script precision_constraints.py \
    --onnxrt --validate
```

Alternatively, use the `--layer-precisions` flag (if available in your Polygraphy version):

```bash
polygraphy run model.onnx --trt --fp16 \
    --precision-constraints obey \
    --layer-precisions "layer_name:fp32,another_layer:fp32" \
    --onnxrt --validate
```

### Step 6: Iterative Refinement

If constraining specific layers to FP32 doesn't fully resolve the issue:

1. **Expand the constraint scope**: Constrain additional upstream/downstream layers
2. **Check layer fusion**: Some fused operations may need all constituent layers in FP32
3. **Verify input data range**: Ensure input data is properly normalized
4. **Test with different tactics**: Use `--trt-config-script` to disable specific tactics

Example of disabling tactics:

```bash
cat > disable_tactics.py << 'EOF'
import tensorrt as trt

def set_config(config):
    # Disable specific tactics that might cause issues
    # This is a placeholder - actual tactic values depend on your TensorRT version
    config.set_tactic_sources(
        config.get_tactic_sources() & ~(1 << int(trt.TacticSource.CUBLAS))
    )
EOF

polygraphy run model.onnx --trt --fp16 \
    --trt-config-script disable_tactics.py \
    --onnxrt --validate
```

## Common Patterns and Solutions

### Pattern 1: NaN in Softmax/Exponential Operations

**Symptom**: NaN appears in or after Softmax, Exp, or Log operations.

**Solution**: Constrain these operations and their inputs to FP32:

```python
# In precision_constraints.py
if layer.type in [trt.LayerType.SOFTMAX, trt.LayerType.UNARY]:
    if layer.type == trt.LayerType.UNARY:
        # Check if it's an exponential or log operation
        unary_op = layer.get_output(0)
        # Constrain to FP32
    layer.precision = trt.DataType.FLOAT
    layer.set_output_type(0, trt.DataType.FLOAT)
```

### Pattern 2: NaN in Normalization Layers

**Symptom**: NaN appears in or after LayerNorm, BatchNorm, or InstanceNorm.

**Solution**: Constrain normalization layers and their variance calculations to FP32:

```python
if "norm" in layer.name.lower() or layer.type == trt.LayerType.NORMALIZATION:
    layer.precision = trt.DataType.FLOAT
    for i in range(layer.num_outputs):
        layer.set_output_type(i, trt.DataType.FLOAT)
```

### Pattern 3: NaN in Reduction Operations

**Symptom**: NaN appears after Sum, Mean, or other reduction operations.

**Solution**: Constrain reduction operations to FP32 to prevent accumulation errors:

```python
if layer.type == trt.LayerType.REDUCE:
    layer.precision = trt.DataType.FLOAT
    layer.set_output_type(0, trt.DataType.FLOAT)
```

### Pattern 4: NaN Due to Small Intermediate Values

**Symptom**: NaN appears when intermediate values are very small (< 6×10⁻⁸, FP16 subnormal range).

**Solution**: Add epsilon values or constrain the entire problematic branch to FP32.

## Workarounds for Myelin Errors

If you encounter Myelin optimizer errors when marking outputs:

### Workaround 1: Disable Myelin

```bash
# Set environment variable to disable Myelin
export TRT_DISABLE_MYELIN=1

polygraphy run model.onnx --trt --fp16 --precision-constraints none \
    --trt-outputs mark all \
    --onnxrt --onnx-outputs mark all \
    --validate --fail-fast
```

### Workaround 2: Use Older TensorRT Version

Myelin optimizer behavior varies across TensorRT versions. If possible, test with a different version.

### Workaround 3: Build Engine Separately

Build the engine with layer-wise outputs separately, then inspect it:

```bash
# Build engine with all outputs marked
polygraphy convert model.onnx -o model_layerwise.engine \
    --trt --fp16 --precision-constraints none \
    --trt-outputs mark all

# If the above fails, you'll need to use the selective marking approach
# Build engine with selective outputs
polygraphy convert model.onnx -o model_selective.engine \
    --trt --fp16 --precision-constraints none \
    --trt-outputs output1 intermediate_1 intermediate_2

# Run the engine
polygraphy run model_selective.engine --trt \
    --load-inputs inputs.json \
    --save-outputs outputs.json \
    --validate
```

## Best Practices

1. **Start Simple**: Always verify the issue exists by comparing FP32 vs FP16
2. **Use Real Data**: Random data may not trigger the same numerical issues as real inputs
3. **Document Findings**: Keep track of which layers cause NaN and which precision constraints work
4. **Incremental Constraints**: Start by constraining only the problematic layers, not the entire network
5. **Performance Testing**: After fixing NaN issues, measure performance impact of FP32 constraints
6. **Consider Model Retraining**: If too many layers need FP32, consider retraining with better numerical stability

## Troubleshooting

### Issue: `--trt-outputs mark all` causes Myelin error

**Solution**: Use selective output marking (Option A in Step 4) or model reduction (Option B in Step 4).

### Issue: NaN appears only with certain input data

**Solution**: The model may be sensitive to input range. Normalize inputs or use `--precision-constraints obey` with broader FP32 constraints.

### Issue: Constraining layers to FP32 doesn't fix NaN

**Solution**: The issue may be in a fused operation. Try constraining multiple consecutive layers or disabling layer fusion with `--precision-constraints obey`.

### Issue: Performance degradation after fixing NaN

**Solution**: Profile the model to identify which FP32 constraints have the most impact, then experiment with mixed precision strategies.

## See Also

- [Debugging TensorRT Accuracy Issues](./debug_accuracy.md)
- [Working With Reduced Precision](./work_with_reduced_precision.md)
- [Comparing Frameworks](../examples/cli/run/01_comparing_frameworks/)
- [Checking for NaN/Inf](../examples/cli/run/07_checking_nan_inf/)
- [Adding Precision Constraints](../examples/cli/run/08_adding_precision_constraints/)
- [Reducing Failing ONNX Models](../examples/cli/debug/02_reducing_failing_onnx_models/)
