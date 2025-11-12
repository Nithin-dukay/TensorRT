"""
Polygraphy post-processing script to fix normalization layer precision.

This script can be used with Polygraphy's --trt-network-postprocess-script option
to automatically fix FP16 precision issues with normalization layers.

Usage with Polygraphy:
    polygraphy convert model.onnx \\
        --output model.engine \\
        --fp16 \\
        --trt-network-postprocess-script fix_norm_precision_polygraphy.py \\
        --precision-constraints prefer

Usage with Polygraphy run (for testing):
    polygraphy run model.onnx \\
        --trt --fp16 \\
        --onnxrt \\
        --trt-network-postprocess-script fix_norm_precision_polygraphy.py \\
        --precision-constraints prefer \\
        --rtol 1e-3 --atol 1e-3

This fixes GitHub Issue #4373: SigLIP2 FP32 to FP16 conversion accuracy issue.
"""

def postprocess(network):
    """
    Polygraphy post-processing hook to fix normalization layer precision.
    
    This function is called by Polygraphy after the network is parsed but
    before the engine is built. It ensures normalization layers use FP32
    compute precision to avoid accuracy issues in FP16 mode.
    
    Args:
        network: TensorRT INetworkDefinition object
        
    Returns:
        The modified network (required by Polygraphy)
    """
    import tensorrt as trt
    
    print("\n" + "="*70)
    print("Polygraphy Post-Processing: Fixing Normalization Precision")
    print("="*70)
    
    norm_layers_fixed = 0
    other_layers_fixed = 0
    
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        
        # Fix native normalization layers
        if layer.type == trt.LayerType.NORMALIZATION:
            # Force FP32 compute precision
            layer.compute_precision = trt.DataType.FLOAT
            print(f"  ✓ Fixed normalization layer: {layer.name}")
            norm_layers_fixed += 1
            
        # Fix layers with "norm" in the name (may be plugin-based or other types)
        elif "norm" in layer.name.lower() or "layernorm" in layer.name.lower():
            # Force FP32 precision for the entire layer
            layer.precision = trt.DataType.FLOAT
            for j in range(layer.num_outputs):
                layer.set_output_type(j, trt.DataType.FLOAT)
            print(f"  ✓ Fixed layer by name: {layer.name} (type: {layer.type})")
            other_layers_fixed += 1
    
    total_fixed = norm_layers_fixed + other_layers_fixed
    print(f"\nFixed {total_fixed} layers:")
    print(f"  - Normalization layers: {norm_layers_fixed}")
    print(f"  - Other norm-related layers: {other_layers_fixed}")
    
    if total_fixed == 0:
        print("\nWARNING: No normalization layers found!")
        print("This may be expected for some models, or normalization may be")
        print("implemented differently (e.g., as a sequence of elementwise ops).")
    
    print("="*70 + "\n")
    
    return network
