#!/usr/bin/env python3
"""
Demonstration of the bug reported in GitHub Issue #4668.

This script shows how the old implementation could incorrectly detect the axis
when weight dimensions have the same size, leading to TensorRT rejecting INT8
quantization for ConvTranspose3D.
"""

def simulate_old_axis_detection(weight_shape, quantization_axis):
    """
    Simulates the old (buggy) axis detection logic.
    
    Args:
        weight_shape: Shape of the weight tensor
        quantization_axis: The intended quantization axis
    
    Returns:
        detected_axis: The axis detected by the old implementation
    """
    print(f"\nWeight shape: {weight_shape}")
    print(f"Intended quantization axis: {quantization_axis}")
    
    # Simulate amax shape after reduction
    # For per-channel quantization, all dimensions except the quantization axis become 1
    amax_shape = [1 if i != quantization_axis else weight_shape[i] 
                  for i in range(len(weight_shape))]
    print(f"Amax shape: {amax_shape}")
    
    # Simulate squeezing
    squeezed_size = weight_shape[quantization_axis]
    print(f"Squeezed amax size: {squeezed_size}")
    
    # Old implementation: find the first occurrence of squeezed_size in weight_shape
    try:
        detected_axis = weight_shape.index(squeezed_size)
        print(f"Detected axis (old): {detected_axis}")
        
        if detected_axis != quantization_axis:
            print(f"❌ BUG! Detected axis {detected_axis} != intended axis {quantization_axis}")
            print(f"   This causes TensorRT to reject INT8 quantization!")
            return detected_axis, False
        else:
            print(f"✓ Correct axis detected")
            return detected_axis, True
    except ValueError:
        print(f"❌ ERROR! Could not find {squeezed_size} in weight shape")
        return None, False


def simulate_new_axis_detection(weight_shape, quantization_axis):
    """
    Simulates the new (fixed) axis detection logic.
    
    Args:
        weight_shape: Shape of the weight tensor
        quantization_axis: The intended quantization axis
    
    Returns:
        detected_axis: The axis detected by the new implementation
    """
    # Simulate amax shape after reduction
    amax_shape = [1 if i != quantization_axis else weight_shape[i] 
                  for i in range(len(weight_shape))]
    
    # New implementation: find the non-singleton dimension
    detected_axis = None
    for i, dim_size in enumerate(amax_shape):
        if dim_size != 1:
            if detected_axis is not None:
                print(f"❌ ERROR! Multiple non-singleton dimensions")
                return None, False
            detected_axis = i
    
    print(f"Detected axis (new): {detected_axis}")
    
    if detected_axis != quantization_axis:
        print(f"❌ BUG! Detected axis {detected_axis} != intended axis {quantization_axis}")
        return detected_axis, False
    else:
        print(f"✓ Correct axis detected")
        return detected_axis, True


def main():
    print("=" * 80)
    print("Demonstration of GitHub Issue #4668")
    print("ConvTranspose3D Quantization Bug")
    print("=" * 80)
    
    print("\n" + "=" * 80)
    print("Scenario 1: ConvTranspose3D with same in_channels and out_channels")
    print("=" * 80)
    print("\nThis is a common case in autoencoders and U-Net architectures.")
    
    # ConvTranspose3D weight shape: [in_channels, out_channels, D, H, W]
    # Quantization should be per output channel (axis=1)
    weight_shape_1 = [16, 16, 3, 3, 3]  # in=16, out=16, kernel=3x3x3
    intended_axis_1 = 1  # Per output channel
    
    print("\n--- Old Implementation ---")
    old_axis_1, old_ok_1 = simulate_old_axis_detection(weight_shape_1, intended_axis_1)
    
    print("\n--- New Implementation ---")
    new_axis_1, new_ok_1 = simulate_new_axis_detection(weight_shape_1, intended_axis_1)
    
    print("\n" + "=" * 80)
    print("Scenario 2: ConvTranspose3D where out_channels matches kernel size")
    print("=" * 80)
    print("\nThis can happen in upsampling layers with few output channels.")
    
    weight_shape_2 = [8, 3, 3, 3, 3]  # in=8, out=3, kernel=3x3x3
    intended_axis_2 = 1  # Per output channel
    
    print("\n--- Old Implementation ---")
    old_axis_2, old_ok_2 = simulate_old_axis_detection(weight_shape_2, intended_axis_2)
    
    print("\n--- New Implementation ---")
    new_axis_2, new_ok_2 = simulate_new_axis_detection(weight_shape_2, intended_axis_2)
    
    print("\n" + "=" * 80)
    print("Scenario 3: Regular Conv3D (should work in both implementations)")
    print("=" * 80)
    print("\nConv3D uses axis=0 for per-channel quantization.")
    
    # Conv3D weight shape: [out_channels, in_channels, D, H, W]
    weight_shape_3 = [32, 16, 3, 3, 3]  # out=32, in=16, kernel=3x3x3
    intended_axis_3 = 0  # Per output channel
    
    print("\n--- Old Implementation ---")
    old_axis_3, old_ok_3 = simulate_old_axis_detection(weight_shape_3, intended_axis_3)
    
    print("\n--- New Implementation ---")
    new_axis_3, new_ok_3 = simulate_new_axis_detection(weight_shape_3, intended_axis_3)
    
    print("\n" + "=" * 80)
    print("Summary")
    print("=" * 80)
    
    scenarios = [
        ("ConvTranspose3D (same channels)", old_ok_1, new_ok_1),
        ("ConvTranspose3D (out=kernel)", old_ok_2, new_ok_2),
        ("Conv3D (baseline)", old_ok_3, new_ok_3),
    ]
    
    print("\n{:<35} {:<20} {:<20}".format("Scenario", "Old Implementation", "New Implementation"))
    print("-" * 80)
    for name, old_ok, new_ok in scenarios:
        old_status = "✓ Correct" if old_ok else "✗ WRONG"
        new_status = "✓ Correct" if new_ok else "✗ WRONG"
        print("{:<35} {:<20} {:<20}".format(name, old_status, new_status))
    
    print("\n" + "=" * 80)
    print("Impact")
    print("=" * 80)
    print("\nWhen the axis is incorrectly detected:")
    print("  1. ONNX export creates Q/DQ nodes with wrong axis parameter")
    print("  2. TensorRT sees mismatched quantization axis")
    print("  3. TensorRT rejects INT8 and falls back to FP16")
    print("  4. Inference is slower (11ms vs 9ms in the reported issue)")
    print("\nWith the fix:")
    print("  ✓ Axis is always correctly detected")
    print("  ✓ TensorRT accepts INT8 quantization")
    print("  ✓ Inference is faster and consistent")
    
    return 0


if __name__ == "__main__":
    exit(main())
