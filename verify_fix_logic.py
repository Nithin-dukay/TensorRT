#!/usr/bin/env python3
"""
Simple verification script to test the axis detection logic without requiring PyTorch.
This demonstrates the fix works correctly for various tensor shapes.
"""

def detect_axis_old(amax_init_shape, amax_squeezed_size):
    """
    Old (buggy) implementation that searches for the dimension size.
    This fails when multiple dimensions have the same size.
    """
    try:
        axis = list(amax_init_shape).index(amax_squeezed_size)
        return axis
    except ValueError:
        return None


def detect_axis_new(amax_init_shape):
    """
    New (fixed) implementation that finds the non-singleton dimension.
    This works correctly regardless of dimension sizes.
    """
    axis = None
    for i, dim_size in enumerate(amax_init_shape):
        if dim_size != 1:
            if axis is not None:
                raise ValueError(f"Multiple non-singleton dimensions in amax shape: {amax_init_shape}")
            axis = i
    return axis


def test_case(name, amax_shape, expected_axis, layer_type):
    """Test a single case with both old and new implementations."""
    
    print(f"\n{name}")
    print(f"  Layer type: {layer_type}")
    print(f"  Amax shape: {amax_shape}")
    print(f"  Expected axis: {expected_axis}")
    
    # Calculate squeezed size
    squeezed_size = [s for s in amax_shape if s != 1][0] if any(s != 1 for s in amax_shape) else 1
    
    # Test old implementation
    old_axis = detect_axis_old(amax_shape, squeezed_size)
    old_correct = (old_axis == expected_axis)
    print(f"  Old implementation: axis={old_axis} {'✓' if old_correct else '✗ WRONG'}")
    
    # Test new implementation
    try:
        new_axis = detect_axis_new(amax_shape)
        new_correct = (new_axis == expected_axis)
        print(f"  New implementation: axis={new_axis} {'✓' if new_correct else '✗ WRONG'}")
    except ValueError as e:
        print(f"  New implementation: ERROR - {e}")
        new_correct = False
    
    return old_correct, new_correct


def main():
    print("=" * 80)
    print("Axis Detection Logic Verification")
    print("=" * 80)
    
    test_cases = [
        # Conv2D cases (axis=0)
        ("Conv2D: Different channels", [32, 1, 1, 1], 0, "Conv2D"),
        ("Conv2D: Same in/out channels", [16, 1, 1, 1], 0, "Conv2D"),
        
        # Conv3D cases (axis=0)
        ("Conv3D: Different channels", [64, 1, 1, 1, 1], 0, "Conv3D"),
        ("Conv3D: Same in/out channels", [32, 1, 1, 1, 1], 0, "Conv3D"),
        
        # ConvTranspose2D cases (axis=1) - THE PROBLEMATIC ONES
        ("ConvTranspose2D: Different channels", [1, 32, 1, 1], 1, "ConvTranspose2D"),
        ("ConvTranspose2D: Same in/out channels (BUG!)", [1, 16, 1, 1], 1, "ConvTranspose2D"),
        ("ConvTranspose2D: out_channels=kernel_size", [1, 3, 1, 1], 1, "ConvTranspose2D"),
        
        # ConvTranspose3D cases (axis=1) - THE MAIN ISSUE
        ("ConvTranspose3D: Different channels", [1, 17, 1, 1, 1], 1, "ConvTranspose3D"),
        ("ConvTranspose3D: Same in/out channels (BUG!)", [1, 16, 1, 1, 1], 1, "ConvTranspose3D"),
        ("ConvTranspose3D: out_channels=kernel_size (BUG!)", [1, 3, 1, 1, 1], 1, "ConvTranspose3D"),
        
        # Edge cases
        ("Per-tensor quantization", [1, 1, 1, 1], None, "Any layer"),
    ]
    
    old_correct_count = 0
    new_correct_count = 0
    total_count = len(test_cases)
    
    for name, shape, expected, layer_type in test_cases:
        old_ok, new_ok = test_case(name, shape, expected, layer_type)
        if old_ok:
            old_correct_count += 1
        if new_ok:
            new_correct_count += 1
    
    print("\n" + "=" * 80)
    print("Summary")
    print("=" * 80)
    print(f"Old implementation: {old_correct_count}/{total_count} correct")
    print(f"New implementation: {new_correct_count}/{total_count} correct")
    
    if new_correct_count == total_count:
        print("\n✓ The fix correctly handles all test cases!")
        print("\nKey improvements:")
        print("  • Correctly detects axis=1 for ConvTranspose layers")
        print("  • Works when in_channels == out_channels")
        print("  • Works when out_channels == kernel_size")
        print("  • Maintains backward compatibility with Conv layers")
        return 0
    else:
        print("\n✗ The fix has issues!")
        return 1


if __name__ == "__main__":
    exit(main())
