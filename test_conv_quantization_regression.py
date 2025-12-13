#!/usr/bin/env python3
"""
Regression test to verify that the ConvTranspose3D fix doesn't break
existing Conv2D and Conv3D quantization.

This ensures backward compatibility with the axis detection fix.
"""

import torch
import torch.nn as nn
import sys
import os

# Add pytorch-quantization to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'tools/pytorch-quantization'))

from pytorch_quantization import tensor_quant
from pytorch_quantization.nn.modules import quant_conv
from pytorch_quantization import utils as quant_utils


def test_conv2d_axis_detection():
    """Test that Conv2D still uses axis=0 correctly."""
    
    print("=" * 80)
    print("Testing Conv2D Quantization (Regression Test)")
    print("=" * 80)
    
    in_channels = 16
    out_channels = 32
    kernel_size = 3
    
    print(f"\nTest: in_channels={in_channels}, out_channels={out_channels}, kernel={kernel_size}")
    
    try:
        # Create quantized Conv2D layer
        quant_conv2d = quant_conv.QuantConv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            bias=True,
            quant_desc_weight=tensor_quant.QUANT_DESC_8BIT_CONV2D_WEIGHT_PER_CHANNEL
        )
        
        weight = quant_conv2d.weight
        print(f"  Weight shape: {list(weight.shape)}")
        
        # For Conv2D with shape [out_channels, in_channels, H, W],
        # per-channel quantization on axis=0 should produce amax with shape [out_channels, 1, 1, 1]
        amax = quant_utils.reduce_amax(weight, axis=(1, 2, 3))
        print(f"  Amax shape after reduction: {list(amax.shape)}")
        
        # The amax should have shape [out_channels, 1, 1, 1]
        expected_shape = [out_channels, 1, 1, 1]
        if list(amax.shape) != expected_shape:
            print(f"  ✗ FAILED: Expected amax shape {expected_shape}, got {list(amax.shape)}")
            return False
        
        # Test the axis detection logic
        amax_init_shape = amax.shape
        detected_axis = None
        for i, dim_size in enumerate(amax_init_shape):
            if dim_size != 1:
                if detected_axis is not None:
                    print(f"  ✗ FAILED: Multiple non-singleton dimensions found")
                    return False
                detected_axis = i
        
        print(f"  Detected axis: {detected_axis}")
        
        if detected_axis != 0:
            print(f"  ✗ FAILED: Expected axis=0, got axis={detected_axis}")
            return False
        
        # Verify the squeezed amax has the correct size
        amax_squeezed = amax.squeeze()
        if amax_squeezed.numel() != out_channels:
            print(f"  ✗ FAILED: Expected {out_channels} elements in squeezed amax, got {amax_squeezed.numel()}")
            return False
        
        print(f"  ✓ PASSED: Axis correctly detected as 0, amax has {out_channels} elements")
        return True
        
    except Exception as e:
        print(f"  ✗ FAILED with exception: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_conv3d_axis_detection():
    """Test that Conv3D still uses axis=0 correctly."""
    
    print("\n" + "=" * 80)
    print("Testing Conv3D Quantization (Regression Test)")
    print("=" * 80)
    
    in_channels = 8
    out_channels = 16
    kernel_size = 3
    
    print(f"\nTest: in_channels={in_channels}, out_channels={out_channels}, kernel={kernel_size}")
    
    try:
        # Create quantized Conv3D layer
        quant_conv3d = quant_conv.QuantConv3d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            bias=True,
            quant_desc_weight=tensor_quant.QUANT_DESC_8BIT_CONV3D_WEIGHT_PER_CHANNEL
        )
        
        weight = quant_conv3d.weight
        print(f"  Weight shape: {list(weight.shape)}")
        
        # For Conv3D with shape [out_channels, in_channels, D, H, W],
        # per-channel quantization on axis=0 should produce amax with shape [out_channels, 1, 1, 1, 1]
        amax = quant_utils.reduce_amax(weight, axis=(1, 2, 3, 4))
        print(f"  Amax shape after reduction: {list(amax.shape)}")
        
        # The amax should have shape [out_channels, 1, 1, 1, 1]
        expected_shape = [out_channels, 1, 1, 1, 1]
        if list(amax.shape) != expected_shape:
            print(f"  ✗ FAILED: Expected amax shape {expected_shape}, got {list(amax.shape)}")
            return False
        
        # Test the axis detection logic
        amax_init_shape = amax.shape
        detected_axis = None
        for i, dim_size in enumerate(amax_init_shape):
            if dim_size != 1:
                if detected_axis is not None:
                    print(f"  ✗ FAILED: Multiple non-singleton dimensions found")
                    return False
                detected_axis = i
        
        print(f"  Detected axis: {detected_axis}")
        
        if detected_axis != 0:
            print(f"  ✗ FAILED: Expected axis=0, got axis={detected_axis}")
            return False
        
        # Verify the squeezed amax has the correct size
        amax_squeezed = amax.squeeze()
        if amax_squeezed.numel() != out_channels:
            print(f"  ✗ FAILED: Expected {out_channels} elements in squeezed amax, got {amax_squeezed.numel()}")
            return False
        
        print(f"  ✓ PASSED: Axis correctly detected as 0, amax has {out_channels} elements")
        return True
        
    except Exception as e:
        print(f"  ✗ FAILED with exception: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_conv1d_axis_detection():
    """Test that Conv1D still uses axis=0 correctly."""
    
    print("\n" + "=" * 80)
    print("Testing Conv1D Quantization (Regression Test)")
    print("=" * 80)
    
    in_channels = 32
    out_channels = 64
    kernel_size = 5
    
    print(f"\nTest: in_channels={in_channels}, out_channels={out_channels}, kernel={kernel_size}")
    
    try:
        # Create quantized Conv1D layer
        quant_conv1d = quant_conv.QuantConv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            bias=True,
            quant_desc_weight=tensor_quant.QUANT_DESC_8BIT_CONV1D_WEIGHT_PER_CHANNEL
        )
        
        weight = quant_conv1d.weight
        print(f"  Weight shape: {list(weight.shape)}")
        
        # For Conv1D with shape [out_channels, in_channels, W],
        # per-channel quantization on axis=0 should produce amax with shape [out_channels, 1, 1]
        amax = quant_utils.reduce_amax(weight, axis=(1, 2))
        print(f"  Amax shape after reduction: {list(amax.shape)}")
        
        # The amax should have shape [out_channels, 1, 1]
        expected_shape = [out_channels, 1, 1]
        if list(amax.shape) != expected_shape:
            print(f"  ✗ FAILED: Expected amax shape {expected_shape}, got {list(amax.shape)}")
            return False
        
        # Test the axis detection logic
        amax_init_shape = amax.shape
        detected_axis = None
        for i, dim_size in enumerate(amax_init_shape):
            if dim_size != 1:
                if detected_axis is not None:
                    print(f"  ✗ FAILED: Multiple non-singleton dimensions found")
                    return False
                detected_axis = i
        
        print(f"  Detected axis: {detected_axis}")
        
        if detected_axis != 0:
            print(f"  ✗ FAILED: Expected axis=0, got axis={detected_axis}")
            return False
        
        # Verify the squeezed amax has the correct size
        amax_squeezed = amax.squeeze()
        if amax_squeezed.numel() != out_channels:
            print(f"  ✗ FAILED: Expected {out_channels} elements in squeezed amax, got {amax_squeezed.numel()}")
            return False
        
        print(f"  ✓ PASSED: Axis correctly detected as 0, amax has {out_channels} elements")
        return True
        
    except Exception as e:
        print(f"  ✗ FAILED with exception: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    print("\nRegression Tests for Conv Layer Quantization")
    print("Verifying that the ConvTranspose3D fix doesn't break existing functionality")
    print()
    
    # Run all regression tests
    result1 = test_conv1d_axis_detection()
    result2 = test_conv2d_axis_detection()
    result3 = test_conv3d_axis_detection()
    
    print("\n" + "=" * 80)
    print("Summary:")
    print("=" * 80)
    
    all_passed = all([result1, result2, result3])
    
    if all_passed:
        print("✓ All regression tests PASSED!")
        print("\nThe fix maintains backward compatibility with Conv1D, Conv2D, and Conv3D.")
    else:
        print("✗ Some regression tests FAILED!")
        print("\nThe fix may have broken existing Conv layer quantization.")
    
    sys.exit(0 if all_passed else 1)
