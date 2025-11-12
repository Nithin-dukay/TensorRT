#!/usr/bin/env python3
"""
Test case for Issue #4641: Cask convolution isConsistent check failed with dynamic shapes

This script reproduces the issue where TensorRT fails to build an engine with dynamic shapes
for a Conv2d layer with kernel_size=4, stride=4, padding=0.
"""

import numpy as np
import tensorrt as trt

def create_simple_conv_network():
    """
    Create a simple network with a Conv2d layer that triggers the issue.
    This mimics the problematic layer from the bridgedepth model:
    Conv2d(depth_feature_dim, dim, kernel_size=4, stride=4, padding=0)
    """
    TRT_LOGGER = trt.Logger(trt.Logger.VERBOSE)
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    
    # Input tensor with dynamic height dimension
    input_tensor = network.add_input(
        name="input",
        dtype=trt.float32,
        shape=(-1, 160, -1, 320)  # [batch, channels, height, width]
    )
    
    # Add Conv2d layer with kernel=4, stride=4, padding=0
    # This is the configuration that causes the issue
    conv_layer = network.add_convolution_nd(
        input=input_tensor,
        num_output_maps=40,
        kernel_shape=(4, 4),
        kernel=np.random.randn(40, 160, 4, 4).astype(np.float32),
        bias=np.random.randn(40).astype(np.float32)
    )
    conv_layer.stride_nd = (4, 4)
    conv_layer.padding_nd = (0, 0)
    conv_layer.name = "problematic_conv"
    
    # Mark output
    network.mark_output(conv_layer.get_output(0))
    
    return builder, network

def test_static_shapes():
    """Test with static shapes - should work"""
    print("=" * 80)
    print("Testing with STATIC shapes (should succeed)")
    print("=" * 80)
    
    builder, network = create_simple_conv_network()
    config = builder.create_builder_config()
    
    # Test with fixed shape [1, 160, 320, 320]
    profile = builder.create_optimization_profile()
    profile.set_shape("input", (1, 160, 320, 320), (1, 160, 320, 320), (1, 160, 320, 320))
    config.add_optimization_profile(profile)
    
    try:
        serialized_engine = builder.build_serialized_network(network, config)
        if serialized_engine:
            print("✓ SUCCESS: Engine built with static shape [1, 160, 320, 320]")
            return True
        else:
            print("✗ FAILED: Could not build engine with static shape")
            return False
    except Exception as e:
        print(f"✗ EXCEPTION: {e}")
        return False

def test_dynamic_shapes():
    """Test with dynamic shapes - reproduces the issue"""
    print("\n" + "=" * 80)
    print("Testing with DYNAMIC shapes (reproduces issue #4641)")
    print("=" * 80)
    
    builder, network = create_simple_conv_network()
    config = builder.create_builder_config()
    
    # Dynamic shape profile that triggers the issue
    # Min: [1, 160, 32, 320]
    # Opt: [1, 160, 320, 320]
    # Max: [1, 160, 480, 640]
    profile = builder.create_optimization_profile()
    profile.set_shape(
        "input",
        (1, 160, 32, 320),   # min
        (1, 160, 320, 320),  # opt
        (1, 160, 480, 640)   # max
    )
    config.add_optimization_profile(profile)
    
    print(f"Dynamic shape profile:")
    print(f"  Min: [1, 160, 32, 320]")
    print(f"  Opt: [1, 160, 320, 320]")
    print(f"  Max: [1, 160, 480, 640]")
    print(f"\nConv2d configuration:")
    print(f"  Kernel: 4x4")
    print(f"  Stride: 4x4")
    print(f"  Padding: 0x0")
    print(f"  Input channels: 160")
    print(f"  Output channels: 40")
    
    try:
        serialized_engine = builder.build_serialized_network(network, config)
        if serialized_engine:
            print("\n✓ SUCCESS: Engine built with dynamic shapes")
            print("   (Issue may have been fixed!)")
            return True
        else:
            print("\n✗ FAILED: Could not build engine with dynamic shapes")
            print("   This reproduces issue #4641")
            return False
    except Exception as e:
        print(f"\n✗ EXCEPTION: {e}")
        print("   This reproduces issue #4641")
        return False

def test_workaround_limited_range():
    """Test workaround: use limited dynamic range with multiples of 16"""
    print("\n" + "=" * 80)
    print("Testing WORKAROUND: Limited dynamic range (multiples of 16)")
    print("=" * 80)
    
    builder, network = create_simple_conv_network()
    config = builder.create_builder_config()
    
    # Limited dynamic range with dimensions that are multiples of 16
    profile = builder.create_optimization_profile()
    profile.set_shape(
        "input",
        (1, 160, 64, 320),   # min (64 is multiple of 16)
        (1, 160, 320, 320),  # opt
        (1, 160, 320, 320)   # max (same as opt to limit range)
    )
    config.add_optimization_profile(profile)
    
    print(f"Limited dynamic shape profile:")
    print(f"  Min: [1, 160, 64, 320]")
    print(f"  Opt: [1, 160, 320, 320]")
    print(f"  Max: [1, 160, 320, 320]")
    
    try:
        serialized_engine = builder.build_serialized_network(network, config)
        if serialized_engine:
            print("\n✓ SUCCESS: Workaround successful with limited range")
            return True
        else:
            print("\n✗ FAILED: Workaround did not help")
            return False
    except Exception as e:
        print(f"\n✗ EXCEPTION: {e}")
        return False

def test_workaround_disable_cask():
    """Test workaround: disable CaskConvolution tactics"""
    print("\n" + "=" * 80)
    print("Testing WORKAROUND: Disable CaskConvolution tactics")
    print("=" * 80)
    
    builder, network = create_simple_conv_network()
    config = builder.create_builder_config()
    
    # Disable JIT_CONVOLUTIONS which includes CaskConvolution
    # Only use CUBLAS and EDGE_MASK_CONVOLUTIONS
    config.set_tactic_sources(
        1 << int(trt.TacticSource.CUBLAS) |
        1 << int(trt.TacticSource.CUBLAS_LT) |
        1 << int(trt.TacticSource.EDGE_MASK_CONVOLUTIONS)
    )
    
    # Same dynamic range that failed before
    profile = builder.create_optimization_profile()
    profile.set_shape(
        "input",
        (1, 160, 32, 320),
        (1, 160, 320, 320),
        (1, 160, 480, 640)
    )
    config.add_optimization_profile(profile)
    
    print(f"Tactic sources: CUBLAS, CUBLAS_LT, EDGE_MASK_CONVOLUTIONS")
    print(f"(JIT_CONVOLUTIONS disabled - excludes CaskConvolution)")
    
    try:
        serialized_engine = builder.build_serialized_network(network, config)
        if serialized_engine:
            print("\n✓ SUCCESS: Workaround successful by disabling CaskConvolution")
            return True
        else:
            print("\n✗ FAILED: Workaround did not help")
            return False
    except Exception as e:
        print(f"\n✗ EXCEPTION: {e}")
        return False

def main():
    """Run all tests"""
    print("\n" + "=" * 80)
    print("TensorRT Issue #4641 Reproduction Test")
    print("Cask convolution isConsistent check failed with dynamic shapes")
    print("=" * 80)
    
    results = {
        "static_shapes": test_static_shapes(),
        "dynamic_shapes": test_dynamic_shapes(),
        "workaround_limited_range": test_workaround_limited_range(),
        "workaround_disable_cask": test_workaround_disable_cask()
    }
    
    print("\n" + "=" * 80)
    print("TEST SUMMARY")
    print("=" * 80)
    for test_name, result in results.items():
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status}: {test_name}")
    
    print("\n" + "=" * 80)
    if not results["dynamic_shapes"]:
        print("Issue #4641 REPRODUCED: Dynamic shapes fail with CaskConvolution")
        if results["workaround_disable_cask"] or results["workaround_limited_range"]:
            print("Workarounds available - see test output above")
    else:
        print("Issue #4641 NOT reproduced - may have been fixed")
    print("=" * 80)

if __name__ == "__main__":
    main()
