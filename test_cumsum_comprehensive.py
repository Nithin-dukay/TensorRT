#!/usr/bin/env python3
"""
Comprehensive test suite for GitHub Issue #4551: Incorrect CumSum outputs since TensorRT 10.8+

This test suite validates cumulative operations across multiple scenarios to help
identify the exact conditions under which the bug manifests.
"""

import tensorrt as trt
import numpy as np
import sys

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("Warning: PyTorch not available. Some tests will be skipped.")


class CumSumTester:
    """Test harness for cumulative sum operations in TensorRT"""
    
    def __init__(self):
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.passed_tests = 0
        self.failed_tests = 0
        self.skipped_tests = 0
    
    def create_engine_multiple_axes(self, input_shape, axes):
        """
        Create TensorRT engine with multiple cumulative layers on different axes
        
        Args:
            input_shape: Shape of input tensor
            axes: List of axes to create cumulative layers for
        
        Returns:
            TensorRT engine
        """
        builder = trt.Builder(self.logger)
        network = builder.create_network(0)
        
        # Input tensor
        input_tensor = network.add_input("data", trt.float32, input_shape)
        
        # Create cumulative layers for each axis
        outputs = []
        for axis in axes:
            axis_tensor = network.add_constant(
                shape=(), 
                weights=trt.Weights(np.array(axis, dtype=np.int32))
            )
            
            cumulative = network.add_cumulative(
                input_tensor,
                axis_tensor.get_output(0),
                trt.CumulativeOperation.SUM,
                exclusive=False,
                reverse=False,
            )
            output = cumulative.get_output(0)
            output.name = f"cumsum_axis_{axis}"
            network.mark_output(output)
            outputs.append(output)
        
        # Build engine
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 20)
        serialized_engine = builder.build_serialized_network(network, config)
        
        if serialized_engine is None:
            return None
        
        runtime = trt.Runtime(self.logger)
        engine = runtime.deserialize_cuda_engine(serialized_engine)
        return engine
    
    def run_inference(self, engine, input_data):
        """
        Run inference on TensorRT engine
        
        Args:
            engine: TensorRT engine
            input_data: NumPy array of input data
        
        Returns:
            List of output arrays
        """
        if not TORCH_AVAILABLE:
            return None
        
        context = engine.create_execution_context()
        
        # Convert input to torch tensor
        input_tensor = torch.from_numpy(input_data).float().cuda()
        context.set_tensor_address("data", input_tensor.data_ptr())
        
        # Allocate output tensors
        outputs = []
        num_outputs = engine.num_io_tensors - 1  # Subtract input
        
        for i in range(num_outputs):
            output_name = engine.get_tensor_name(i + 1)  # Skip input at index 0
            output_tensor = torch.empty_like(input_tensor)
            context.set_tensor_address(output_name, output_tensor.data_ptr())
            outputs.append(output_tensor)
        
        # Run inference
        context.execute_async_v3(stream_handle=0)
        torch.cuda.synchronize()
        
        # Convert outputs to numpy
        return [out.cpu().numpy() for out in outputs]
    
    def test_two_axes_2d(self):
        """Test cumsum on 2D tensor with two different axes"""
        print("\n" + "="*70)
        print("Test: Two axes on 2D tensor")
        print("="*70)
        
        if not TORCH_AVAILABLE:
            print("SKIPPED: PyTorch not available")
            self.skipped_tests += 1
            return
        
        input_shape = (4, 2)
        input_data = np.ones(input_shape, dtype=np.float32)
        axes = [0, 1]
        
        print(f"Input shape: {input_shape}")
        print(f"Input data:\n{input_data}")
        print(f"Testing axes: {axes}")
        
        # Create engine
        engine = self.create_engine_multiple_axes(input_shape, axes)
        if engine is None:
            print("FAILED: Could not create engine")
            self.failed_tests += 1
            return
        
        # Run inference
        outputs = self.run_inference(engine, input_data)
        
        # Compute reference
        references = [np.cumsum(input_data, axis=axis) for axis in axes]
        
        # Compare results
        all_correct = True
        for i, (axis, output, reference) in enumerate(zip(axes, outputs, references)):
            correct = np.allclose(output, reference, rtol=1e-5, atol=1e-5)
            status = "✓ PASS" if correct else "✗ FAIL"
            
            print(f"\nAxis {axis}:")
            print(f"  Expected:\n{reference}")
            print(f"  Got:\n{output}")
            print(f"  Status: {status}")
            
            if not correct:
                max_diff = np.max(np.abs(output - reference))
                print(f"  Max difference: {max_diff}")
                all_correct = False
        
        if all_correct:
            print("\n✓ TEST PASSED")
            self.passed_tests += 1
        else:
            print("\n✗ TEST FAILED")
            self.failed_tests += 1
    
    def test_three_axes_3d(self):
        """Test cumsum on 3D tensor with three different axes"""
        print("\n" + "="*70)
        print("Test: Three axes on 3D tensor")
        print("="*70)
        
        if not TORCH_AVAILABLE:
            print("SKIPPED: PyTorch not available")
            self.skipped_tests += 1
            return
        
        input_shape = (2, 3, 4)
        input_data = np.arange(np.prod(input_shape), dtype=np.float32).reshape(input_shape)
        axes = [0, 1, 2]
        
        print(f"Input shape: {input_shape}")
        print(f"Testing axes: {axes}")
        
        # Create engine
        engine = self.create_engine_multiple_axes(input_shape, axes)
        if engine is None:
            print("FAILED: Could not create engine")
            self.failed_tests += 1
            return
        
        # Run inference
        outputs = self.run_inference(engine, input_data)
        
        # Compute reference
        references = [np.cumsum(input_data, axis=axis) for axis in axes]
        
        # Compare results
        all_correct = True
        for i, (axis, output, reference) in enumerate(zip(axes, outputs, references)):
            correct = np.allclose(output, reference, rtol=1e-5, atol=1e-5)
            status = "✓ PASS" if correct else "✗ FAIL"
            
            print(f"\nAxis {axis}: {status}")
            
            if not correct:
                max_diff = np.max(np.abs(output - reference))
                print(f"  Max difference: {max_diff}")
                print(f"  First mismatch at: {np.unravel_index(np.argmax(np.abs(output - reference)), output.shape)}")
                all_correct = False
        
        if all_correct:
            print("\n✓ TEST PASSED")
            self.passed_tests += 1
        else:
            print("\n✗ TEST FAILED")
            self.failed_tests += 1
    
    def test_reverse_order_axes(self):
        """Test cumsum with axes added in reverse order"""
        print("\n" + "="*70)
        print("Test: Axes added in reverse order (1, 0)")
        print("="*70)
        
        if not TORCH_AVAILABLE:
            print("SKIPPED: PyTorch not available")
            self.skipped_tests += 1
            return
        
        input_shape = (4, 2)
        input_data = np.ones(input_shape, dtype=np.float32)
        axes = [1, 0]  # Reverse order
        
        print(f"Input shape: {input_shape}")
        print(f"Testing axes in order: {axes}")
        
        # Create engine
        engine = self.create_engine_multiple_axes(input_shape, axes)
        if engine is None:
            print("FAILED: Could not create engine")
            self.failed_tests += 1
            return
        
        # Run inference
        outputs = self.run_inference(engine, input_data)
        
        # Compute reference
        references = [np.cumsum(input_data, axis=axis) for axis in axes]
        
        # Compare results
        all_correct = True
        for i, (axis, output, reference) in enumerate(zip(axes, outputs, references)):
            correct = np.allclose(output, reference, rtol=1e-5, atol=1e-5)
            status = "✓ PASS" if correct else "✗ FAIL"
            
            print(f"\nAxis {axis}:")
            print(f"  Expected:\n{reference}")
            print(f"  Got:\n{output}")
            print(f"  Status: {status}")
            
            if not correct:
                all_correct = False
        
        if all_correct:
            print("\n✓ TEST PASSED")
            self.passed_tests += 1
        else:
            print("\n✗ TEST FAILED")
            self.failed_tests += 1
    
    def test_single_axis(self):
        """Test cumsum with single axis (control test)"""
        print("\n" + "="*70)
        print("Test: Single axis (control test)")
        print("="*70)
        
        if not TORCH_AVAILABLE:
            print("SKIPPED: PyTorch not available")
            self.skipped_tests += 1
            return
        
        input_shape = (4, 2)
        input_data = np.ones(input_shape, dtype=np.float32)
        axes = [0]
        
        print(f"Input shape: {input_shape}")
        print(f"Testing axis: {axes[0]}")
        
        # Create engine
        engine = self.create_engine_multiple_axes(input_shape, axes)
        if engine is None:
            print("FAILED: Could not create engine")
            self.failed_tests += 1
            return
        
        # Run inference
        outputs = self.run_inference(engine, input_data)
        
        # Compute reference
        reference = np.cumsum(input_data, axis=axes[0])
        
        # Compare results
        correct = np.allclose(outputs[0], reference, rtol=1e-5, atol=1e-5)
        
        print(f"\nExpected:\n{reference}")
        print(f"Got:\n{outputs[0]}")
        
        if correct:
            print("\n✓ TEST PASSED")
            self.passed_tests += 1
        else:
            print("\n✗ TEST FAILED")
            self.failed_tests += 1
    
    def print_summary(self):
        """Print test summary"""
        print("\n" + "="*70)
        print("TEST SUMMARY")
        print("="*70)
        total = self.passed_tests + self.failed_tests + self.skipped_tests
        print(f"Total tests: {total}")
        print(f"Passed: {self.passed_tests} ✓")
        print(f"Failed: {self.failed_tests} ✗")
        print(f"Skipped: {self.skipped_tests} ⊘")
        print("="*70)
        
        if self.failed_tests > 0:
            print("\n⚠️  ISSUE #4551 CONFIRMED: Multiple cumulative layers produce incorrect outputs")
            print("This is a known bug in TensorRT 10.8+")
            return 1
        elif self.passed_tests > 0:
            print("\n✓ All tests passed! Issue may be fixed in this TensorRT version.")
            return 0
        else:
            print("\n⊘ No tests could be run. Please install PyTorch with CUDA support.")
            return 2


def main():
    """Run all tests"""
    print("="*70)
    print("TensorRT CumSum Bug Test Suite (Issue #4551)")
    print("="*70)
    print(f"TensorRT version: {trt.__version__}")
    
    if not TORCH_AVAILABLE:
        print("\n⚠️  WARNING: PyTorch not available. Tests will be limited.")
        print("Install PyTorch with: pip install torch")
    
    tester = CumSumTester()
    
    # Run all tests
    tester.test_single_axis()
    tester.test_two_axes_2d()
    tester.test_reverse_order_axes()
    tester.test_three_axes_3d()
    
    # Print summary
    return tester.print_summary()


if __name__ == "__main__":
    sys.exit(main())
