#!/usr/bin/env python3
"""
Unit test to verify GridSample 4D tensor validation (Issue #4618)

This test verifies that the validation logic correctly checks that GridSample
operations only accept 4D tensors and provides clear error messages for
invalid tensor dimensions.

This simulates the validation logic added to parsers/onnx/onnxOpImporters.cpp
"""

from enum import Enum
from dataclasses import dataclass
from typing import List, Optional


class ErrorCode(Enum):
    SUCCESS = 0
    UNSUPPORTED_NODE = 1
    INVALID_NODE = 2


@dataclass
class TensorDims:
    nbDims: int
    dims: List[int]


@dataclass
class ValidationResult:
    success: bool
    error_code: ErrorCode
    error_message: str


def validate_gridsample_inputs(input_tensor: TensorDims, grid_tensor: TensorDims) -> ValidationResult:
    """
    Simulates the validation logic added to onnxOpImporters.cpp
    This matches the actual C++ implementation.
    """
    
    # Check 1: Input cannot be scalar
    if input_tensor.nbDims <= 0:
        return ValidationResult(
            success=False,
            error_code=ErrorCode.UNSUPPORTED_NODE,
            error_message="The input tensor cannot be a scalar."
        )
    
    # Check 2: Grid cannot be scalar
    if grid_tensor.nbDims <= 0:
        return ValidationResult(
            success=False,
            error_code=ErrorCode.UNSUPPORTED_NODE,
            error_message="The grid tensor cannot be a scalar."
        )
    
    # Check 3: Ranks must match
    if grid_tensor.nbDims != input_tensor.nbDims:
        return ValidationResult(
            success=False,
            error_code=ErrorCode.INVALID_NODE,
            error_message=f"The input tensor and the grid tensor must have the same rank. "
                         f"Rank of grid tensor = {grid_tensor.nbDims}, "
                         f"rank of input = {input_tensor.nbDims}."
        )
    
    # Check 4: NEW - TensorRT only supports 4D tensors for GridSample
    # This is the fix for Issue #4618
    if input_tensor.nbDims != 4:
        return ValidationResult(
            success=False,
            error_code=ErrorCode.UNSUPPORTED_NODE,
            error_message=f"TensorRT only supports GridSample on 4D tensors. "
                         f"Input tensor has rank {input_tensor.nbDims}."
        )
    
    return ValidationResult(
        success=True,
        error_code=ErrorCode.SUCCESS,
        error_message=""
    )


@dataclass
class TestCase:
    name: str
    input_tensor: TensorDims
    grid_tensor: TensorDims
    should_pass: bool
    expected_error_substring: Optional[str] = None


def run_test(test: TestCase) -> bool:
    """Run a single test case and return whether it passed."""
    print(f"\n=== Test: {test.name} ===")
    print(f"Input dims: {test.input_tensor.nbDims}D, Grid dims: {test.grid_tensor.nbDims}D")
    
    result = validate_gridsample_inputs(test.input_tensor, test.grid_tensor)
    
    test_passed = (result.success == test.should_pass)
    
    if not result.success:
        print(f"Validation failed: {result.error_message}")
        
        # Check if error message contains expected substring
        if test.expected_error_substring:
            if test.expected_error_substring in result.error_message:
                print(f"✓ Error message contains expected text: \"{test.expected_error_substring}\"")
            else:
                print(f"✗ Error message missing expected text: \"{test.expected_error_substring}\"")
                test_passed = False
    else:
        print("Validation passed")
    
    if test_passed:
        print("✓ TEST PASSED")
    else:
        print("✗ TEST FAILED")
    
    return test_passed


def main():
    print("=" * 60)
    print("GridSample 4D Validation Test Suite")
    print("Issue #4618 Fix Verification")
    print("=" * 60)
    
    tests = [
        # Test 1: Valid 4D tensors (should pass)
        TestCase(
            name="Valid 4D tensors",
            input_tensor=TensorDims(nbDims=4, dims=[1, 1, 32, 32]),  # (N, C, H, W)
            grid_tensor=TensorDims(nbDims=4, dims=[1, 32, 32, 2]),   # (N, H, W, 2)
            should_pass=True,
            expected_error_substring=None
        ),
        
        # Test 2: Invalid 5D tensors (should fail with clear message)
        # This is the exact case from Issue #4618
        TestCase(
            name="Invalid 5D tensors (Issue #4618 case)",
            input_tensor=TensorDims(nbDims=5, dims=[1, 1, 512, 32, 32]),  # (N, C, D, H, W)
            grid_tensor=TensorDims(nbDims=5, dims=[1, 512, 32, 32, 3]),   # (N, D, H, W, 3)
            should_pass=False,
            expected_error_substring="4D tensors"
        ),
        
        # Test 3: Invalid 3D tensors (should fail)
        TestCase(
            name="Invalid 3D tensors",
            input_tensor=TensorDims(nbDims=3, dims=[1, 1, 32]),
            grid_tensor=TensorDims(nbDims=3, dims=[1, 32, 2]),
            should_pass=False,
            expected_error_substring="4D tensors"
        ),
        
        # Test 4: Invalid 6D tensors (should fail)
        TestCase(
            name="Invalid 6D tensors",
            input_tensor=TensorDims(nbDims=6, dims=[1, 1, 8, 16, 32, 64]),
            grid_tensor=TensorDims(nbDims=6, dims=[1, 8, 16, 32, 64, 3]),
            should_pass=False,
            expected_error_substring="4D tensors"
        ),
        
        # Test 5: Mismatched ranks (should fail with different error)
        TestCase(
            name="Mismatched ranks (4D input, 5D grid)",
            input_tensor=TensorDims(nbDims=4, dims=[1, 1, 32, 32]),
            grid_tensor=TensorDims(nbDims=5, dims=[1, 1, 32, 32, 2]),
            should_pass=False,
            expected_error_substring="same rank"
        ),
        
        # Test 6: Scalar input (should fail)
        TestCase(
            name="Scalar input",
            input_tensor=TensorDims(nbDims=0, dims=[]),
            grid_tensor=TensorDims(nbDims=4, dims=[1, 32, 32, 2]),
            should_pass=False,
            expected_error_substring="scalar"
        ),
        
        # Test 7: Another valid 4D case with different dimensions
        TestCase(
            name="Valid 4D tensors (different sizes)",
            input_tensor=TensorDims(nbDims=4, dims=[2, 3, 64, 64]),
            grid_tensor=TensorDims(nbDims=4, dims=[2, 64, 64, 2]),
            should_pass=True,
            expected_error_substring=None
        ),
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        if run_test(test):
            passed += 1
        else:
            failed += 1
    
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    print(f"Total tests: {len(tests)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print("=" * 60)
    
    if failed == 0:
        print("✓ ALL TESTS PASSED")
        print("The fix correctly validates 4D tensor constraint for GridSample")
        return 0
    else:
        print("✗ SOME TESTS FAILED")
        return 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
