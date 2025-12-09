#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""
Test script to verify the AMP-based FP16 conversion solution.
"""

import os
import sys
import json
import tempfile
import torch
import numpy as np

# Add current directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from example_model import create_model, export_to_onnx
from extract_amp_precision import AMPPrecisionTracer, create_tensorrt_precision_constraints
from apply_amp_constraints import load_precision_constraints, get_default_constraints


def test_model_creation():
    """Test that example models can be created."""
    print("Testing model creation...")
    
    # Test simple model
    model = create_model("simple")
    assert model is not None
    print("  ✓ Simple model created")
    
    # Test transformer model
    model = create_model("transformer")
    assert model is not None
    print("  ✓ Transformer model created")
    
    print("Model creation test passed!\n")


def test_onnx_export():
    """Test ONNX export functionality."""
    print("Testing ONNX export...")
    
    with tempfile.TemporaryDirectory() as tmpdir:
        model = create_model("simple")
        onnx_path = os.path.join(tmpdir, "test_model.onnx")
        
        export_to_onnx(model, onnx_path, input_shape=(1, 128))
        
        assert os.path.exists(onnx_path)
        print("  ✓ ONNX export successful")
        
        # Verify ONNX model can be loaded
        import onnx
        onnx_model = onnx.load(onnx_path)
        assert onnx_model is not None
        print("  ✓ ONNX model can be loaded")
    
    print("ONNX export test passed!\n")


def test_amp_precision_extraction():
    """Test AMP precision extraction."""
    print("Testing AMP precision extraction...")
    
    model = create_model("simple")
    model.eval()
    
    # Create sample input
    sample_input = torch.randn(1, 128)
    
    # Trace model
    tracer = AMPPrecisionTracer()
    tracer.trace_model(model, sample_input, use_amp=True)
    
    # Get precision map
    precision_map = tracer.get_precision_map()
    
    assert len(precision_map) > 0
    print(f"  ✓ Extracted precision info for {len(precision_map)} operation types")
    
    # Check that some operations are marked as FP32
    fp32_ops = [op for op, prec in precision_map.items() if prec == "fp32"]
    print(f"  ✓ Found {len(fp32_ops)} operations requiring FP32")
    
    if fp32_ops:
        print(f"    FP32 operations: {', '.join(fp32_ops)}")
    
    print("AMP precision extraction test passed!\n")


def test_constraints_file_creation():
    """Test creation of precision constraints file."""
    print("Testing constraints file creation...")
    
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create model and export to ONNX
        model = create_model("simple")
        onnx_path = os.path.join(tmpdir, "test_model.onnx")
        export_to_onnx(model, onnx_path, input_shape=(1, 128))
        
        # Create constraints file
        constraints_path = os.path.join(tmpdir, "constraints.json")
        
        # Trace model
        tracer = AMPPrecisionTracer()
        sample_input = torch.randn(1, 128)
        tracer.trace_model(model, sample_input, use_amp=True)
        precision_map = tracer.get_precision_map()
        
        # Create constraints
        create_tensorrt_precision_constraints(
            precision_map,
            onnx_path,
            constraints_path
        )
        
        assert os.path.exists(constraints_path)
        print("  ✓ Constraints file created")
        
        # Load and verify constraints
        with open(constraints_path, 'r') as f:
            constraints = json.load(f)
        
        assert "op_type_constraints" in constraints
        assert "node_constraints" in constraints
        assert "pytorch_op_map" in constraints
        print("  ✓ Constraints file has correct structure")
        
        if constraints["op_type_constraints"]:
            print(f"  ✓ Found {len(constraints['op_type_constraints'])} op type constraints")
    
    print("Constraints file creation test passed!\n")


def test_default_constraints():
    """Test default constraints loading."""
    print("Testing default constraints...")
    
    constraints = get_default_constraints()
    
    assert "op_type_constraints" in constraints
    assert len(constraints["op_type_constraints"]) > 0
    print(f"  ✓ Default constraints loaded ({len(constraints['op_type_constraints'])} op types)")
    
    # Check for common sensitive operations
    expected_ops = ["Softmax", "ReduceMean", "Sqrt", "Div"]
    for op in expected_ops:
        if op in constraints["op_type_constraints"]:
            print(f"  ✓ {op} is in default constraints")
    
    print("Default constraints test passed!\n")


def test_constraints_loading():
    """Test loading constraints from file."""
    print("Testing constraints loading...")
    
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create a test constraints file
        constraints_path = os.path.join(tmpdir, "test_constraints.json")
        test_constraints = {
            "op_type_constraints": {
                "Softmax": "fp32",
                "LayerNorm": "fp32"
            },
            "node_constraints": {},
            "pytorch_op_map": {}
        }
        
        with open(constraints_path, 'w') as f:
            json.dump(test_constraints, f)
        
        # Load constraints
        loaded = load_precision_constraints(constraints_path)
        
        assert loaded["op_type_constraints"]["Softmax"] == "fp32"
        assert loaded["op_type_constraints"]["LayerNorm"] == "fp32"
        print("  ✓ Constraints loaded correctly from file")
    
    print("Constraints loading test passed!\n")


def run_all_tests():
    """Run all tests."""
    print("="*60)
    print("Running AMP Safe FP16 Conversion Tests")
    print("="*60)
    print()
    
    try:
        test_model_creation()
        test_onnx_export()
        test_amp_precision_extraction()
        test_constraints_file_creation()
        test_default_constraints()
        test_constraints_loading()
        
        print("="*60)
        print("All tests passed! ✓")
        print("="*60)
        return 0
        
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(run_all_tests())
