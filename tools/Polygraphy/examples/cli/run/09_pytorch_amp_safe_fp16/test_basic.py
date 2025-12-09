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
Basic test script to verify the PyTorch components work (without TensorRT).
"""

import os
import sys
import json
import tempfile
import torch

# Add current directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from example_model import create_model, export_to_onnx
from extract_amp_precision import AMPPrecisionTracer, create_tensorrt_precision_constraints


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


def test_model_forward():
    """Test that models can perform forward pass."""
    print("Testing model forward pass...")
    
    # Test simple model
    model = create_model("simple")
    model.eval()
    input_tensor = torch.randn(2, 128)
    
    with torch.no_grad():
        output = model(input_tensor)
    
    assert output.shape == (2, 10)
    print("  ✓ Simple model forward pass successful")
    
    # Test transformer model
    model = create_model("transformer")
    model.eval()
    input_tensor = torch.randn(2, 32, 512)
    
    with torch.no_grad():
        output = model(input_tensor)
    
    assert output.shape == (2, 32, 512)
    print("  ✓ Transformer model forward pass successful")
    
    print("Model forward pass test passed!\n")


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
        assert len(onnx_model.graph.node) > 0
        print(f"  ✓ ONNX model loaded ({len(onnx_model.graph.node)} nodes)")
    
    print("ONNX export test passed!\n")


def test_amp_precision_extraction():
    """Test AMP precision extraction."""
    print("Testing AMP precision extraction...")
    
    model = create_model("simple")
    model.eval()
    
    # Create sample input
    sample_input = torch.randn(1, 128)
    
    # Trace model without AMP
    tracer = AMPPrecisionTracer()
    tracer.trace_model(model, sample_input, use_amp=False)
    
    # Get precision map
    precision_map = tracer.get_precision_map()
    
    print(f"  ✓ Traced model execution")
    print(f"  ✓ Extracted precision info for {len(precision_map)} operation types")
    
    # Check that operations were detected
    if tracer.fp32_ops:
        print(f"  ✓ Detected FP32 operations: {', '.join(sorted(tracer.fp32_ops))}")
    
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
        tracer.trace_model(model, sample_input, use_amp=False)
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
        
        # Print some details
        print(f"  ✓ PyTorch operations mapped: {len(constraints['pytorch_op_map'])}")
        if constraints["op_type_constraints"]:
            print(f"  ✓ ONNX op type constraints: {len(constraints['op_type_constraints'])}")
            for op_type, precision in list(constraints['op_type_constraints'].items())[:5]:
                print(f"      - {op_type}: {precision}")
    
    print("Constraints file creation test passed!\n")


def test_pytorch_to_onnx_mapping():
    """Test PyTorch to ONNX operation mapping."""
    print("Testing PyTorch to ONNX mapping...")
    
    from extract_amp_precision import map_pytorch_to_onnx_ops
    
    mapping = map_pytorch_to_onnx_ops()
    
    assert len(mapping) > 0
    print(f"  ✓ Loaded {len(mapping)} PyTorch to ONNX mappings")
    
    # Check some common mappings
    assert "Linear" in mapping
    assert "LayerNorm" in mapping
    assert "Softmax" in mapping
    print("  ✓ Common operations are mapped")
    
    # Print some examples
    print("  Examples:")
    for pytorch_op in ["Linear", "LayerNorm", "Softmax"]:
        onnx_ops = mapping.get(pytorch_op, [])
        print(f"    {pytorch_op} -> {', '.join(onnx_ops)}")
    
    print("PyTorch to ONNX mapping test passed!\n")


def run_all_tests():
    """Run all tests."""
    print("="*60)
    print("Running Basic AMP Safe FP16 Conversion Tests")
    print("(TensorRT-specific tests skipped in this environment)")
    print("="*60)
    print()
    
    try:
        test_model_creation()
        test_model_forward()
        test_onnx_export()
        test_amp_precision_extraction()
        test_constraints_file_creation()
        test_pytorch_to_onnx_mapping()
        
        print("="*60)
        print("All basic tests passed! ✓")
        print("="*60)
        print()
        print("Note: Full TensorRT integration tests require TensorRT installation.")
        print("These tests verify the PyTorch and ONNX components work correctly.")
        return 0
        
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(run_all_tests())
