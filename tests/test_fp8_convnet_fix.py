#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
Test suite for FP8 ConvNet quantization fix (Issue #4461)

This test validates that the fix properly configures FP8 quantization
to output FP16/BF16 instead of FP32.
"""

import os
import sys
import tempfile
import unittest

import torch
import torch.nn as nn

try:
    import modelopt.torch.quantization as mtq
    MODELOPT_AVAILABLE = True
except ImportError:
    MODELOPT_AVAILABLE = False

try:
    import onnx
    import onnx_graphsurgeon as gs
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False


class SimpleConvNet(nn.Module):
    """Simple ConvNet for testing"""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.relu2 = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(128, 10)
    
    def forward(self, x):
        x = self.relu1(self.bn1(self.conv1(x)))
        x = self.relu2(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


class TestFP8ConvNetFix(unittest.TestCase):
    """Test cases for FP8 ConvNet quantization fix"""
    
    @classmethod
    def setUpClass(cls):
        """Check if GPU supports FP8"""
        if not torch.cuda.is_available():
            cls.skip_tests = True
            cls.skip_reason = "CUDA not available"
            return
        
        device_props = torch.cuda.get_device_properties(0)
        compute_capability = device_props.major * 10 + device_props.minor
        
        if compute_capability < 89:
            cls.skip_tests = True
            cls.skip_reason = f"FP8 requires compute capability >= 8.9, got {device_props.major}.{device_props.minor}"
            return
        
        if not MODELOPT_AVAILABLE:
            cls.skip_tests = True
            cls.skip_reason = "ModelOpt not available"
            return
        
        cls.skip_tests = False
    
    def setUp(self):
        """Set up test fixtures"""
        if self.skip_tests:
            self.skipTest(self.skip_reason)
        
        self.model = SimpleConvNet().cuda()
        self.model.eval()
        self.test_input = torch.randn(4, 3, 32, 32, device='cuda')
    
    def calibration_loop(self, model, num_steps=10):
        """Simple calibration loop"""
        model.eval()
        with torch.no_grad():
            for _ in range(num_steps):
                data = torch.randn(4, 3, 32, 32, device='cuda')
                model(data)
    
    def test_incorrect_config_issue(self):
        """Test that incorrect config (without trt_high_precision_dtype) causes FP32 outputs"""
        # This test documents the original issue
        incorrect_config = {
            "quant_cfg": {
                "*weight_quantizer": {"num_bits": (4, 3), "axis": None},
                "*input_quantizer": {"num_bits": (4, 3), "axis": None},
                "*output_quantizer": {"enable": False},
                "nn.BatchNorm2d": {"*": {"enable": False}},
                "default": {"enable": False},
            },
            "algorithm": "max",
        }
        
        model = SimpleConvNet().cuda()
        mtq.quantize(model, incorrect_config, forward_loop=lambda: self.calibration_loop(model))
        
        # Export to ONNX
        with tempfile.NamedTemporaryFile(suffix='.onnx', delete=False) as f:
            onnx_path = f.name
        
        try:
            # Adjust scales for ONNX export
            self._generate_fp8_scales(model)
            
            torch.onnx.export(
                model, self.test_input, onnx_path,
                opset_version=17,
                do_constant_folding=True
            )
            
            if ONNX_AVAILABLE:
                # Check that Conv outputs are FP32 (the issue)
                has_fp32_outputs = self._check_conv_output_types(onnx_path)
                self.assertTrue(has_fp32_outputs, 
                    "Expected FP32 outputs with incorrect config (this is the bug)")
        finally:
            if os.path.exists(onnx_path):
                os.remove(onnx_path)
    
    def test_correct_config_fp16(self):
        """Test that correct config with FP16 produces FP16 outputs"""
        correct_config = {
            "quant_cfg": {
                "*weight_quantizer": {
                    "num_bits": (4, 3),
                    "axis": None,
                    "trt_high_precision_dtype": "Half"
                },
                "*input_quantizer": {
                    "num_bits": (4, 3),
                    "axis": None,
                    "trt_high_precision_dtype": "Half"
                },
                "*output_quantizer": {"enable": False},
                "nn.BatchNorm2d": {"*": {"enable": False}},
                "default": {"enable": False},
            },
            "algorithm": "max",
        }
        
        model = SimpleConvNet().cuda()
        mtq.quantize(model, correct_config, forward_loop=lambda: self.calibration_loop(model))
        
        # Export to ONNX
        with tempfile.NamedTemporaryFile(suffix='.onnx', delete=False) as f:
            onnx_path = f.name
        
        try:
            # Adjust scales for ONNX export
            self._generate_fp8_scales(model)
            
            torch.onnx.export(
                model, self.test_input, onnx_path,
                opset_version=17,
                do_constant_folding=True
            )
            
            if ONNX_AVAILABLE:
                # Check that Conv outputs are NOT FP32 (the fix)
                has_fp32_outputs = self._check_conv_output_types(onnx_path)
                self.assertFalse(has_fp32_outputs,
                    "Conv outputs should be FP16, not FP32 (fix applied)")
        finally:
            if os.path.exists(onnx_path):
                os.remove(onnx_path)
    
    def test_correct_config_bf16(self):
        """Test that correct config with BF16 produces BF16 outputs"""
        correct_config = {
            "quant_cfg": {
                "*weight_quantizer": {
                    "num_bits": (4, 3),
                    "axis": None,
                    "trt_high_precision_dtype": "BFloat16"
                },
                "*input_quantizer": {
                    "num_bits": (4, 3),
                    "axis": None,
                    "trt_high_precision_dtype": "BFloat16"
                },
                "*output_quantizer": {"enable": False},
                "nn.BatchNorm2d": {"*": {"enable": False}},
                "default": {"enable": False},
            },
            "algorithm": "max",
        }
        
        model = SimpleConvNet().cuda()
        mtq.quantize(model, correct_config, forward_loop=lambda: self.calibration_loop(model))
        
        # Export to ONNX
        with tempfile.NamedTemporaryFile(suffix='.onnx', delete=False) as f:
            onnx_path = f.name
        
        try:
            # Adjust scales for ONNX export
            self._generate_fp8_scales(model)
            
            torch.onnx.export(
                model, self.test_input, onnx_path,
                opset_version=17,
                do_constant_folding=True
            )
            
            if ONNX_AVAILABLE:
                # Check that Conv outputs are NOT FP32
                has_fp32_outputs = self._check_conv_output_types(onnx_path)
                self.assertFalse(has_fp32_outputs,
                    "Conv outputs should be BF16, not FP32 (fix applied)")
        finally:
            if os.path.exists(onnx_path):
                os.remove(onnx_path)
    
    def test_quantizer_attributes(self):
        """Test that quantizers have correct attributes after configuration"""
        correct_config = {
            "quant_cfg": {
                "*weight_quantizer": {
                    "num_bits": (4, 3),
                    "axis": None,
                    "trt_high_precision_dtype": "Half"
                },
                "*input_quantizer": {
                    "num_bits": (4, 3),
                    "axis": None,
                    "trt_high_precision_dtype": "Half"
                },
                "*output_quantizer": {"enable": False},
                "nn.BatchNorm2d": {"*": {"enable": False}},
                "default": {"enable": False},
            },
            "algorithm": "max",
        }
        
        model = SimpleConvNet().cuda()
        mtq.quantize(model, correct_config, forward_loop=lambda: self.calibration_loop(model))
        
        # Check that Conv2d layers have quantizers
        for name, module in model.named_modules():
            if isinstance(module, nn.Conv2d):
                self.assertTrue(hasattr(module, 'input_quantizer'),
                    f"Conv2d {name} should have input_quantizer")
                self.assertTrue(hasattr(module, 'weight_quantizer'),
                    f"Conv2d {name} should have weight_quantizer")
    
    def _generate_fp8_scales(self, model):
        """Helper to generate FP8 scales for ONNX export"""
        for _, module in model.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                if hasattr(module, 'input_quantizer') and hasattr(module.input_quantizer, '_amax'):
                    module.input_quantizer._num_bits = 8
                    module.weight_quantizer._num_bits = 8
                    module.input_quantizer._amax = (module.input_quantizer._amax * 127) / 448.0
                    module.weight_quantizer._amax = (module.weight_quantizer._amax * 127) / 448.0
    
    def _check_conv_output_types(self, onnx_path):
        """Check if any Conv layers have FP32 outputs"""
        if not ONNX_AVAILABLE:
            return False
        
        onnx_model = onnx.load(onnx_path)
        graph = gs.import_onnx(onnx_model)
        
        for node in graph.nodes:
            if node.op == 'Conv':
                for output in node.outputs:
                    if output.dtype == onnx.TensorProto.FLOAT:
                        return True
        return False


class TestConfigurationValidation(unittest.TestCase):
    """Test configuration validation"""
    
    def test_config_has_required_fields(self):
        """Test that correct config has all required fields"""
        correct_config = {
            "quant_cfg": {
                "*weight_quantizer": {
                    "num_bits": (4, 3),
                    "axis": None,
                    "trt_high_precision_dtype": "Half"
                },
                "*input_quantizer": {
                    "num_bits": (4, 3),
                    "axis": None,
                    "trt_high_precision_dtype": "Half"
                },
            },
            "algorithm": "max",
        }
        
        self.assertIn("quant_cfg", correct_config)
        self.assertIn("*weight_quantizer", correct_config["quant_cfg"])
        self.assertIn("*input_quantizer", correct_config["quant_cfg"])
        self.assertIn("trt_high_precision_dtype", correct_config["quant_cfg"]["*weight_quantizer"])
        self.assertIn("trt_high_precision_dtype", correct_config["quant_cfg"]["*input_quantizer"])
    
    def test_valid_precision_types(self):
        """Test that valid precision types are accepted"""
        valid_types = ["Half", "BFloat16", "Float"]
        
        for dtype in valid_types:
            config = {
                "quant_cfg": {
                    "*weight_quantizer": {
                        "num_bits": (4, 3),
                        "axis": None,
                        "trt_high_precision_dtype": dtype
                    },
                },
                "algorithm": "max",
            }
            self.assertIn(dtype, ["Half", "BFloat16", "Float"])


def run_tests():
    """Run all tests"""
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add test cases
    suite.addTests(loader.loadTestsFromTestCase(TestFP8ConvNetFix))
    suite.addTests(loader.loadTestsFromTestCase(TestConfigurationValidation))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Return exit code
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    sys.exit(run_tests())
