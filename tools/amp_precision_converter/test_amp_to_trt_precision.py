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
Unit tests for AMP-Aware TensorRT Precision Converter
"""

import unittest
import tempfile
import os
import json
from amp_to_trt_precision import AMPPrecisionAnalyzer, PyTorchAMPTracer


class TestAMPPrecisionAnalyzer(unittest.TestCase):
    """Test cases for AMPPrecisionAnalyzer class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.analyzer = AMPPrecisionAnalyzer()
        self.temp_dir = tempfile.mkdtemp()
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_default_fp32_ops(self):
        """Test that default FP32 operations are correctly initialized."""
        # Check that common precision-sensitive ops are in the default list
        self.assertIn('LayerNorm', self.analyzer.fp32_ops)
        self.assertIn('Softmax', self.analyzer.fp32_ops)
        self.assertIn('Sigmoid', self.analyzer.fp32_ops)
        self.assertIn('Exp', self.analyzer.fp32_ops)
        self.assertIn('Log', self.analyzer.fp32_ops)
    
    def test_add_custom_fp32_ops(self):
        """Test adding custom FP32 operations."""
        custom_ops = ['CustomOp1', 'CustomOp2']
        self.analyzer.add_custom_fp32_ops(custom_ops)
        
        for op in custom_ops:
            self.assertIn(op, self.analyzer.fp32_ops)
    
    def test_remove_fp32_ops(self):
        """Test removing operations from FP32 list."""
        # Remove an operation
        self.analyzer.remove_fp32_ops(['Sigmoid'])
        self.assertNotIn('Sigmoid', self.analyzer.fp32_ops)
        
        # Other operations should still be present
        self.assertIn('Softmax', self.analyzer.fp32_ops)
    
    def test_analyze_from_pytorch_trace(self):
        """Test analyzing from PyTorch trace file."""
        # Create a mock trace file
        trace_data = {
            'layer1': {'dtype': 'float32', 'force_fp32': True},
            'layer2': {'dtype': 'float16', 'force_fp32': False},
            'layer3': {'dtype': 'float32', 'force_fp32': True},
        }
        
        trace_file = os.path.join(self.temp_dir, 'trace.json')
        with open(trace_file, 'w') as f:
            json.dump(trace_data, f)
        
        # Analyze trace
        precision_map = self.analyzer.analyze_from_pytorch_trace(trace_file)
        
        # Verify results
        self.assertEqual(precision_map['layer1'], 'FP32')
        self.assertEqual(precision_map['layer2'], 'FP16')
        self.assertEqual(precision_map['layer3'], 'FP32')
    
    def test_generate_trt_network_script(self):
        """Test generating TensorRT network postprocessing script."""
        # Set up some precision mappings
        self.analyzer.precision_map = {
            'layer1': 'FP32',
            'layer2': 'FP16',
            'layer3': 'FP32',
        }
        
        # Generate script
        script_path = os.path.join(self.temp_dir, 'trt_script.py')
        self.analyzer.generate_trt_network_script(script_path, 'obey')
        
        # Verify script was created
        self.assertTrue(os.path.exists(script_path))
        
        # Verify script content
        with open(script_path, 'r') as f:
            content = f.read()
        
        # Check that FP32 layers are in the script
        self.assertIn('layer1', content)
        self.assertIn('layer3', content)
        self.assertNotIn('layer2', content)  # FP16 layer should not be in FP32 list
        
        # Check that the postprocess function is defined
        self.assertIn('def postprocess(network):', content)
        self.assertIn('layer.precision = trt.float32', content)
    
    def test_generate_precision_report(self):
        """Test generating precision analysis report."""
        # Set up test data
        self.analyzer.precision_map = {
            'layer1': 'FP32',
            'layer2': 'FP16',
            'layer3': 'FP32',
            'layer4': 'FP16',
        }
        self.analyzer.layer_types = {
            'layer1': 'LayerNorm',
            'layer2': 'MatMul',
            'layer3': 'Softmax',
            'layer4': 'Add',
        }
        
        # Generate report
        report_path = os.path.join(self.temp_dir, 'report.json')
        self.analyzer.generate_precision_report(report_path)
        
        # Verify report was created
        self.assertTrue(os.path.exists(report_path))
        
        # Load and verify report content
        with open(report_path, 'r') as f:
            report = json.load(f)
        
        # Check summary
        self.assertEqual(report['summary']['total_layers'], 4)
        self.assertEqual(report['summary']['fp32_layers'], 2)
        self.assertEqual(report['summary']['fp16_layers'], 2)
        
        # Check FP32 layer types
        self.assertIn('LayerNorm', report['fp32_layer_types'])
        self.assertIn('Softmax', report['fp32_layer_types'])
        
        # Check layers
        self.assertEqual(report['layers']['layer1'], 'FP32')
        self.assertEqual(report['layers']['layer2'], 'FP16')


class TestONNXAnalysis(unittest.TestCase):
    """Test cases for ONNX model analysis."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.analyzer = AMPPrecisionAnalyzer()
        self.temp_dir = tempfile.mkdtemp()
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_analyze_simple_onnx_model(self):
        """Test analyzing a simple ONNX model."""
        try:
            import onnx
            from onnx import helper, TensorProto
        except ImportError:
            self.skipTest("ONNX not available")
        
        # Create a simple ONNX model with precision-sensitive operations
        # Input
        input_tensor = helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 10])
        output_tensor = helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 10])
        
        # Nodes
        softmax_node = helper.make_node('Softmax', ['input'], ['softmax_out'], name='Softmax_0')
        sigmoid_node = helper.make_node('Sigmoid', ['softmax_out'], ['output'], name='Sigmoid_0')
        
        # Graph
        graph = helper.make_graph(
            [softmax_node, sigmoid_node],
            'test_model',
            [input_tensor],
            [output_tensor]
        )
        
        # Model
        model = helper.make_model(graph, producer_name='test')
        
        # Save model
        model_path = os.path.join(self.temp_dir, 'test_model.onnx')
        onnx.save(model, model_path)
        
        # Analyze model
        precision_map = self.analyzer.analyze_onnx_model(model_path)
        
        # Verify that Softmax and Sigmoid are marked as FP32
        self.assertEqual(precision_map['Softmax_0'], 'FP32')
        self.assertEqual(precision_map['Sigmoid_0'], 'FP32')


class TestScriptGeneration(unittest.TestCase):
    """Test cases for TensorRT script generation."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_generated_script_is_valid_python(self):
        """Test that generated script is valid Python code."""
        analyzer = AMPPrecisionAnalyzer()
        analyzer.precision_map = {
            'layer1': 'FP32',
            'layer2': 'FP16',
        }
        
        script_path = os.path.join(self.temp_dir, 'test_script.py')
        analyzer.generate_trt_network_script(script_path)
        
        # Try to compile the generated script
        with open(script_path, 'r') as f:
            code = f.read()
        
        try:
            compile(code, script_path, 'exec')
        except SyntaxError as e:
            self.fail(f"Generated script has syntax error: {e}")
    
    def test_script_contains_postprocess_function(self):
        """Test that generated script contains required postprocess function."""
        analyzer = AMPPrecisionAnalyzer()
        analyzer.precision_map = {'layer1': 'FP32'}
        
        script_path = os.path.join(self.temp_dir, 'test_script.py')
        analyzer.generate_trt_network_script(script_path)
        
        with open(script_path, 'r') as f:
            content = f.read()
        
        # Check for required elements
        self.assertIn('def postprocess(network):', content)
        self.assertIn('import tensorrt as trt', content)
        self.assertIn('layer.precision = trt.float32', content)
        self.assertIn('layer.set_output_type', content)


class TestIntegration(unittest.TestCase):
    """Integration tests."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_end_to_end_workflow(self):
        """Test complete workflow from analysis to script generation."""
        try:
            import onnx
            from onnx import helper, TensorProto
        except ImportError:
            self.skipTest("ONNX not available")
        
        # Create a simple ONNX model
        input_tensor = helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 10])
        output_tensor = helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 10])
        
        layernorm_node = helper.make_node('LayerNormalization', ['input'], ['ln_out'], name='LayerNorm_0')
        softmax_node = helper.make_node('Softmax', ['ln_out'], ['output'], name='Softmax_0')
        
        graph = helper.make_graph(
            [layernorm_node, softmax_node],
            'integration_test_model',
            [input_tensor],
            [output_tensor]
        )
        
        model = helper.make_model(graph, producer_name='test')
        model_path = os.path.join(self.temp_dir, 'model.onnx')
        onnx.save(model, model_path)
        
        # Run complete workflow
        analyzer = AMPPrecisionAnalyzer()
        
        # Step 1: Analyze
        precision_map = analyzer.analyze_onnx_model(model_path)
        self.assertIsNotNone(precision_map)
        self.assertGreater(len(precision_map), 0)
        
        # Step 2: Generate script
        script_path = os.path.join(self.temp_dir, 'trt_script.py')
        analyzer.generate_trt_network_script(script_path)
        self.assertTrue(os.path.exists(script_path))
        
        # Step 3: Generate report
        report_path = os.path.join(self.temp_dir, 'report.json')
        analyzer.generate_precision_report(report_path)
        self.assertTrue(os.path.exists(report_path))
        
        # Verify report content
        with open(report_path, 'r') as f:
            report = json.load(f)
        
        self.assertIn('summary', report)
        self.assertIn('layers', report)
        self.assertEqual(report['summary']['total_layers'], 2)


def run_tests():
    """Run all tests."""
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add test cases
    suite.addTests(loader.loadTestsFromTestCase(TestAMPPrecisionAnalyzer))
    suite.addTests(loader.loadTestsFromTestCase(TestONNXAnalysis))
    suite.addTests(loader.loadTestsFromTestCase(TestScriptGeneration))
    suite.addTests(loader.loadTestsFromTestCase(TestIntegration))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_tests()
    exit(0 if success else 1)
