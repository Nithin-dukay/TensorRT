#!/usr/bin/env python3
"""
Example usage of the fixed ONNX to TensorRT INT8 QAT converter

This script demonstrates how to use the fixed converter for YOLOv8 QAT models.

SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
"""

import os
import json
import numpy as np
from onnx2trt_qat_fixed import onnx2trt


def create_sample_dynamic_range_file(output_path='sample_dynamic_range.json'):
    """
    Create a sample dynamic range JSON file for demonstration.
    
    In practice, this file should be generated during QAT training using
    the Ultralytics framework or NVIDIA's PyTorch Quantization toolkit.
    """
    # Sample dynamic ranges (these are examples - use actual values from your QAT training)
    dynamic_range = {
        "tensorrt": {
            "blob_range": {
                # Input tensor
                "images": 1.0,
                
                # Example layer outputs (replace with actual tensor names from your model)
                "/model.0/conv/Conv_output_0": 2.5,
                "/model.1/conv/Conv_output_0": 3.2,
                "/model.2/cv1/conv/Conv_output_0": 2.8,
                "/model.2/cv2/conv/Conv_output_0": 3.1,
                
                # Detection head outputs
                "/model.22/cv2.0/cv2.0.2/Conv_output_0": 4.5,
                "/model.22/cv3.0/cv3.0.2/Conv_output_0": 5.2,
                
                # Final outputs
                "output0": 10.0,
            }
        }
    }
    
    with open(output_path, 'w') as f:
        json.dump(dynamic_range, f, indent=2)
    
    print(f"Created sample dynamic range file: {output_path}")
    return output_path


def example_fp32_conversion():
    """Example: Convert ONNX model to FP32 TensorRT engine"""
    print("\n" + "="*60)
    print("Example 1: FP32 Engine Conversion")
    print("="*60)
    
    onnx_model_path = "yolov8n.onnx"  # Replace with your model path
    engine_path = "yolov8n_fp32.engine"
    
    if not os.path.exists(onnx_model_path):
        print(f"Note: {onnx_model_path} not found. This is just an example.")
        print("Replace with your actual ONNX model path.")
        return
    
    try:
        engine = onnx2trt(
            onnx_model=onnx_model_path,
            trt_path=engine_path,
            batch_size=1,
            mode='fp32',
            max_workspace_size=2 * (1024 ** 3)  # 2 GB
        )
        print(f"✓ FP32 engine created successfully: {engine_path}")
    except Exception as e:
        print(f"✗ Error: {e}")


def example_fp16_conversion():
    """Example: Convert ONNX model to FP16 TensorRT engine"""
    print("\n" + "="*60)
    print("Example 2: FP16 Engine Conversion")
    print("="*60)
    
    onnx_model_path = "yolov8n.onnx"  # Replace with your model path
    engine_path = "yolov8n_fp16.engine"
    
    if not os.path.exists(onnx_model_path):
        print(f"Note: {onnx_model_path} not found. This is just an example.")
        print("Replace with your actual ONNX model path.")
        return
    
    try:
        engine = onnx2trt(
            onnx_model=onnx_model_path,
            trt_path=engine_path,
            batch_size=1,
            mode='fp16',
            max_workspace_size=2 * (1024 ** 3)  # 2 GB
        )
        print(f"✓ FP16 engine created successfully: {engine_path}")
    except Exception as e:
        print(f"✗ Error: {e}")


def example_int8_qat_conversion():
    """Example: Convert ONNX QAT model to INT8 TensorRT engine"""
    print("\n" + "="*60)
    print("Example 3: INT8 QAT Engine Conversion")
    print("="*60)
    
    onnx_model_path = "yolov8n_qat.onnx"  # Replace with your QAT model path
    dynamic_range_path = "dynamic_range.json"  # Replace with your dynamic range file
    engine_path = "yolov8n_int8.engine"
    
    # Create a sample dynamic range file for demonstration
    if not os.path.exists(dynamic_range_path):
        print("Creating sample dynamic range file...")
        dynamic_range_path = create_sample_dynamic_range_file(dynamic_range_path)
    
    if not os.path.exists(onnx_model_path):
        print(f"Note: {onnx_model_path} not found. This is just an example.")
        print("Replace with your actual QAT ONNX model path.")
        print("\nTo create a QAT model with Ultralytics:")
        print("  1. Train with QAT: model.train(data='coco.yaml', int8=True)")
        print("  2. Export: model.export(format='onnx', int8=True)")
        return
    
    try:
        engine = onnx2trt(
            onnx_model=onnx_model_path,
            trt_path=engine_path,
            batch_size=1,
            mode='int8',
            dynamic_range_file=dynamic_range_path,
            max_workspace_size=4 * (1024 ** 3)  # 4 GB (INT8 may need more workspace)
        )
        print(f"✓ INT8 engine created successfully: {engine_path}")
    except Exception as e:
        print(f"✗ Error: {e}")


def example_with_error_handling():
    """Example: Comprehensive error handling"""
    print("\n" + "="*60)
    print("Example 4: Conversion with Error Handling")
    print("="*60)
    
    onnx_model_path = "model.onnx"
    dynamic_range_path = "dynamic_range.json"
    engine_path = "model_int8.engine"
    
    # Validate inputs
    if not os.path.exists(onnx_model_path):
        print(f"✗ Error: ONNX model not found: {onnx_model_path}")
        return
    
    if not os.path.exists(dynamic_range_path):
        print(f"✗ Error: Dynamic range file not found: {dynamic_range_path}")
        print("  Generate this file during QAT training or use the sample generator.")
        return
    
    # Validate dynamic range file
    try:
        with open(dynamic_range_path, 'r') as f:
            dr_data = json.load(f)
        
        # Check structure
        if 'tensorrt' in dr_data and 'blob_range' in dr_data['tensorrt']:
            blob_range = dr_data['tensorrt']['blob_range']
        elif 'blob_range' in dr_data:
            blob_range = dr_data['blob_range']
        else:
            print("✗ Error: Invalid dynamic range file structure")
            print("  Expected: {'tensorrt': {'blob_range': {...}}} or {'blob_range': {...}}")
            return
        
        print(f"✓ Dynamic range file valid: {len(blob_range)} entries")
        
    except json.JSONDecodeError as e:
        print(f"✗ Error: Invalid JSON in dynamic range file: {e}")
        return
    
    # Build engine with error handling
    try:
        print("\nBuilding INT8 engine...")
        engine = onnx2trt(
            onnx_model=onnx_model_path,
            trt_path=engine_path,
            batch_size=1,
            mode='int8',
            dynamic_range_file=dynamic_range_path,
            max_workspace_size=4 * (1024 ** 3),
            log_level=trt.Logger.INFO
        )
        
        print(f"\n✓ SUCCESS: Engine built and saved to {engine_path}")
        print(f"  Engine size: {os.path.getsize(engine_path) / (1024**2):.2f} MB")
        
    except RuntimeError as e:
        print(f"\n✗ Runtime Error: {e}")
        print("\nTroubleshooting steps:")
        print("  1. Check TensorRT logs above for specific errors")
        print("  2. Verify all tensors have dynamic ranges")
        print("  3. Try building FP16 engine first to validate ONNX model")
        print("  4. Increase workspace size if out of memory")
        
    except Exception as e:
        print(f"\n✗ Unexpected Error: {e}")


def print_usage_instructions():
    """Print usage instructions"""
    print("\n" + "="*60)
    print("Usage Instructions")
    print("="*60)
    
    print("\n1. Prepare your QAT model:")
    print("   - Train YOLOv8 with QAT using Ultralytics framework")
    print("   - Export to ONNX with quantization info")
    print("   - Generate dynamic_range.json file")
    
    print("\n2. Run the converter:")
    print("   python onnx2trt_qat_fixed.py \\")
    print("       model.onnx \\")
    print("       output.engine \\")
    print("       --mode int8 \\")
    print("       --dynamic-range dynamic_range.json \\")
    print("       --workspace 4096")
    
    print("\n3. Verify the engine:")
    print("   - Check engine file is created")
    print("   - Run inference and compare with ONNX/PyTorch")
    print("   - Measure accuracy and performance")
    
    print("\n4. Common issues:")
    print("   - 'Impossible to reformat': Missing dynamic ranges or format mismatch")
    print("   - 'Illegal memory access': Invalid dynamic range values")
    print("   - 'Out of memory': Increase workspace size")
    
    print("\nFor more details, see ISSUE_4532_SOLUTION.md")


def main():
    """Main function to run examples"""
    print("="*60)
    print("ONNX to TensorRT INT8 QAT Converter - Examples")
    print("="*60)
    
    # Print usage instructions
    print_usage_instructions()
    
    # Run examples (these will show how to use the converter)
    # Uncomment the examples you want to run:
    
    # example_fp32_conversion()
    # example_fp16_conversion()
    # example_int8_qat_conversion()
    # example_with_error_handling()
    
    print("\n" + "="*60)
    print("Examples completed. Uncomment specific examples in main() to run them.")
    print("="*60)


if __name__ == '__main__':
    main()
