#!/usr/bin/env python3
"""
TensorRT QDQ Model Test Script
===============================

This script helps test if your TensorRT installation can handle QDQ models
and provides diagnostic information.

Usage:
    python test_tensorrt_qdq.py [--model path/to/model.onnx]
"""

import argparse
import sys
import os

def check_imports():
    """Check if required packages are installed."""
    print("=" * 80)
    print("Checking Python Package Dependencies")
    print("=" * 80)
    
    packages = {
        'onnx': 'ONNX',
        'onnxruntime': 'ONNX Runtime',
        'numpy': 'NumPy',
        'tensorrt': 'TensorRT Python API'
    }
    
    optional_packages = {
        'onnx_graphsurgeon': 'ONNX GraphSurgeon',
        'cuda': 'CUDA Python',
        'pycuda': 'PyCUDA'
    }
    
    all_ok = True
    
    # Check required packages
    print("\nRequired Packages:")
    for module, name in packages.items():
        try:
            mod = __import__(module)
            version = getattr(mod, '__version__', 'unknown')
            print(f"  ✓ {name:20s} : {version}")
        except ImportError:
            print(f"  ✗ {name:20s} : NOT INSTALLED")
            all_ok = False
    
    # Check optional packages
    print("\nOptional Packages:")
    for module, name in optional_packages.items():
        try:
            mod = __import__(module)
            version = getattr(mod, '__version__', 'unknown')
            print(f"  ✓ {name:20s} : {version}")
        except ImportError:
            print(f"  - {name:20s} : not installed (optional)")
    
    return all_ok


def check_tensorrt():
    """Check TensorRT installation and version."""
    print("\n" + "=" * 80)
    print("Checking TensorRT Installation")
    print("=" * 80)
    
    try:
        import tensorrt as trt
        
        print(f"\n✓ TensorRT Python API is installed")
        print(f"  Version: {trt.__version__}")
        
        # Parse version
        version_parts = trt.__version__.split('.')
        major = int(version_parts[0])
        minor = int(version_parts[1]) if len(version_parts) > 1 else 0
        
        print(f"\n  TensorRT {major}.{minor} Analysis:")
        
        if major < 8:
            print("  ⚠️  WARNING: TensorRT version is very old")
            print("  ⚠️  QDQ support is limited or unavailable")
            return False
        elif major == 8 and minor < 5:
            print("  ⚠️  WARNING: TensorRT 8.4 and earlier have known QDQ issues")
            print("  ⚠️  Upgrade to TensorRT 8.5+ is strongly recommended")
            print("  ⚠️  Issue #4600 affects this version")
            return False
        elif major == 8 and minor >= 5:
            print("  ✓ TensorRT 8.5+ has improved QDQ support")
            print("  ✓ Should handle most QDQ models correctly")
            return True
        elif major >= 10:
            print("  ✓ TensorRT 10+ has excellent QDQ support")
            print("  ✓ Includes INT4 quantization and advanced features")
            return True
        else:
            print("  ✓ TensorRT version should support QDQ models")
            return True
            
    except ImportError:
        print("\n✗ TensorRT Python API is NOT installed")
        print("\nTo install TensorRT:")
        print("  1. Download from: https://developer.nvidia.com/tensorrt")
        print("  2. Or use pip: pip install tensorrt")
        return False
    except Exception as e:
        print(f"\n✗ Error checking TensorRT: {e}")
        return False


def check_cuda():
    """Check CUDA installation."""
    print("\n" + "=" * 80)
    print("Checking CUDA Installation")
    print("=" * 80)
    
    # Check CUDA via nvidia-smi
    import subprocess
    
    try:
        result = subprocess.run(['nvidia-smi'], 
                              capture_output=True, 
                              text=True, 
                              timeout=5)
        
        if result.returncode == 0:
            print("\n✓ NVIDIA GPU detected")
            
            # Extract CUDA version from nvidia-smi output
            for line in result.stdout.split('\n'):
                if 'CUDA Version' in line:
                    print(f"  {line.strip()}")
                    break
            
            # Show GPU info
            lines = result.stdout.split('\n')
            for i, line in enumerate(lines):
                if '|' in line and 'Name' in line:
                    # Print GPU table header and data
                    for j in range(i, min(i+5, len(lines))):
                        if lines[j].strip():
                            print(f"  {lines[j]}")
            
            return True
        else:
            print("\n✗ nvidia-smi command failed")
            return False
            
    except FileNotFoundError:
        print("\n✗ nvidia-smi not found")
        print("  CUDA/NVIDIA drivers may not be installed")
        return False
    except subprocess.TimeoutExpired:
        print("\n✗ nvidia-smi timed out")
        return False
    except Exception as e:
        print(f"\n✗ Error checking CUDA: {e}")
        return False


def test_model(model_path):
    """Test a specific ONNX model."""
    print("\n" + "=" * 80)
    print(f"Testing ONNX Model: {model_path}")
    print("=" * 80)
    
    if not os.path.exists(model_path):
        print(f"\n✗ Model file not found: {model_path}")
        return False
    
    try:
        import onnx
        
        print("\nLoading model...")
        model = onnx.load(model_path)
        
        print("✓ Model loaded successfully")
        
        # Get model info
        graph = model.graph
        print(f"\nModel Information:")
        print(f"  IR Version: {model.ir_version}")
        print(f"  Producer: {model.producer_name} {model.producer_version}")
        print(f"  Nodes: {len(graph.node)}")
        print(f"  Inputs: {len(graph.input)}")
        print(f"  Outputs: {len(graph.output)}")
        
        # Count QDQ nodes
        q_count = sum(1 for node in graph.node if node.op_type == 'QuantizeLinear')
        dq_count = sum(1 for node in graph.node if node.op_type == 'DequantizeLinear')
        
        print(f"\nQuantization Information:")
        print(f"  QuantizeLinear nodes: {q_count}")
        print(f"  DequantizeLinear nodes: {dq_count}")
        
        if q_count > 0 or dq_count > 0:
            print(f"  ✓ This is a QDQ (Quantized) model")
            
            # Check for problematic patterns
            layernorm_count = sum(1 for node in graph.node 
                                if 'LayerNorm' in node.op_type or 
                                   'InstanceNormalization' in node.op_type)
            matmul_count = sum(1 for node in graph.node if node.op_type == 'MatMul')
            
            print(f"\nPotential Issue Indicators:")
            print(f"  LayerNorm/InstanceNorm nodes: {layernorm_count}")
            print(f"  MatMul nodes: {matmul_count}")
            
            if layernorm_count > 0 and (q_count > 0 or dq_count > 0):
                print(f"\n  ⚠️  WARNING: Model has LayerNorm + QDQ nodes")
                print(f"  ⚠️  This pattern is known to cause issues in TensorRT 8.4")
                print(f"  ⚠️  Recommendation: Use ISSUE_4600_FIX_SCRIPT.py to optimize")
        else:
            print(f"  - This is NOT a quantized model")
        
        # Check model validity
        print(f"\nValidating model...")
        onnx.checker.check_model(model)
        print(f"✓ Model is valid")
        
        return True
        
    except Exception as e:
        print(f"\n✗ Error testing model: {e}")
        import traceback
        traceback.print_exc()
        return False


def print_recommendations(trt_ok, cuda_ok):
    """Print recommendations based on test results."""
    print("\n" + "=" * 80)
    print("Recommendations")
    print("=" * 80)
    
    if not trt_ok:
        print("\n⚠️  TensorRT Issues Detected:")
        print("  1. Upgrade to TensorRT 8.5 or later")
        print("  2. For Jetson/Orin: Upgrade to JetPack 5.1+")
        print("  3. For x86_64: Download from https://developer.nvidia.com/tensorrt")
        print("  4. Or install via pip: pip install tensorrt")
    
    if not cuda_ok:
        print("\n⚠️  CUDA Issues Detected:")
        print("  1. Install NVIDIA drivers")
        print("  2. Install CUDA Toolkit")
        print("  3. Verify with: nvidia-smi")
    
    if trt_ok and cuda_ok:
        print("\n✓ Your system appears ready for TensorRT QDQ models")
        print("\nNext Steps:")
        print("  1. Test your model with: python test_tensorrt_qdq.py --model your_model.onnx")
        print("  2. If issues occur, use: python ISSUE_4600_FIX_SCRIPT.py")
        print("  3. Build engine with: trtexec --onnx=model.onnx --int8 --fp16")
    
    print("\n" + "=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description='Test TensorRT QDQ model compatibility',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument('--model', '-m',
                       help='Path to ONNX model to test')
    
    args = parser.parse_args()
    
    print("\n" + "=" * 80)
    print("TensorRT QDQ Model Compatibility Test")
    print("=" * 80)
    print("\nThis script will check:")
    print("  1. Python package dependencies")
    print("  2. TensorRT installation and version")
    print("  3. CUDA/GPU availability")
    if args.model:
        print(f"  4. Your ONNX model: {args.model}")
    print("")
    
    # Run checks
    imports_ok = check_imports()
    trt_ok = check_tensorrt()
    cuda_ok = check_cuda()
    
    model_ok = True
    if args.model:
        model_ok = test_model(args.model)
    
    # Print recommendations
    print_recommendations(trt_ok, cuda_ok)
    
    # Summary
    print("\nTest Summary:")
    print(f"  Python Packages: {'✓ OK' if imports_ok else '✗ ISSUES'}")
    print(f"  TensorRT:        {'✓ OK' if trt_ok else '✗ ISSUES'}")
    print(f"  CUDA/GPU:        {'✓ OK' if cuda_ok else '✗ ISSUES'}")
    if args.model:
        print(f"  Model Test:      {'✓ OK' if model_ok else '✗ ISSUES'}")
    
    print("\n" + "=" * 80)
    
    # Return exit code
    if imports_ok and trt_ok and cuda_ok and model_ok:
        return 0
    else:
        return 1


if __name__ == '__main__':
    sys.exit(main())
