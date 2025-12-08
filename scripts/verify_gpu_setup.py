#!/usr/bin/env python3
"""
TensorRT GPU Setup Verification Script

This script verifies that your system is properly configured for TensorRT
with ONNX support on NVIDIA GPUs with compute capability SM 7.5 or higher.

Usage:
    python3 verify_gpu_setup.py
"""

import sys
import subprocess
import platform

def print_header(text):
    """Print a formatted header"""
    print("\n" + "=" * 70)
    print(f"  {text}")
    print("=" * 70)

def print_success(text):
    """Print success message"""
    print(f"✅ {text}")

def print_error(text):
    """Print error message"""
    print(f"❌ {text}")

def print_warning(text):
    """Print warning message"""
    print(f"⚠️  {text}")

def print_info(text):
    """Print info message"""
    print(f"ℹ️  {text}")

def check_python_version():
    """Check Python version"""
    print_header("Python Version Check")
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major == 3 and version.minor >= 10:
        print_success(f"Python {version.major}.{version.minor} is supported")
        return True
    else:
        print_error(f"Python {version.major}.{version.minor} is not supported")
        print_info("TensorRT requires Python 3.10 or higher")
        return False

def check_os():
    """Check operating system"""
    print_header("Operating System Check")
    os_name = platform.system()
    os_version = platform.release()
    print(f"OS: {os_name} {os_version}")
    
    if os_name in ["Linux", "Windows"]:
        print_success(f"{os_name} is supported")
        return True
    else:
        print_warning(f"{os_name} may not be fully supported")
        return True

def check_nvidia_driver():
    """Check NVIDIA driver installation"""
    print_header("NVIDIA Driver Check")
    try:
        result = subprocess.run(
            ['nvidia-smi'],
            capture_output=True,
            text=True,
            timeout=5
        )
        
        if result.returncode == 0:
            print_success("NVIDIA driver is installed")
            print("\nGPU Information:")
            print(result.stdout)
            return True
        else:
            print_error("nvidia-smi command failed")
            return False
    except FileNotFoundError:
        print_error("nvidia-smi not found")
        print_info("Please install NVIDIA drivers from: https://www.nvidia.com/Download/index.aspx")
        return False
    except subprocess.TimeoutExpired:
        print_error("nvidia-smi command timed out")
        return False
    except Exception as e:
        print_error(f"Error checking NVIDIA driver: {e}")
        return False

def check_gpu_compute_capability():
    """Check GPU compute capability"""
    print_header("GPU Compute Capability Check")
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=name,compute_cap', '--format=csv,noheader'],
            capture_output=True,
            text=True,
            timeout=5
        )
        
        if result.returncode == 0:
            gpus = result.stdout.strip().split('\n')
            all_compatible = True
            
            for i, gpu_info in enumerate(gpus):
                parts = gpu_info.split(',')
                if len(parts) >= 2:
                    gpu_name = parts[0].strip()
                    compute_cap = parts[1].strip()
                    
                    print(f"\nGPU {i}: {gpu_name}")
                    print(f"Compute Capability: {compute_cap}")
                    
                    try:
                        major, minor = map(int, compute_cap.split('.'))
                        capability = major + minor / 10.0
                        
                        if capability >= 7.5:
                            print_success(f"SM {compute_cap} is supported (>= SM 7.5)")
                        else:
                            print_error(f"SM {compute_cap} is NOT supported (requires >= SM 7.5)")
                            all_compatible = False
                    except ValueError:
                        print_warning(f"Could not parse compute capability: {compute_cap}")
                        all_compatible = False
            
            return all_compatible
        else:
            print_error("Failed to query GPU compute capability")
            return False
    except FileNotFoundError:
        print_error("nvidia-smi not found")
        return False
    except Exception as e:
        print_error(f"Error checking compute capability: {e}")
        return False

def check_cuda():
    """Check CUDA installation"""
    print_header("CUDA Check")
    
    # Try nvcc first
    try:
        result = subprocess.run(
            ['nvcc', '--version'],
            capture_output=True,
            text=True,
            timeout=5
        )
        
        if result.returncode == 0:
            print_success("CUDA toolkit is installed")
            print(result.stdout)
            return True
    except FileNotFoundError:
        pass
    except Exception as e:
        print_warning(f"Error checking nvcc: {e}")
    
    # Try checking with Python packages
    try:
        import torch
        if torch.cuda.is_available():
            print_success(f"CUDA is available via PyTorch")
            print(f"CUDA version: {torch.version.cuda}")
            return True
    except ImportError:
        pass
    
    print_warning("CUDA toolkit not found via nvcc or PyTorch")
    print_info("CUDA is required for TensorRT. Download from: https://developer.nvidia.com/cuda-downloads")
    return False

def check_tensorrt():
    """Check TensorRT installation"""
    print_header("TensorRT Check")
    try:
        import tensorrt as trt
        print_success("TensorRT is installed")
        print(f"TensorRT version: {trt.__version__}")
        
        # Check builder capabilities
        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        
        print(f"\nTensorRT Capabilities:")
        print(f"  Max batch size: {builder.max_batch_size}")
        print(f"  Platform has fast FP16: {builder.platform_has_fast_fp16}")
        print(f"  Platform has fast INT8: {builder.platform_has_fast_int8}")
        
        return True
    except ImportError:
        print_error("TensorRT is not installed")
        print_info("Install with: pip install tensorrt")
        return False
    except Exception as e:
        print_error(f"Error checking TensorRT: {e}")
        return False

def check_onnx():
    """Check ONNX installation"""
    print_header("ONNX Support Check")
    try:
        import onnx
        print_success("ONNX is installed")
        print(f"ONNX version: {onnx.__version__}")
        
        # Check ONNX parser in TensorRT
        try:
            import tensorrt as trt
            logger = trt.Logger(trt.Logger.WARNING)
            builder = trt.Builder(logger)
            network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
            parser = trt.OnnxParser(network, logger)
            
            print_success("TensorRT ONNX parser is available")
            print(f"Supported ONNX opset: {parser.get_supported_opset()}")
            return True
        except Exception as e:
            print_error(f"TensorRT ONNX parser error: {e}")
            return False
            
    except ImportError:
        print_error("ONNX is not installed")
        print_info("Install with: pip install onnx")
        return False

def check_optional_packages():
    """Check optional but recommended packages"""
    print_header("Optional Packages Check")
    
    packages = {
        'numpy': 'NumPy',
        'onnxruntime': 'ONNX Runtime',
        'torch': 'PyTorch',
        'pycuda': 'PyCUDA',
    }
    
    for package, name in packages.items():
        try:
            module = __import__(package)
            version = getattr(module, '__version__', 'unknown')
            print_success(f"{name} is installed (version: {version})")
        except ImportError:
            print_info(f"{name} is not installed (optional)")

def print_summary(results):
    """Print summary of all checks"""
    print_header("Summary")
    
    total = len(results)
    passed = sum(results.values())
    
    print(f"\nChecks passed: {passed}/{total}")
    
    if passed == total:
        print_success("All checks passed! Your system is ready for TensorRT with ONNX support.")
        print("\nNext steps:")
        print("  1. Read the setup guide: TENSORRT_SETUP_GUIDE.md")
        print("  2. Try the quick start example: examples/quickstart_onnx/quickstart_onnx.py")
        print("  3. Explore samples in the samples/ directory")
        return True
    else:
        print_error("Some checks failed. Please address the issues above.")
        print("\nFailed checks:")
        for check, passed in results.items():
            if not passed:
                print(f"  - {check}")
        print("\nRefer to TENSORRT_SETUP_GUIDE.md for detailed setup instructions.")
        return False

def main():
    """Main verification function"""
    print("\n" + "=" * 70)
    print("  TensorRT GPU Setup Verification")
    print("  For NVIDIA GPUs with SM 7.5+ and ONNX Support")
    print("=" * 70)
    
    results = {}
    
    # Run all checks
    results['Python Version'] = check_python_version()
    results['Operating System'] = check_os()
    results['NVIDIA Driver'] = check_nvidia_driver()
    results['GPU Compute Capability'] = check_gpu_compute_capability()
    results['CUDA'] = check_cuda()
    results['TensorRT'] = check_tensorrt()
    results['ONNX Support'] = check_onnx()
    
    # Optional checks (don't affect overall result)
    check_optional_packages()
    
    # Print summary
    success = print_summary(results)
    
    # Exit with appropriate code
    sys.exit(0 if success else 1)

if __name__ == "__main__":
    main()
