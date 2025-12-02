#!/usr/bin/env python3
"""
TensorRT System Compatibility Checker

This script checks if your system meets the requirements for TensorRT installation
with ONNX support on NVIDIA hardware with SM 7.5 or higher capability.

Usage:
    python3 check_system_compatibility.py
"""

import sys
import subprocess
import platform
import os

# Color codes for terminal output
class Colors:
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    BLUE = '\033[94m'
    BOLD = '\033[1m'
    END = '\033[0m'

def print_header(text):
    """Print a formatted header"""
    print(f"\n{Colors.BOLD}{Colors.BLUE}{'='*70}{Colors.END}")
    print(f"{Colors.BOLD}{Colors.BLUE}{text:^70}{Colors.END}")
    print(f"{Colors.BOLD}{Colors.BLUE}{'='*70}{Colors.END}\n")

def print_success(text):
    """Print success message"""
    print(f"{Colors.GREEN}✓ {text}{Colors.END}")

def print_warning(text):
    """Print warning message"""
    print(f"{Colors.YELLOW}⚠ {text}{Colors.END}")

def print_error(text):
    """Print error message"""
    print(f"{Colors.RED}✗ {text}{Colors.END}")

def print_info(text):
    """Print info message"""
    print(f"  {text}")

def check_python_version():
    """Check if Python version is compatible"""
    print_header("Python Version Check")
    
    version = sys.version_info
    version_str = f"{version.major}.{version.minor}.{version.micro}"
    
    print_info(f"Python version: {version_str}")
    
    if version.major == 3 and version.minor >= 10 and version.minor <= 13:
        print_success(f"Python {version_str} is supported (3.10-3.13 required)")
        return True
    else:
        print_error(f"Python {version_str} is not supported")
        print_info("TensorRT requires Python 3.10, 3.11, 3.12, or 3.13")
        return False

def check_os():
    """Check operating system"""
    print_header("Operating System Check")
    
    os_name = platform.system()
    os_version = platform.release()
    
    print_info(f"Operating System: {os_name} {os_version}")
    
    if os_name in ["Linux", "Windows"]:
        print_success(f"{os_name} is supported")
        return True
    else:
        print_warning(f"{os_name} may not be fully supported")
        print_info("TensorRT officially supports Linux and Windows")
        return False

def check_nvidia_driver():
    """Check if NVIDIA driver is installed"""
    print_header("NVIDIA Driver Check")
    
    try:
        result = subprocess.run(['nvidia-smi'], 
                              capture_output=True, 
                              text=True, 
                              timeout=5)
        
        if result.returncode == 0:
            # Parse nvidia-smi output
            lines = result.stdout.split('\n')
            driver_version = None
            cuda_version = None
            
            for line in lines:
                if 'Driver Version:' in line:
                    parts = line.split('Driver Version:')[1].split()
                    if parts:
                        driver_version = parts[0]
                if 'CUDA Version:' in line:
                    parts = line.split('CUDA Version:')[1].split()
                    if parts:
                        cuda_version = parts[0]
            
            if driver_version:
                print_info(f"NVIDIA Driver Version: {driver_version}")
                print_success("NVIDIA driver is installed")
            
            if cuda_version:
                print_info(f"CUDA Version (from driver): {cuda_version}")
            
            return True
        else:
            print_error("nvidia-smi command failed")
            print_info("NVIDIA driver may not be installed or not working properly")
            return False
            
    except FileNotFoundError:
        print_error("nvidia-smi not found")
        print_info("NVIDIA driver is not installed")
        print_info("Install from: https://www.nvidia.com/Download/index.aspx")
        return False
    except subprocess.TimeoutExpired:
        print_error("nvidia-smi command timed out")
        return False
    except Exception as e:
        print_error(f"Error checking NVIDIA driver: {str(e)}")
        return False

def check_gpu_compute_capability():
    """Check GPU compute capability using multiple methods"""
    print_header("GPU Compute Capability Check")
    
    # Method 1: Try using pynvml (nvidia-ml-py)
    try:
        import pynvml
        
        pynvml.nvmlInit()
        device_count = pynvml.nvmlDeviceGetCount()
        
        print_info(f"Found {device_count} NVIDIA GPU(s)")
        
        all_compatible = True
        for i in range(device_count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            name = pynvml.nvmlDeviceGetName(handle)
            
            # Get compute capability
            major = pynvml.nvmlDeviceGetCudaComputeCapability(handle)[0]
            minor = pynvml.nvmlDeviceGetCudaComputeCapability(handle)[1]
            
            compute_cap = major * 10 + minor
            
            print_info(f"\nGPU {i}: {name}")
            print_info(f"  Compute Capability: SM {major}.{minor}")
            
            if compute_cap >= 75:
                print_success(f"  GPU {i} is compatible (SM 7.5+ required)")
            else:
                print_error(f"  GPU {i} is NOT compatible (SM {major}.{minor} < 7.5)")
                all_compatible = False
        
        pynvml.nvmlShutdown()
        return all_compatible
        
    except ImportError:
        print_warning("pynvml not installed, trying alternative methods...")
        
        # Method 2: Try using PyTorch
        try:
            import torch
            
            if torch.cuda.is_available():
                device_count = torch.cuda.device_count()
                print_info(f"Found {device_count} CUDA device(s) via PyTorch")
                
                all_compatible = True
                for i in range(device_count):
                    props = torch.cuda.get_device_properties(i)
                    compute_cap = props.major * 10 + props.minor
                    
                    print_info(f"\nGPU {i}: {props.name}")
                    print_info(f"  Compute Capability: SM {props.major}.{props.minor}")
                    
                    if compute_cap >= 75:
                        print_success(f"  GPU {i} is compatible (SM 7.5+ required)")
                    else:
                        print_error(f"  GPU {i} is NOT compatible (SM {props.major}.{props.minor} < 7.5)")
                        all_compatible = False
                
                return all_compatible
            else:
                print_error("No CUDA devices found via PyTorch")
                return False
                
        except ImportError:
            print_warning("PyTorch not installed, trying nvidia-smi...")
            
            # Method 3: Parse nvidia-smi output
            try:
                result = subprocess.run(['nvidia-smi', '--query-gpu=name,compute_cap', '--format=csv,noheader'],
                                      capture_output=True,
                                      text=True,
                                      timeout=5)
                
                if result.returncode == 0:
                    lines = result.stdout.strip().split('\n')
                    all_compatible = True
                    
                    for i, line in enumerate(lines):
                        parts = line.split(',')
                        if len(parts) >= 2:
                            name = parts[0].strip()
                            compute_cap_str = parts[1].strip()
                            
                            try:
                                major, minor = map(int, compute_cap_str.split('.'))
                                compute_cap = major * 10 + minor
                                
                                print_info(f"\nGPU {i}: {name}")
                                print_info(f"  Compute Capability: SM {major}.{minor}")
                                
                                if compute_cap >= 75:
                                    print_success(f"  GPU {i} is compatible (SM 7.5+ required)")
                                else:
                                    print_error(f"  GPU {i} is NOT compatible (SM {major}.{minor} < 7.5)")
                                    all_compatible = False
                            except ValueError:
                                print_warning(f"  Could not parse compute capability: {compute_cap_str}")
                    
                    return all_compatible
                else:
                    print_error("Could not query GPU compute capability")
                    return False
                    
            except Exception as e:
                print_error(f"Error checking GPU: {str(e)}")
                print_info("\nTo check manually, run:")
                print_info("  nvidia-smi --query-gpu=name,compute_cap --format=csv")
                return False
    
    except Exception as e:
        print_error(f"Unexpected error: {str(e)}")
        return False

def check_cuda_installation():
    """Check if CUDA toolkit is installed"""
    print_header("CUDA Toolkit Check")
    
    # Check for nvcc
    try:
        result = subprocess.run(['nvcc', '--version'],
                              capture_output=True,
                              text=True,
                              timeout=5)
        
        if result.returncode == 0:
            # Parse version
            for line in result.stdout.split('\n'):
                if 'release' in line.lower():
                    print_info(f"CUDA Toolkit: {line.strip()}")
                    print_success("CUDA toolkit is installed")
                    return True
            
            print_success("CUDA toolkit is installed")
            return True
        else:
            print_warning("nvcc command failed")
            return False
            
    except FileNotFoundError:
        print_warning("nvcc not found in PATH")
        print_info("CUDA toolkit may not be installed or not in PATH")
        print_info("Download from: https://developer.nvidia.com/cuda-downloads")
        
        # Check common CUDA installation paths
        cuda_paths = [
            "/usr/local/cuda",
            "/usr/local/cuda-13.0",
            "/usr/local/cuda-12.9",
            "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA"
        ]
        
        for path in cuda_paths:
            if os.path.exists(path):
                print_info(f"Found CUDA installation at: {path}")
                print_info("Add to PATH: export PATH={path}/bin:$PATH")
                return True
        
        return False
    except Exception as e:
        print_error(f"Error checking CUDA: {str(e)}")
        return False

def check_tensorrt_installation():
    """Check if TensorRT is already installed"""
    print_header("TensorRT Installation Check")
    
    try:
        import tensorrt as trt
        print_info(f"TensorRT version: {trt.__version__}")
        print_success("TensorRT is installed")
        
        # Check ONNX parser
        try:
            logger = trt.Logger(trt.Logger.WARNING)
            builder = trt.Builder(logger)
            network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
            parser = trt.OnnxParser(network, logger)
            
            if parser:
                print_success("ONNX parser is available")
                return True
        except Exception as e:
            print_warning(f"ONNX parser check failed: {str(e)}")
            return True
            
    except ImportError:
        print_warning("TensorRT is not installed")
        print_info("Install with: pip install tensorrt")
        return False
    except Exception as e:
        print_error(f"Error checking TensorRT: {str(e)}")
        return False

def print_recommendations(results):
    """Print recommendations based on check results"""
    print_header("Recommendations")
    
    if all(results.values()):
        print_success("Your system meets all requirements for TensorRT!")
        print_info("\nNext steps:")
        print_info("1. If TensorRT is not installed, run: pip install tensorrt")
        print_info("2. Follow the installation guide: docs/TENSORRT_INSTALLATION_GUIDE.md")
        print_info("3. Test your installation with the examples in the guide")
    else:
        print_warning("Your system has some compatibility issues:")
        print()
        
        if not results['python']:
            print_info("• Install Python 3.10-3.13:")
            print_info("  https://www.python.org/downloads/")
        
        if not results['nvidia_driver']:
            print_info("• Install NVIDIA driver:")
            print_info("  https://www.nvidia.com/Download/index.aspx")
        
        if not results['gpu']:
            print_info("• GPU compute capability issue:")
            print_info("  TensorRT requires NVIDIA GPU with SM 7.5 or higher")
            print_info("  Consider upgrading your GPU if it's below SM 7.5")
        
        if not results['cuda']:
            print_info("• Install CUDA Toolkit 12.9 or 13.0:")
            print_info("  https://developer.nvidia.com/cuda-downloads")
        
        print()
        print_info("For detailed installation instructions, see:")
        print_info("  docs/TENSORRT_INSTALLATION_GUIDE.md")

def main():
    """Main function"""
    print_header("TensorRT System Compatibility Checker")
    print_info("Checking system requirements for TensorRT with ONNX support...")
    print_info("Required: NVIDIA GPU with compute capability SM 7.5 or higher")
    
    results = {
        'os': check_os(),
        'python': check_python_version(),
        'nvidia_driver': check_nvidia_driver(),
        'gpu': check_gpu_compute_capability(),
        'cuda': check_cuda_installation(),
        'tensorrt': check_tensorrt_installation()
    }
    
    print_recommendations(results)
    
    # Summary
    print_header("Summary")
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    
    print_info(f"Checks passed: {passed}/{total}")
    
    if passed == total:
        print_success("All checks passed! ✓")
        return 0
    elif results['gpu'] and results['nvidia_driver']:
        print_warning("Some checks failed, but core requirements are met")
        return 0
    else:
        print_error("Critical requirements not met")
        return 1

if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n{Colors.RED}Unexpected error: {str(e)}{Colors.END}")
        sys.exit(1)
