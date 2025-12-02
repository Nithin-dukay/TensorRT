#!/usr/bin/env python3
"""
TensorRT System Compatibility Checker

This script checks if your system meets the requirements for TensorRT installation
with ONNX support, specifically for NVIDIA GPUs with SM 7.5 or higher.

Usage:
    python3 check_system_compatibility.py
"""

import sys
import subprocess
import platform
import os
from typing import Tuple, Optional, List, Dict

# ANSI color codes for terminal output
class Colors:
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    BLUE = '\033[94m'
    BOLD = '\033[1m'
    END = '\033[0m'

def print_header(text: str):
    """Print a formatted header"""
    print(f"\n{Colors.BOLD}{Colors.BLUE}{'='*70}{Colors.END}")
    print(f"{Colors.BOLD}{Colors.BLUE}{text.center(70)}{Colors.END}")
    print(f"{Colors.BOLD}{Colors.BLUE}{'='*70}{Colors.END}\n")

def print_success(text: str):
    """Print success message"""
    print(f"{Colors.GREEN}✓ {text}{Colors.END}")

def print_warning(text: str):
    """Print warning message"""
    print(f"{Colors.YELLOW}⚠ {text}{Colors.END}")

def print_error(text: str):
    """Print error message"""
    print(f"{Colors.RED}✗ {text}{Colors.END}")

def print_info(text: str):
    """Print info message"""
    print(f"{Colors.BLUE}ℹ {text}{Colors.END}")

def check_python_version() -> Tuple[bool, str]:
    """Check if Python version is compatible"""
    version = sys.version_info
    version_str = f"{version.major}.{version.minor}.{version.micro}"
    
    if version.major == 3 and 8 <= version.minor <= 12:
        return True, version_str
    else:
        return False, version_str

def check_pip_version() -> Tuple[bool, Optional[str]]:
    """Check if pip is installed and get version"""
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "--version"],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0:
            version = result.stdout.split()[1]
            return True, version
        return False, None
    except Exception:
        return False, None

def check_nvidia_driver() -> Tuple[bool, Optional[str]]:
    """Check if NVIDIA driver is installed"""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0:
            version = result.stdout.strip().split('\n')[0]
            return True, version
        return False, None
    except FileNotFoundError:
        return False, None
    except Exception:
        return False, None

def check_cuda_installation() -> Tuple[bool, Optional[str]]:
    """Check if CUDA is installed"""
    # Try nvcc first
    try:
        result = subprocess.run(
            ["nvcc", "--version"],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0:
            # Extract version from output
            for line in result.stdout.split('\n'):
                if 'release' in line.lower():
                    version = line.split('release')[1].split(',')[0].strip()
                    return True, version
    except FileNotFoundError:
        pass
    except Exception:
        pass
    
    # Try checking CUDA path
    cuda_paths = [
        "/usr/local/cuda/version.txt",
        "/usr/local/cuda/version.json",
    ]
    
    for path in cuda_paths:
        if os.path.exists(path):
            try:
                with open(path, 'r') as f:
                    content = f.read()
                    if 'CUDA Version' in content:
                        version = content.split('CUDA Version')[1].strip()
                        return True, version
            except Exception:
                pass
    
    return False, None

def get_gpu_info() -> List[Dict[str, str]]:
    """Get information about available NVIDIA GPUs"""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,compute_cap,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0:
            gpus = []
            for line in result.stdout.strip().split('\n'):
                if line.strip():
                    parts = [p.strip() for p in line.split(',')]
                    if len(parts) >= 4:
                        gpus.append({
                            'index': parts[0],
                            'name': parts[1],
                            'compute_cap': parts[2],
                            'memory': parts[3]
                        })
            return gpus
        return []
    except Exception:
        return []

def parse_compute_capability(compute_cap: str) -> Optional[float]:
    """Parse compute capability string to float"""
    try:
        return float(compute_cap)
    except (ValueError, AttributeError):
        return None

def check_tensorrt_installed() -> Tuple[bool, Optional[str]]:
    """Check if TensorRT is already installed"""
    try:
        result = subprocess.run(
            [sys.executable, "-c", "import tensorrt; print(tensorrt.__version__)"],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0:
            version = result.stdout.strip()
            return True, version
        return False, None
    except Exception:
        return False, None

def check_onnx_installed() -> Tuple[bool, Optional[str]]:
    """Check if ONNX is installed"""
    try:
        result = subprocess.run(
            [sys.executable, "-c", "import onnx; print(onnx.__version__)"],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0:
            version = result.stdout.strip()
            return True, version
        return False, None
    except Exception:
        return False, None

def main():
    """Main function to run all checks"""
    print_header("TensorRT System Compatibility Checker")
    
    print_info("Checking system requirements for TensorRT with ONNX support...")
    print_info("Required: NVIDIA GPU with compute capability SM 7.5 or higher\n")
    
    all_checks_passed = True
    warnings = []
    recommendations = []
    
    # Check Operating System
    print(f"{Colors.BOLD}Operating System:{Colors.END}")
    os_name = platform.system()
    os_version = platform.release()
    print(f"  {os_name} {os_version}")
    if os_name not in ['Linux', 'Windows']:
        print_warning(f"  TensorRT is primarily supported on Linux and Windows")
        warnings.append("Unsupported OS detected")
    print()
    
    # Check Python Version
    print(f"{Colors.BOLD}Python Version:{Colors.END}")
    python_ok, python_version = check_python_version()
    if python_ok:
        print_success(f"Python {python_version} (Compatible: 3.8-3.12)")
    else:
        print_error(f"Python {python_version} (Required: 3.8-3.12)")
        all_checks_passed = False
        recommendations.append("Install Python 3.8, 3.9, 3.10, 3.11, or 3.12")
    print()
    
    # Check pip
    print(f"{Colors.BOLD}pip Package Manager:{Colors.END}")
    pip_ok, pip_version = check_pip_version()
    if pip_ok:
        print_success(f"pip {pip_version} installed")
    else:
        print_error("pip not found")
        all_checks_passed = False
        recommendations.append("Install pip: python3 -m ensurepip --upgrade")
    print()
    
    # Check NVIDIA Driver
    print(f"{Colors.BOLD}NVIDIA Driver:{Colors.END}")
    driver_ok, driver_version = check_nvidia_driver()
    if driver_ok:
        print_success(f"NVIDIA Driver {driver_version} installed")
        driver_major = int(driver_version.split('.')[0])
        if driver_major < 450:
            print_warning("  Driver version may be too old for latest CUDA versions")
            warnings.append("Consider updating NVIDIA driver to 525+ for CUDA 12.x")
    else:
        print_error("NVIDIA Driver not found")
        all_checks_passed = False
        recommendations.append("Install NVIDIA driver from https://www.nvidia.com/drivers")
    print()
    
    # Check CUDA
    print(f"{Colors.BOLD}CUDA Toolkit:{Colors.END}")
    cuda_ok, cuda_version = check_cuda_installation()
    if cuda_ok:
        print_success(f"CUDA {cuda_version} installed")
        if cuda_version:
            try:
                cuda_major = int(cuda_version.split('.')[0])
                if cuda_major < 11:
                    print_warning("  CUDA version may be too old")
                    warnings.append("TensorRT 10.x requires CUDA 11.8+ or 12.x")
            except ValueError:
                pass
    else:
        print_warning("CUDA Toolkit not found or nvcc not in PATH")
        warnings.append("CUDA is required for building TensorRT from source")
        recommendations.append("Install CUDA from https://developer.nvidia.com/cuda-downloads")
    print()
    
    # Check GPU Information
    print(f"{Colors.BOLD}NVIDIA GPU(s):{Colors.END}")
    gpus = get_gpu_info()
    if gpus:
        gpu_compatible = False
        for gpu in gpus:
            compute_cap = parse_compute_capability(gpu['compute_cap'])
            if compute_cap:
                if compute_cap >= 7.5:
                    print_success(f"GPU {gpu['index']}: {gpu['name']}")
                    print(f"         Compute Capability: {gpu['compute_cap']} (SM {int(compute_cap*10)})")
                    print(f"         Memory: {gpu['memory']}")
                    gpu_compatible = True
                else:
                    print_error(f"GPU {gpu['index']}: {gpu['name']}")
                    print(f"         Compute Capability: {gpu['compute_cap']} (SM {int(compute_cap*10)})")
                    print(f"         Memory: {gpu['memory']}")
                    print_error(f"         This GPU does not meet the minimum requirement (SM 7.5)")
                    all_checks_passed = False
            else:
                print_warning(f"GPU {gpu['index']}: {gpu['name']} (Could not determine compute capability)")
        
        if not gpu_compatible:
            recommendations.append("Upgrade to a GPU with compute capability SM 7.5 or higher")
            recommendations.append("Compatible GPUs: RTX 20/30/40/50 series, A100, H100, etc.")
    else:
        print_error("No NVIDIA GPU detected or nvidia-smi not available")
        all_checks_passed = False
        recommendations.append("Ensure NVIDIA GPU is properly installed and drivers are loaded")
    print()
    
    # Check TensorRT Installation
    print(f"{Colors.BOLD}TensorRT:{Colors.END}")
    trt_ok, trt_version = check_tensorrt_installed()
    if trt_ok:
        print_success(f"TensorRT {trt_version} is already installed")
    else:
        print_info("TensorRT not installed (this is expected if you haven't installed it yet)")
        recommendations.append("Install TensorRT: pip3 install tensorrt")
    print()
    
    # Check ONNX
    print(f"{Colors.BOLD}ONNX:{Colors.END}")
    onnx_ok, onnx_version = check_onnx_installed()
    if onnx_ok:
        print_success(f"ONNX {onnx_version} is installed")
    else:
        print_info("ONNX not installed (optional but recommended)")
        recommendations.append("Install ONNX: pip3 install onnx onnxruntime")
    print()
    
    # Summary
    print_header("Summary")
    
    if all_checks_passed and driver_ok and len(gpus) > 0:
        print_success("Your system meets all requirements for TensorRT!")
        print_success("You can proceed with TensorRT installation.\n")
        
        print(f"{Colors.BOLD}Recommended Installation Method:{Colors.END}")
        print("  pip3 install tensorrt")
        print("\nFor detailed installation instructions, see:")
        print("  docs/TENSORRT_INSTALLATION_GUIDE.md")
    else:
        print_error("Your system does not meet all requirements.\n")
        
        if warnings:
            print(f"{Colors.BOLD}Warnings:{Colors.END}")
            for warning in warnings:
                print(f"  • {warning}")
            print()
        
        if recommendations:
            print(f"{Colors.BOLD}Recommendations:{Colors.END}")
            for i, rec in enumerate(recommendations, 1):
                print(f"  {i}. {rec}")
            print()
        
        print("For detailed troubleshooting, see:")
        print("  docs/TENSORRT_INSTALLATION_GUIDE.md#troubleshooting")
    
    print()
    return 0 if all_checks_passed else 1

if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n\nCheck interrupted by user.")
        sys.exit(1)
    except Exception as e:
        print_error(f"An unexpected error occurred: {e}")
        sys.exit(1)
