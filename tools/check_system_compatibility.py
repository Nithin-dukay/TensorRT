#!/usr/bin/env python3
"""
TensorRT System Compatibility Checker

This script verifies that your system meets the requirements for TensorRT installation
with ONNX support, specifically checking for NVIDIA GPU with SM 7.5 or higher.

Usage:
    python3 check_system_compatibility.py
"""

import sys
import subprocess
import platform
import os
from typing import Tuple, Optional, List


class Colors:
    """ANSI color codes for terminal output"""
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    BLUE = '\033[94m'
    BOLD = '\033[1m'
    END = '\033[0m'


def print_header(text: str):
    """Print a formatted header"""
    print(f"\n{Colors.BOLD}{Colors.BLUE}{'=' * 70}{Colors.END}")
    print(f"{Colors.BOLD}{Colors.BLUE}{text:^70}{Colors.END}")
    print(f"{Colors.BOLD}{Colors.BLUE}{'=' * 70}{Colors.END}\n")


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


def run_command(cmd: List[str]) -> Tuple[bool, str]:
    """
    Run a shell command and return success status and output
    
    Args:
        cmd: Command as list of strings
        
    Returns:
        Tuple of (success, output)
    """
    try:
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=10
        )
        return result.returncode == 0, result.stdout.strip()
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False, ""


def check_os() -> bool:
    """Check operating system"""
    print_header("Operating System Check")
    
    os_name = platform.system()
    os_version = platform.release()
    
    print(f"OS: {os_name} {os_version}")
    print(f"Architecture: {platform.machine()}")
    
    if os_name == "Linux":
        print_success("Linux detected - Compatible with TensorRT")
        return True
    elif os_name == "Windows":
        print_success("Windows detected - Compatible with TensorRT")
        return True
    else:
        print_warning(f"{os_name} may have limited TensorRT support")
        return False


def check_nvidia_driver() -> Tuple[bool, Optional[str]]:
    """Check NVIDIA driver installation"""
    print_header("NVIDIA Driver Check")
    
    success, output = run_command(["nvidia-smi", "--version"])
    
    if not success:
        print_error("nvidia-smi not found - NVIDIA driver may not be installed")
        print_info("Install NVIDIA driver: https://www.nvidia.com/Download/index.aspx")
        return False, None
    
    # Try to get driver version
    success, output = run_command(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    
    if success and output:
        driver_version = output.split('\n')[0].strip()
        print_success(f"NVIDIA driver installed: {driver_version}")
        
        # Check if driver version is sufficient
        try:
            major_version = int(driver_version.split('.')[0])
            if major_version >= 525:
                print_success("Driver version is sufficient for CUDA 12.x/13.x")
            elif major_version >= 450:
                print_warning("Driver version supports CUDA 11.x but may need update for CUDA 12.x/13.x")
            else:
                print_warning("Driver version may be too old. Recommended: 525.x or higher")
        except (ValueError, IndexError):
            pass
        
        return True, driver_version
    
    print_warning("Could not determine driver version")
    return True, None


def check_gpu_compute_capability() -> Tuple[bool, List[Tuple[str, float]]]:
    """Check GPU compute capability"""
    print_header("GPU Compute Capability Check")
    
    # Try to get GPU info using nvidia-smi
    success, output = run_command([
        "nvidia-smi",
        "--query-gpu=name,compute_cap",
        "--format=csv,noheader"
    ])
    
    if not success:
        print_error("Could not query GPU information")
        return False, []
    
    gpus = []
    all_compatible = True
    
    for line in output.split('\n'):
        if not line.strip():
            continue
        
        parts = line.split(',')
        if len(parts) >= 2:
            gpu_name = parts[0].strip()
            compute_cap_str = parts[1].strip()
            
            try:
                compute_cap = float(compute_cap_str)
                gpus.append((gpu_name, compute_cap))
                
                print(f"\nGPU: {gpu_name}")
                print(f"Compute Capability: {compute_cap}")
                
                if compute_cap >= 7.5:
                    print_success(f"SM {compute_cap} is supported (>= 7.5 required)")
                else:
                    print_error(f"SM {compute_cap} is NOT supported (>= 7.5 required)")
                    all_compatible = False
                    
            except ValueError:
                print_warning(f"Could not parse compute capability: {compute_cap_str}")
    
    if not gpus:
        print_error("No NVIDIA GPUs detected")
        return False, []
    
    return all_compatible, gpus


def check_cuda() -> Tuple[bool, Optional[str]]:
    """Check CUDA installation"""
    print_header("CUDA Toolkit Check")
    
    # Check nvcc
    success, output = run_command(["nvcc", "--version"])
    
    if not success:
        print_warning("nvcc not found - CUDA Toolkit may not be installed")
        print_info("CUDA Toolkit is required for building from source")
        print_info("Download from: https://developer.nvidia.com/cuda-downloads")
        return False, None
    
    # Parse CUDA version
    cuda_version = None
    for line in output.split('\n'):
        if 'release' in line.lower():
            parts = line.split('release')
            if len(parts) > 1:
                version_part = parts[1].strip().split(',')[0].strip()
                cuda_version = version_part
                break
    
    if cuda_version:
        print_success(f"CUDA Toolkit installed: {cuda_version}")
        
        try:
            major, minor = map(int, cuda_version.split('.')[:2])
            if major >= 12:
                print_success("CUDA version is compatible with TensorRT 10.x")
            elif major == 11 and minor >= 8:
                print_success("CUDA version is compatible with TensorRT 10.x")
            else:
                print_warning("CUDA version may be too old. Recommended: 12.9 or 13.0")
        except (ValueError, IndexError):
            pass
    else:
        print_success("CUDA Toolkit installed (version unknown)")
    
    return True, cuda_version


def check_python() -> Tuple[bool, str]:
    """Check Python version"""
    print_header("Python Environment Check")
    
    python_version = sys.version.split()[0]
    major, minor = sys.version_info[:2]
    
    print(f"Python version: {python_version}")
    
    if major == 3 and 10 <= minor <= 13:
        print_success(f"Python {major}.{minor} is supported")
        return True, python_version
    else:
        print_error(f"Python {major}.{minor} is NOT supported")
        print_info("TensorRT requires Python 3.10, 3.11, 3.12, or 3.13")
        return False, python_version


def check_pip() -> bool:
    """Check pip installation"""
    success, output = run_command([sys.executable, "-m", "pip", "--version"])
    
    if not success:
        print_error("pip not found")
        print_info("Install pip: python3 -m ensurepip --upgrade")
        return False
    
    print_success(f"pip installed: {output.split()[1]}")
    return True


def check_tensorrt() -> Tuple[bool, Optional[str]]:
    """Check if TensorRT is already installed"""
    print_header("TensorRT Installation Check")
    
    try:
        import tensorrt as trt
        version = trt.__version__
        print_success(f"TensorRT is already installed: {version}")
        
        # Check ONNX parser
        try:
            logger = trt.Logger(trt.Logger.WARNING)
            builder = trt.Builder(logger)
            network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
            parser = trt.OnnxParser(network, logger)
            print_success("ONNX parser is available")
        except Exception as e:
            print_warning(f"ONNX parser check failed: {e}")
        
        return True, version
    except ImportError:
        print_info("TensorRT is not installed")
        return False, None


def print_recommendations(
    os_ok: bool,
    driver_ok: bool,
    gpu_ok: bool,
    cuda_ok: bool,
    python_ok: bool,
    pip_ok: bool,
    trt_installed: bool
):
    """Print installation recommendations"""
    print_header("Recommendations")
    
    if not driver_ok:
        print("\n1. Install NVIDIA Driver:")
        print("   Visit: https://www.nvidia.com/Download/index.aspx")
        print("   Or use package manager:")
        print("   Ubuntu: sudo apt-get install nvidia-driver-535")
        return
    
    if not gpu_ok:
        print("\n⚠ Your GPU does not meet the minimum requirements (SM 7.5+)")
        print("  TensorRT 10.x requires NVIDIA GPU with compute capability 7.5 or higher")
        print("  Consider upgrading your GPU or using an older TensorRT version")
        return
    
    if not python_ok:
        print("\n1. Install compatible Python version:")
        print("   Ubuntu: sudo apt-get install python3.10")
        print("   Or use pyenv: pyenv install 3.10.13")
        return
    
    if not pip_ok:
        print("\n1. Install pip:")
        print("   python3 -m ensurepip --upgrade")
        return
    
    if trt_installed:
        print_success("Your system is ready to use TensorRT!")
        print("\nNext steps:")
        print("  - Read the documentation: documents/TENSORRT_INSTALLATION_GUIDE.md")
        print("  - Try the samples: cd samples && python3 sample_onnx_mnist.py")
    else:
        print("✓ Your system meets all requirements for TensorRT!")
        print("\nRecommended installation method:")
        print("\n  Method 1: Pip Installation (Easiest)")
        print("  ─────────────────────────────────────")
        print("  pip3 install --upgrade pip")
        print("  pip3 install tensorrt")
        print("  pip3 install onnx onnxruntime  # For ONNX support")
        
        if not cuda_ok:
            print("\n  Note: CUDA Toolkit is not required for pip installation")
            print("        It's only needed if you want to build TensorRT from source")
        
        print("\n  Method 2: Docker (For Development)")
        print("  ───────────────────────────────────")
        print("  git clone https://github.com/nvidia/TensorRT")
        print("  cd TensorRT")
        print("  ./docker/build.sh --file docker/ubuntu-22.04.Dockerfile --tag tensorrt-dev")
        print("  ./docker/launch.sh --tag tensorrt-dev --gpus all")
        
        print("\n  For detailed instructions, see:")
        print("  documents/TENSORRT_INSTALLATION_GUIDE.md")


def main():
    """Main function"""
    print(f"\n{Colors.BOLD}TensorRT System Compatibility Checker{Colors.END}")
    print(f"{Colors.BOLD}Version 1.0 - December 2025{Colors.END}")
    
    # Run all checks
    os_ok = check_os()
    driver_ok, driver_version = check_nvidia_driver()
    gpu_ok, gpus = check_gpu_compute_capability()
    cuda_ok, cuda_version = check_cuda()
    python_ok, python_version = check_python()
    pip_ok = check_pip()
    trt_installed, trt_version = check_tensorrt()
    
    # Print summary
    print_header("Summary")
    
    checks = [
        ("Operating System", os_ok),
        ("NVIDIA Driver", driver_ok),
        ("GPU Compute Capability (SM >= 7.5)", gpu_ok),
        ("CUDA Toolkit", cuda_ok),
        ("Python Version", python_ok),
        ("pip", pip_ok),
    ]
    
    for check_name, status in checks:
        if status:
            print_success(f"{check_name:.<50} OK")
        else:
            print_error(f"{check_name:.<50} FAILED")
    
    # Print recommendations
    print_recommendations(
        os_ok, driver_ok, gpu_ok, cuda_ok, python_ok, pip_ok, trt_installed
    )
    
    # Exit code
    if driver_ok and gpu_ok and python_ok and pip_ok:
        print(f"\n{Colors.GREEN}{Colors.BOLD}✓ System is ready for TensorRT installation!{Colors.END}\n")
        sys.exit(0)
    else:
        print(f"\n{Colors.RED}{Colors.BOLD}✗ System does not meet all requirements{Colors.END}\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
