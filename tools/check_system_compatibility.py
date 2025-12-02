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
from typing import Tuple, Optional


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
    print(f"{Colors.BOLD}{Colors.BLUE}{text.center(70)}{Colors.END}")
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


def check_python_version() -> bool:
    """Check if Python version is compatible"""
    print_header("Checking Python Version")
    
    version = sys.version_info
    version_str = f"{version.major}.{version.minor}.{version.micro}"
    
    print(f"Python version: {version_str}")
    
    if version.major == 3 and version.minor >= 10 and version.minor <= 13:
        print_success(f"Python {version_str} is compatible with TensorRT")
        return True
    else:
        print_error(f"Python {version_str} is not in the supported range (3.10-3.13)")
        print_info("Please install Python 3.10, 3.11, 3.12, or 3.13")
        return False


def check_os() -> bool:
    """Check operating system"""
    print_header("Checking Operating System")
    
    os_name = platform.system()
    os_version = platform.release()
    
    print(f"Operating System: {os_name} {os_version}")
    
    if os_name == "Linux":
        print_success("Linux is supported by TensorRT")
        return True
    elif os_name == "Windows":
        print_success("Windows is supported by TensorRT")
        return True
    else:
        print_warning(f"{os_name} support may be limited")
        return True


def run_command(cmd: list) -> Tuple[bool, str]:
    """Run a shell command and return success status and output"""
    try:
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=10
        )
        return result.returncode == 0, result.stdout + result.stderr
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False, ""


def check_nvidia_driver() -> bool:
    """Check if NVIDIA driver is installed"""
    print_header("Checking NVIDIA Driver")
    
    success, output = run_command(["nvidia-smi", "--version"])
    
    if success:
        # Extract driver version
        for line in output.split('\n'):
            if "Driver Version" in line or "NVIDIA-SMI" in line:
                print(line.strip())
        print_success("NVIDIA driver is installed")
        return True
    else:
        print_error("NVIDIA driver not found or nvidia-smi not available")
        print_info("Install NVIDIA driver: https://www.nvidia.com/Download/index.aspx")
        return False


def check_gpu_compute_capability() -> Tuple[bool, list]:
    """Check GPU compute capability using nvidia-smi"""
    print_header("Checking GPU Compute Capability")
    
    success, output = run_command([
        "nvidia-smi",
        "--query-gpu=name,compute_cap",
        "--format=csv,noheader"
    ])
    
    if not success:
        print_error("Could not query GPU information")
        return False, []
    
    gpus = []
    compatible = True
    
    for line in output.strip().split('\n'):
        if line.strip():
            parts = line.split(',')
            if len(parts) >= 2:
                gpu_name = parts[0].strip()
                compute_cap = parts[1].strip()
                
                try:
                    # Parse compute capability (e.g., "7.5" -> 7.5)
                    cap_float = float(compute_cap)
                    gpus.append((gpu_name, cap_float))
                    
                    print(f"\nGPU: {gpu_name}")
                    print(f"Compute Capability: {compute_cap}")
                    
                    if cap_float >= 7.5:
                        print_success(f"SM {compute_cap} is compatible (≥ 7.5 required)")
                    else:
                        print_error(f"SM {compute_cap} is NOT compatible (≥ 7.5 required)")
                        compatible = False
                        
                except ValueError:
                    print_warning(f"Could not parse compute capability: {compute_cap}")
                    compatible = False
    
    if not gpus:
        print_error("No NVIDIA GPUs detected")
        return False, []
    
    return compatible, gpus


def check_cuda() -> Tuple[bool, Optional[str]]:
    """Check if CUDA is installed"""
    print_header("Checking CUDA Installation")
    
    # Try nvcc first
    success, output = run_command(["nvcc", "--version"])
    
    if success:
        # Extract CUDA version
        for line in output.split('\n'):
            if "release" in line.lower():
                print(line.strip())
                # Extract version number
                import re
                match = re.search(r'release (\d+\.\d+)', line)
                if match:
                    cuda_version = match.group(1)
                    cuda_major = float(cuda_version)
                    
                    if cuda_major >= 11.8:
                        print_success(f"CUDA {cuda_version} is compatible (≥ 11.8 required)")
                        return True, cuda_version
                    else:
                        print_warning(f"CUDA {cuda_version} is older than recommended (≥ 11.8)")
                        return True, cuda_version
        
        print_success("CUDA toolkit is installed")
        return True, None
    else:
        print_warning("CUDA toolkit (nvcc) not found in PATH")
        print_info("CUDA is required for building from source, but not for pip installation")
        
        # Check if CUDA runtime is available via nvidia-smi
        success, output = run_command(["nvidia-smi"])
        if success and "CUDA Version" in output:
            import re
            match = re.search(r'CUDA Version: (\d+\.\d+)', output)
            if match:
                cuda_version = match.group(1)
                print_info(f"CUDA runtime {cuda_version} detected via nvidia-smi")
                return True, cuda_version
        
        return False, None


def check_pip() -> bool:
    """Check if pip is installed and up to date"""
    print_header("Checking pip")
    
    success, output = run_command([sys.executable, "-m", "pip", "--version"])
    
    if success:
        print(output.strip())
        
        # Check pip version
        import re
        match = re.search(r'pip (\d+\.\d+)', output)
        if match:
            pip_version = float(match.group(1))
            if pip_version >= 19.0:
                print_success(f"pip {pip_version} is compatible (≥ 19.0 required)")
            else:
                print_warning(f"pip {pip_version} is older than recommended (≥ 19.0)")
                print_info("Upgrade pip: python3 -m pip install --upgrade pip")
        
        return True
    else:
        print_error("pip is not installed")
        print_info("Install pip: https://pip.pypa.io/en/stable/installation/")
        return False


def check_tensorrt_installed() -> Tuple[bool, Optional[str]]:
    """Check if TensorRT is already installed"""
    print_header("Checking TensorRT Installation")
    
    try:
        import tensorrt as trt
        version = trt.__version__
        print_success(f"TensorRT {version} is already installed")
        
        # Test ONNX parser
        try:
            logger = trt.Logger(trt.Logger.WARNING)
            builder = trt.Builder(logger)
            network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
            parser = trt.OnnxParser(network, logger)
            print_success("ONNX parser is available")
        except Exception as e:
            print_warning(f"ONNX parser test failed: {e}")
        
        return True, version
    except ImportError:
        print_info("TensorRT is not installed")
        return False, None


def print_recommendations(
    python_ok: bool,
    driver_ok: bool,
    gpu_ok: bool,
    cuda_ok: bool,
    pip_ok: bool,
    trt_installed: bool,
    gpus: list
):
    """Print installation recommendations based on checks"""
    print_header("Recommendations")
    
    if trt_installed:
        print_success("TensorRT is already installed and working!")
        print_info("You can start using TensorRT with ONNX support")
        print_info("See examples in: documents/TENSORRT_INSTALLATION_GUIDE.md")
        return
    
    all_ok = python_ok and driver_ok and gpu_ok and pip_ok
    
    if all_ok:
        print_success("Your system meets all requirements for TensorRT!")
        print("\n" + Colors.BOLD + "Recommended Installation Method:" + Colors.END)
        print("\n1. Install TensorRT via pip (easiest):")
        print("   " + Colors.GREEN + "pip3 install tensorrt" + Colors.END)
        print("\n2. Install ONNX support:")
        print("   " + Colors.GREEN + "pip3 install onnx onnxruntime" + Colors.END)
        print("\n3. Verify installation:")
        print("   " + Colors.GREEN + "python3 -c 'import tensorrt as trt; print(trt.__version__)'" + Colors.END)
        
        if gpus:
            print("\n" + Colors.BOLD + "Your GPU(s):" + Colors.END)
            for gpu_name, compute_cap in gpus:
                print(f"  • {gpu_name} (SM {compute_cap})")
        
        print("\n" + Colors.BOLD + "Next Steps:" + Colors.END)
        print("  • Read the installation guide: documents/TENSORRT_INSTALLATION_GUIDE.md")
        print("  • Try the examples in the guide to convert ONNX models")
        print("  • Explore samples in the samples/ directory")
        
    else:
        print_warning("Your system has some compatibility issues:")
        print("\n" + Colors.BOLD + "Required Actions:" + Colors.END)
        
        if not python_ok:
            print("\n1. Install Python 3.10-3.13:")
            print("   https://www.python.org/downloads/")
        
        if not driver_ok:
            print("\n2. Install NVIDIA Driver:")
            print("   https://www.nvidia.com/Download/index.aspx")
        
        if not gpu_ok:
            print("\n3. GPU Compatibility:")
            if not gpus:
                print("   No NVIDIA GPU detected. TensorRT requires an NVIDIA GPU.")
            else:
                print("   Your GPU does not meet the minimum compute capability (SM 7.5)")
                print("   Consider upgrading to a newer GPU or using TensorRT 8.x")
        
        if not pip_ok:
            print("\n4. Install or upgrade pip:")
            print("   python3 -m ensurepip --upgrade")
            print("   python3 -m pip install --upgrade pip")
        
        if not cuda_ok:
            print("\n5. Install CUDA Toolkit (optional for pip install, required for source build):")
            print("   https://developer.nvidia.com/cuda-downloads")
    
    print("\n" + Colors.BOLD + "Additional Resources:" + Colors.END)
    print("  • Installation Guide: documents/TENSORRT_INSTALLATION_GUIDE.md")
    print("  • TensorRT Documentation: https://docs.nvidia.com/deeplearning/tensorrt/")
    print("  • GitHub Issues: https://github.com/NVIDIA/TensorRT/issues")


def main():
    """Main function"""
    print(f"\n{Colors.BOLD}TensorRT System Compatibility Checker{Colors.END}")
    print(f"{Colors.BOLD}For NVIDIA GPUs with SM 7.5 or higher{Colors.END}")
    
    # Run all checks
    python_ok = check_python_version()
    os_ok = check_os()
    driver_ok = check_nvidia_driver()
    gpu_ok, gpus = check_gpu_compute_capability()
    cuda_ok, cuda_version = check_cuda()
    pip_ok = check_pip()
    trt_installed, trt_version = check_tensorrt_installed()
    
    # Print summary
    print_header("Summary")
    
    checks = [
        ("Python Version", python_ok),
        ("Operating System", os_ok),
        ("NVIDIA Driver", driver_ok),
        ("GPU Compatibility (SM ≥ 7.5)", gpu_ok),
        ("CUDA Toolkit", cuda_ok),
        ("pip", pip_ok),
        ("TensorRT Installed", trt_installed),
    ]
    
    for check_name, status in checks:
        if status:
            print_success(f"{check_name}: OK")
        else:
            print_error(f"{check_name}: FAILED")
    
    # Print recommendations
    print_recommendations(
        python_ok, driver_ok, gpu_ok, cuda_ok, pip_ok, trt_installed, gpus
    )
    
    # Exit code
    if python_ok and driver_ok and gpu_ok and pip_ok:
        print(f"\n{Colors.GREEN}{Colors.BOLD}✓ System is ready for TensorRT installation!{Colors.END}\n")
        sys.exit(0)
    else:
        print(f"\n{Colors.YELLOW}{Colors.BOLD}⚠ Please address the issues above before installing TensorRT{Colors.END}\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
