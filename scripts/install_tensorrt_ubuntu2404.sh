#!/bin/bash

# TensorRT Installation Script for Ubuntu 24.04
# This script installs TensorRT 10.13.3.9-1+cuda12.9 on Ubuntu 24.04
# 
# Usage: ./install_tensorrt_ubuntu2404.sh [OPTIONS]
#
# Options:
#   --skip-cuda       Skip CUDA toolkit installation
#   --skip-cudnn      Skip cuDNN installation
#   --skip-repo       Skip repository setup (assumes already configured)
#   -y, --yes         Automatic yes to prompts
#   -h, --help        Show this help message

set -e

# Color codes
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Default options
SKIP_CUDA=false
SKIP_CUDNN=false
SKIP_REPO=false
AUTO_YES=false

# TensorRT version
TRT_VERSION="10.13.3.9-1+cuda12.9"
CUDA_VERSION="12.9"

# Print functions
print_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

print_header() {
    echo ""
    echo "=========================================="
    echo "$1"
    echo "=========================================="
    echo ""
}

# Usage function
usage() {
    cat << EOF
TensorRT Installation Script for Ubuntu 24.04

This script installs TensorRT 10.13.3.9-1+cuda12.9 on Ubuntu 24.04 with CUDA 12.9

Usage: $0 [OPTIONS]

Options:
    --skip-cuda       Skip CUDA toolkit installation
    --skip-cudnn      Skip cuDNN installation
    --skip-repo       Skip repository setup (assumes already configured)
    -y, --yes         Automatic yes to prompts
    -h, --help        Show this help message

Examples:
    # Full installation
    sudo $0

    # Skip CUDA and cuDNN (if already installed)
    sudo $0 --skip-cuda --skip-cudnn

    # Non-interactive mode
    sudo $0 -y

EOF
    exit 0
}

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --skip-cuda)
            SKIP_CUDA=true
            shift
            ;;
        --skip-cudnn)
            SKIP_CUDNN=true
            shift
            ;;
        --skip-repo)
            SKIP_REPO=true
            shift
            ;;
        -y|--yes)
            AUTO_YES=true
            shift
            ;;
        -h|--help)
            usage
            ;;
        *)
            print_error "Unknown option: $1"
            usage
            ;;
    esac
done

# Check if running as root
if [ "$EUID" -ne 0 ]; then
    print_error "This script must be run as root (use sudo)"
    exit 1
fi

# Check Ubuntu version
if [ -f /etc/os-release ]; then
    . /etc/os-release
    if [ "$ID" != "ubuntu" ] || [ "$VERSION_ID" != "24.04" ]; then
        print_warning "This script is designed for Ubuntu 24.04"
        print_warning "Detected: $ID $VERSION_ID"
        if [ "$AUTO_YES" = false ]; then
            read -p "Continue anyway? (y/N) " -n 1 -r
            echo
            if [[ ! $REPLY =~ ^[Yy]$ ]]; then
                exit 1
            fi
        fi
    fi
fi

print_header "TensorRT Installation for Ubuntu 24.04"
print_info "TensorRT Version: $TRT_VERSION"
print_info "CUDA Version: $CUDA_VERSION"
echo ""

# Confirm installation
if [ "$AUTO_YES" = false ]; then
    read -p "Proceed with installation? (y/N) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        print_info "Installation cancelled"
        exit 0
    fi
fi

# Step 1: Setup NVIDIA repository
if [ "$SKIP_REPO" = false ]; then
    print_header "Step 1: Setting up NVIDIA CUDA Repository"
    
    KEYRING_FILE="cuda-keyring_1.1-1_all.deb"
    KEYRING_URL="https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/$KEYRING_FILE"
    
    print_info "Downloading CUDA keyring..."
    if wget -q "$KEYRING_URL" -O "/tmp/$KEYRING_FILE"; then
        print_success "Downloaded CUDA keyring"
    else
        print_error "Failed to download CUDA keyring"
        exit 1
    fi
    
    print_info "Installing CUDA keyring..."
    if dpkg -i "/tmp/$KEYRING_FILE" > /dev/null 2>&1; then
        print_success "Installed CUDA keyring"
        rm -f "/tmp/$KEYRING_FILE"
    else
        print_error "Failed to install CUDA keyring"
        exit 1
    fi
    
    print_info "Updating package cache..."
    if apt-get update > /dev/null 2>&1; then
        print_success "Package cache updated"
    else
        print_error "Failed to update package cache"
        exit 1
    fi
else
    print_info "Skipping repository setup (--skip-repo)"
fi

# Step 2: Install CUDA toolkit
if [ "$SKIP_CUDA" = false ]; then
    print_header "Step 2: Installing CUDA Toolkit $CUDA_VERSION"
    
    print_info "Installing CUDA toolkit (this may take a while)..."
    if DEBIAN_FRONTEND=noninteractive apt-get install -y cuda-toolkit-12-9 > /dev/null 2>&1; then
        print_success "CUDA toolkit installed"
    else
        print_warning "CUDA toolkit installation had issues (may already be installed)"
    fi
else
    print_info "Skipping CUDA toolkit installation (--skip-cuda)"
fi

# Step 3: Install cuDNN
if [ "$SKIP_CUDNN" = false ]; then
    print_header "Step 3: Installing cuDNN"
    
    print_info "Installing cuDNN..."
    if DEBIAN_FRONTEND=noninteractive apt-get install -y cudnn9-cuda-12 > /dev/null 2>&1; then
        print_success "cuDNN installed"
    else
        print_warning "cuDNN installation had issues (may already be installed)"
    fi
else
    print_info "Skipping cuDNN installation (--skip-cudnn)"
fi

# Step 4: Install TensorRT
print_header "Step 4: Installing TensorRT $TRT_VERSION"

print_info "Installing TensorRT packages..."
print_info "This will install 15 packages..."

# Install TensorRT with explicit package list (no wildcards!)
if DEBIAN_FRONTEND=noninteractive apt-get install -y \
    tensorrt=$TRT_VERSION \
    libnvinfer10=$TRT_VERSION \
    libnvinfer-dev=$TRT_VERSION \
    libnvinfer-headers-dev=$TRT_VERSION \
    libnvinfer-plugin10=$TRT_VERSION \
    libnvinfer-plugin-dev=$TRT_VERSION \
    libnvinfer-headers-plugin-dev=$TRT_VERSION \
    libnvinfer-lean10=$TRT_VERSION \
    libnvinfer-lean-dev=$TRT_VERSION \
    libnvinfer-dispatch10=$TRT_VERSION \
    libnvinfer-dispatch-dev=$TRT_VERSION \
    libnvonnxparsers10=$TRT_VERSION \
    libnvonnxparsers-dev=$TRT_VERSION \
    python3-libnvinfer=$TRT_VERSION \
    python3-libnvinfer-dev=$TRT_VERSION; then
    print_success "TensorRT packages installed"
else
    print_error "Failed to install TensorRT packages"
    print_info "You may need to check package availability with:"
    print_info "  apt-cache madison tensorrt"
    exit 1
fi

# Step 5: Update library cache
print_header "Step 5: Updating Library Cache"

print_info "Running ldconfig..."
if ldconfig; then
    print_success "Library cache updated"
else
    print_warning "ldconfig had issues"
fi

# Step 6: Verify installation
print_header "Step 6: Verifying Installation"

print_info "Checking installed packages..."
INSTALLED_COUNT=$(dpkg -l | grep -c "libnvinfer" || true)
print_success "Found $INSTALLED_COUNT TensorRT packages installed"

print_info "Verifying Python bindings..."
if python3 -c "import tensorrt; print(f'TensorRT version: {tensorrt.__version__}')" 2>/dev/null; then
    TRT_PY_VERSION=$(python3 -c "import tensorrt; print(tensorrt.__version__)" 2>/dev/null)
    print_success "Python bindings verified: $TRT_PY_VERSION"
else
    print_warning "Could not verify Python bindings"
    print_info "You may need to check your Python environment"
fi

print_info "Checking library paths..."
LIBS_FOUND=$(ldconfig -p | grep -c "libnvinfer" || true)
if [ "$LIBS_FOUND" -gt 0 ]; then
    print_success "Found $LIBS_FOUND TensorRT libraries in library cache"
else
    print_warning "No TensorRT libraries found in library cache"
fi

# Final summary
print_header "Installation Complete!"

echo "TensorRT $TRT_VERSION has been installed successfully!"
echo ""
echo "Installed packages:"
dpkg -l | grep libnvinfer | awk '{print "  - " $2 " (" $3 ")"}'
echo ""
echo "Next steps:"
echo "  1. Verify installation: python3 -c 'import tensorrt; print(tensorrt.__version__)'"
echo "  2. Check libraries: ldconfig -p | grep nvinfer"
echo "  3. Review documentation: https://docs.nvidia.com/deeplearning/tensorrt/"
echo ""
echo "For issues, see: docs/UBUNTU_PACKAGE_INSTALLATION.md"
echo ""

print_success "All done!"
