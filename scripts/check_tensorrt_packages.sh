#!/bin/bash

# TensorRT Package Availability Checker
# This script helps identify which TensorRT packages are available in your repository
# for a specific version, avoiding installation errors from missing packages.

set -e

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Default values
TRT_VERSION=""
CUDA_VERSION=""
DRY_RUN=false
VERBOSE=false

# Function to print colored output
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

# Function to display usage
usage() {
    cat << EOF
Usage: $0 [OPTIONS]

Check TensorRT package availability and generate installation commands.

OPTIONS:
    -v, --version VERSION       TensorRT version (e.g., 10.13.3.9-1+cuda12.9)
    -c, --cuda CUDA_VERSION     CUDA version (e.g., 12.9)
    -d, --dry-run               Only check packages, don't install
    -V, --verbose               Verbose output
    -h, --help                  Display this help message

EXAMPLES:
    # Check available packages for TensorRT 10.13.3.9 with CUDA 12.9
    $0 --version 10.13.3.9-1+cuda12.9 --dry-run

    # Install TensorRT with specific version
    $0 --version 10.13.3.9-1+cuda12.9 --cuda 12.9

EOF
    exit 1
}

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -v|--version)
            TRT_VERSION="$2"
            shift 2
            ;;
        -c|--cuda)
            CUDA_VERSION="$2"
            shift 2
            ;;
        -d|--dry-run)
            DRY_RUN=true
            shift
            ;;
        -V|--verbose)
            VERBOSE=true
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

# Validate inputs
if [ -z "$TRT_VERSION" ]; then
    print_error "TensorRT version is required"
    usage
fi

print_info "Checking TensorRT package availability..."
print_info "Version: $TRT_VERSION"

# Update package cache
print_info "Updating package cache..."
sudo apt-get update > /dev/null 2>&1

# List of core packages to check
CORE_PACKAGES=(
    "tensorrt"
    "libnvinfer10"
    "libnvinfer-dev"
    "libnvinfer-headers-dev"
    "libnvinfer-plugin10"
    "libnvinfer-plugin-dev"
    "libnvinfer-headers-plugin-dev"
    "libnvinfer-lean10"
    "libnvinfer-lean-dev"
    "libnvinfer-dispatch10"
    "libnvinfer-dispatch-dev"
    "libnvonnxparsers10"
    "libnvonnxparsers-dev"
    "python3-libnvinfer"
    "python3-libnvinfer-dev"
)

# Packages known to be missing (for reference)
MISSING_PACKAGES=(
    "libnvinfer-doc"
    "libnvinfer-lean-dev-cross-amd64"
    "libnvinfer-dev-cross-amd64"
    "libnvinfer-dispatch-dev-cross-amd64"
    "libnvinfer-plugin-dev-cross-amd64"
    "libnvinfer-vc-plugin-dev-cross-amd64"
    "libnvonnxparsers-dev-cross-amd64"
)

# Arrays to store results
AVAILABLE_PACKAGES=()
UNAVAILABLE_PACKAGES=()

print_info "Checking package availability..."
echo ""

# Check each package
for package in "${CORE_PACKAGES[@]}"; do
    if $VERBOSE; then
        print_info "Checking $package..."
    fi
    
    # Check if package with specific version exists
    if apt-cache madison "$package" 2>/dev/null | grep -q "$TRT_VERSION"; then
        AVAILABLE_PACKAGES+=("$package=$TRT_VERSION")
        if $VERBOSE; then
            print_success "  ✓ $package=$TRT_VERSION is available"
        fi
    else
        UNAVAILABLE_PACKAGES+=("$package")
        if $VERBOSE; then
            print_warning "  ✗ $package=$TRT_VERSION is NOT available"
        fi
    fi
done

echo ""
print_info "Summary:"
echo "  Available packages: ${#AVAILABLE_PACKAGES[@]}"
echo "  Unavailable packages: ${#UNAVAILABLE_PACKAGES[@]}"
echo ""

# Display unavailable packages
if [ ${#UNAVAILABLE_PACKAGES[@]} -gt 0 ]; then
    print_warning "The following packages are not available for version $TRT_VERSION:"
    for package in "${UNAVAILABLE_PACKAGES[@]}"; do
        echo "  - $package"
    done
    echo ""
fi

# Display known missing packages
print_info "Known missing packages (do not attempt to install):"
for package in "${MISSING_PACKAGES[@]}"; do
    echo "  - $package"
done
echo ""

# Generate installation command
if [ ${#AVAILABLE_PACKAGES[@]} -gt 0 ]; then
    print_success "Generated installation command:"
    echo ""
    echo "sudo apt-get install -y \\"
    
    for i in "${!AVAILABLE_PACKAGES[@]}"; do
        if [ $i -eq $((${#AVAILABLE_PACKAGES[@]} - 1)) ]; then
            echo "  ${AVAILABLE_PACKAGES[$i]}"
        else
            echo "  ${AVAILABLE_PACKAGES[$i]} \\"
        fi
    done
    echo ""
    
    # Execute installation if not dry-run
    if [ "$DRY_RUN" = false ]; then
        read -p "Do you want to proceed with installation? (y/N) " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            print_info "Installing TensorRT packages..."
            sudo apt-get install -y "${AVAILABLE_PACKAGES[@]}"
            print_success "Installation completed!"
            
            # Verify installation
            print_info "Verifying installation..."
            if python3 -c "import tensorrt; print(f'TensorRT version: {tensorrt.__version__}')" 2>/dev/null; then
                print_success "TensorRT Python bindings verified successfully!"
            else
                print_warning "Could not verify Python bindings. You may need to install them separately."
            fi
        else
            print_info "Installation cancelled."
        fi
    else
        print_info "Dry-run mode: No packages will be installed."
        print_info "Run without --dry-run to install packages."
    fi
else
    print_error "No packages available for version $TRT_VERSION"
    print_info "Please check:"
    echo "  1. The version string is correct"
    echo "  2. The NVIDIA CUDA repository is properly configured"
    echo "  3. Package cache is up to date (apt-get update)"
    exit 1
fi

# Additional recommendations
echo ""
print_info "Additional recommendations:"
echo "  1. Verify CUDA installation: nvcc --version"
echo "  2. Check library paths: ldconfig -p | grep nvinfer"
echo "  3. Test Python bindings: python3 -c 'import tensorrt; print(tensorrt.__version__)'"
echo ""
print_info "For more information, see: docs/UBUNTU_PACKAGE_INSTALLATION.md"
