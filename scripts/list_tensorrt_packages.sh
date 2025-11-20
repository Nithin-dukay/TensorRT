#!/bin/bash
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

# Script to list available TensorRT packages in the apt repository
# This helps avoid the wildcard pattern issue described in GitHub Issue #4593

set -e

VERSION="${1:-10.13.3.9-1+cuda12.9}"

echo "=========================================="
echo "TensorRT Package Availability Checker"
echo "=========================================="
echo ""
echo "Checking for TensorRT version: ${VERSION}"
echo ""

# Update package cache
echo "Updating package cache..."
apt-get update -qq 2>/dev/null || true

echo ""
echo "Available TensorRT packages for version ${VERSION}:"
echo "---------------------------------------------------"

# List of common TensorRT package patterns
PACKAGES=(
    "tensorrt"
    "libnvinfer10"
    "libnvinfer-headers-dev"
    "libnvinfer-headers-plugin-dev"
    "libnvinfer-dev"
    "libnvinfer-lean10"
    "libnvinfer-lean-dev"
    "libnvinfer-dispatch10"
    "libnvinfer-dispatch-dev"
    "libnvinfer-plugin10"
    "libnvinfer-plugin-dev"
    "libnvinfer-vc-plugin10"
    "libnvinfer-vc-plugin-dev"
    "libnvonnxparsers10"
    "libnvonnxparsers-dev"
    "python3-libnvinfer"
    "python3-libnvinfer-dev"
    "python3-libnvinfer-lean"
    "python3-libnvinfer-dispatch"
)

AVAILABLE_PACKAGES=()
UNAVAILABLE_PACKAGES=()

for pkg in "${PACKAGES[@]}"; do
    if apt-cache madison "$pkg" 2>/dev/null | grep -q "${VERSION}"; then
        echo "  ✓ $pkg"
        AVAILABLE_PACKAGES+=("$pkg=$VERSION")
    else
        UNAVAILABLE_PACKAGES+=("$pkg")
    fi
done

echo ""
echo "Unavailable packages (DO NOT include in install command):"
echo "-----------------------------------------------------------"
for pkg in "${UNAVAILABLE_PACKAGES[@]}"; do
    echo "  ✗ $pkg"
done

echo ""
echo "=========================================="
echo "Recommended Installation Command:"
echo "=========================================="
echo ""
echo "sudo apt-get install -y \\"

# Print available packages with proper formatting
for i in "${!AVAILABLE_PACKAGES[@]}"; do
    if [ $i -eq $((${#AVAILABLE_PACKAGES[@]} - 1)) ]; then
        echo "    ${AVAILABLE_PACKAGES[$i]}"
    else
        echo "    ${AVAILABLE_PACKAGES[$i]} \\"
    fi
done

echo ""
echo "=========================================="
echo "IMPORTANT NOTES:"
echo "=========================================="
echo ""
echo "1. DO NOT use wildcard patterns like 'libnvinfer*=$VERSION'"
echo "   This will attempt to install non-existent packages and fail."
echo ""
echo "2. For Ubuntu 24.04, we recommend using the tarball installation"
echo "   method instead of apt packages. See:"
echo "   documents/UBUNTU_24.04_INSTALLATION.md"
echo ""
echo "3. Cross-compilation packages (*-cross-amd64) are typically not"
echo "   available in standard repositories."
echo ""
echo "4. If you encounter errors, verify the package exists with:"
echo "   apt-cache madison <package-name>"
echo ""
