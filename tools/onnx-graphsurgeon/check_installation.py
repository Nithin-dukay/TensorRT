#!/usr/bin/env python3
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

"""
ONNX GraphSurgeon Installation Checker

This script checks if ONNX GraphSurgeon and its dependencies are properly installed
and compatible with each other.

Usage:
    python check_installation.py
"""

import sys


def main():
    print("Checking ONNX GraphSurgeon installation...\n")
    
    # Check if onnx_graphsurgeon is installed
    try:
        import onnx_graphsurgeon as gs
        print(f"✅ ONNX GraphSurgeon {gs.__version__} is installed")
    except ImportError as e:
        print(f"❌ ONNX GraphSurgeon is not installed: {e}")
        print("\nTo install, run:")
        print("  pip install onnx-graphsurgeon --extra-index-url https://pypi.ngc.nvidia.com")
        return 1
    
    # Check if ONNX is installed
    try:
        import onnx
        print(f"✅ ONNX {onnx.__version__} is installed")
    except ImportError as e:
        print(f"❌ ONNX is not installed: {e}")
        print("\nTo install, run:")
        print("  pip install 'onnx>=1.14.0,<=1.16.1'")
        return 1
    
    # Check if NumPy is installed
    try:
        import numpy as np
        print(f"✅ NumPy {np.__version__} is installed")
    except ImportError as e:
        print(f"❌ NumPy is not installed: {e}")
        print("\nTo install, run:")
        print("  pip install numpy")
        return 1
    
    print(f"\n{'=' * 60}")
    print("Running compatibility checks...")
    print('=' * 60)
    
    # Import and run version checks
    try:
        from onnx_graphsurgeon.util.version_check import (
            check_python_compatibility,
            check_onnx_compatibility,
            print_version_info,
        )
        
        print_version_info()
        
    except ImportError:
        # Fallback if version_check module is not available
        print("\n⚠️ Version check module not available. Running basic checks...\n")
        
        # Basic Python version check
        python_version = sys.version_info[:2]
        if python_version < (3, 10):
            print(f"⚠️ Python {sys.version.split()[0]} is older than recommended (3.10+)")
        else:
            print(f"✅ Python {sys.version.split()[0]} is compatible")
        
        # Basic ONNX API check
        if hasattr(onnx.helper, "get_all_tensor_dtypes"):
            print("✅ ONNX helper API is available")
        else:
            print("❌ ONNX helper API is missing (upgrade ONNX to >= 1.14.0)")
            return 1
        
        if hasattr(onnx, "mapping"):
            print("⚠️ Deprecated onnx.mapping module detected (consider upgrading ONNX)")
    
    # Test basic functionality
    print(f"\n{'=' * 60}")
    print("Testing basic functionality...")
    print('=' * 60)
    
    try:
        # Test creating a simple graph
        inp = gs.Variable(name="input", dtype=np.float32, shape=(1, 3, 224, 224))
        out = gs.Variable(name="output", dtype=np.float32, shape=(1, 3, 224, 224))
        node = gs.Node(op="Identity", inputs=[inp], outputs=[out])
        graph = gs.Graph(nodes=[node], inputs=[inp], outputs=[out])
        
        # Test export
        model = gs.export_onnx(graph)
        
        # Test import
        imported_graph = gs.import_onnx(model)
        
        print("✅ Basic graph creation and import/export works")
        
    except Exception as e:
        print(f"❌ Basic functionality test failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    print(f"\n{'=' * 60}")
    print("✅ All checks passed! ONNX GraphSurgeon is properly installed.")
    print('=' * 60)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
