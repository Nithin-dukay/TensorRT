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
Version compatibility checking utilities for ONNX GraphSurgeon.
"""

import sys
import warnings
from typing import Tuple


def parse_version(version_string: str) -> Tuple[int, ...]:
    """
    Parse a version string into a tuple of integers.
    
    Args:
        version_string: Version string like "1.14.0"
        
    Returns:
        Tuple of version components as integers
    """
    try:
        return tuple(int(x) for x in version_string.split(".")[:3])
    except (ValueError, AttributeError):
        return (0, 0, 0)


def check_onnx_compatibility():
    """
    Check if the installed ONNX version is compatible with this version of ONNX GraphSurgeon.
    Issues warnings if compatibility issues are detected.
    """
    try:
        import onnx
    except ImportError:
        warnings.warn(
            "ONNX is not installed. Please install ONNX to use ONNX GraphSurgeon.",
            ImportWarning,
        )
        return False

    onnx_version = parse_version(onnx.__version__)
    
    # Minimum supported ONNX version (1.14.0)
    min_version = (1, 14, 0)
    # Maximum supported ONNX version (1.16.1)
    max_version = (1, 16, 1)
    
    if onnx_version < min_version:
        warnings.warn(
            f"ONNX version {onnx.__version__} is older than the minimum supported version 1.14.0. "
            f"Please upgrade ONNX: pip install --upgrade 'onnx>=1.14.0,<=1.16.1'",
            UserWarning,
        )
        return False
    
    if onnx_version > max_version:
        warnings.warn(
            f"ONNX version {onnx.__version__} is newer than the maximum tested version 1.16.1. "
            f"This may cause compatibility issues. Consider using: pip install 'onnx>=1.14.0,<=1.16.1'",
            UserWarning,
        )
        return False
    
    # Check for required ONNX helper functions (added in ONNX 1.14.0)
    if not hasattr(onnx.helper, "get_all_tensor_dtypes"):
        warnings.warn(
            f"ONNX version {onnx.__version__} does not have the required 'get_all_tensor_dtypes' function. "
            f"Please upgrade ONNX: pip install --upgrade 'onnx>=1.14.0,<=1.16.1'",
            UserWarning,
        )
        return False
    
    if not hasattr(onnx.helper, "tensor_dtype_to_np_dtype"):
        warnings.warn(
            f"ONNX version {onnx.__version__} does not have the required 'tensor_dtype_to_np_dtype' function. "
            f"Please upgrade ONNX: pip install --upgrade 'onnx>=1.14.0,<=1.16.1'",
            UserWarning,
        )
        return False
    
    return True


def check_python_compatibility():
    """
    Check if the Python version is compatible with ONNX GraphSurgeon.
    Issues warnings if compatibility issues are detected.
    """
    python_version = sys.version_info[:2]
    
    # Minimum supported Python version
    min_version = (3, 10)
    # Maximum tested Python version
    max_version = (3, 13)
    
    if python_version < min_version:
        warnings.warn(
            f"Python {sys.version.split()[0]} is older than the minimum recommended version 3.10. "
            f"Some features may not work correctly.",
            UserWarning,
        )
        return False
    
    if python_version > max_version:
        warnings.warn(
            f"Python {sys.version.split()[0]} is newer than the maximum tested version 3.13. "
            f"This version has not been fully tested.",
            UserWarning,
        )
    
    return True


def print_version_info():
    """
    Print version information for debugging purposes.
    """
    import onnx_graphsurgeon
    
    print("=" * 60)
    print("ONNX GraphSurgeon Version Information")
    print("=" * 60)
    print(f"Python: {sys.version}")
    print(f"ONNX GraphSurgeon: {onnx_graphsurgeon.__version__}")
    
    try:
        import onnx
        print(f"ONNX: {onnx.__version__}")
        
        # Check for required APIs
        has_get_all_dtypes = hasattr(onnx.helper, "get_all_tensor_dtypes")
        has_dtype_to_np = hasattr(onnx.helper, "tensor_dtype_to_np_dtype")
        
        print(f"  - onnx.helper.get_all_tensor_dtypes: {'✅' if has_get_all_dtypes else '❌'}")
        print(f"  - onnx.helper.tensor_dtype_to_np_dtype: {'✅' if has_dtype_to_np else '❌'}")
        
        # Check for deprecated API (should not exist)
        has_mapping = hasattr(onnx, "mapping")
        if has_mapping:
            print(f"  - onnx.mapping (deprecated): ⚠️ Present (should not be used)")
        
    except ImportError:
        print("ONNX: ❌ Not installed")
    
    try:
        import numpy as np
        print(f"NumPy: {np.__version__}")
    except ImportError:
        print("NumPy: ❌ Not installed")
    
    print("=" * 60)
    
    # Run compatibility checks
    python_ok = check_python_compatibility()
    onnx_ok = check_onnx_compatibility()
    
    if python_ok and onnx_ok:
        print("✅ All compatibility checks passed")
    else:
        print("⚠️ Some compatibility issues detected (see warnings above)")
    
    print("=" * 60)


if __name__ == "__main__":
    print_version_info()
