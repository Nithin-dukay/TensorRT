#!/bin/bash
#
# SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Shell wrapper for TensorRT Multi-Modal Deployment Tool
#

set -e

# Get the directory where this script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

# Set Python path
export PYTHONPATH="${SCRIPT_DIR}/src:${PYTHONPATH}"

# Check if Python is available
if ! command -v python3 &> /dev/null; then
    echo "Error: Python 3 is not installed or not in PATH"
    exit 1
fi

# Check if required dependencies are installed
if ! python3 -c "import yaml" &> /dev/null; then
    echo "Warning: Required dependencies may not be installed"
    echo "Run: pip install -r ${SCRIPT_DIR}/requirements.txt"
fi

# Run the Python CLI tool
python3 "${SCRIPT_DIR}/trt_multimodal_deploy.py" "$@"
