#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Validation script for multimodal-deploy tool structure

import os
import sys
from pathlib import Path

def validate_structure():
    """Validate the tool directory structure"""
    
    base_dir = Path(__file__).parent
    
    required_files = [
        "README.md",
        "ISSUE_4640_SOLUTION.md",
        "requirements.txt",
        "trt_multimodal_deploy.py",
        "Dockerfile.multimodal",
        "docker-compose.yml",
        "src/__init__.py",
        "src/model_loader.py",
        "src/onnx_converter.py",
        "src/trt_builder.py",
        "src/triton_config_generator.py",
        "src/validator.py",
        "configs/flux.yaml",
        "configs/whisper.yaml",
        "configs/llava.yaml",
        "configs/qwen_vl.yaml",
        "examples/deploy_flux.sh",
        "examples/deploy_whisper.sh",
        "examples/deploy_resnet.sh",
    ]
    
    print("Validating TensorRT Multi-Modal Deployment Tool Structure")
    print("=" * 60)
    
    all_valid = True
    
    for file_path in required_files:
        full_path = base_dir / file_path
        if full_path.exists():
            size = full_path.stat().st_size
            print(f"✓ {file_path:50s} ({size:,} bytes)")
        else:
            print(f"✗ {file_path:50s} MISSING")
            all_valid = False
    
    print("=" * 60)
    
    if all_valid:
        print("✓ All required files present")
        print("\nStructure validation: PASSED")
        return 0
    else:
        print("✗ Some files are missing")
        print("\nStructure validation: FAILED")
        return 1

if __name__ == "__main__":
    sys.exit(validate_structure())
