"""
SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Setup script for TensorRT Multi-Modal Deployment Tool
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read README
readme_file = Path(__file__).parent / "README.md"
long_description = ""
if readme_file.exists():
    long_description = readme_file.read_text(encoding="utf-8")

setup(
    name="trt-multimodal-deploy",
    version="1.0.0",
    author="NVIDIA Corporation",
    author_email="tensorrt@nvidia.com",
    description="One-click containerized workflow for multi-modal model deployment using TensorRT and Triton Server",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/NVIDIA/TensorRT",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: Apache Software License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    python_requires=">=3.8",
    install_requires=[
        "pyyaml>=6.0",
        "numpy>=1.20.0",
    ],
    extras_require={
        "full": [
            "tensorrt>=10.0.0",
            "torch>=2.0.0",
            "transformers>=4.30.0",
            "diffusers>=0.20.0",
            "onnx>=1.14.0",
            "onnxruntime-gpu>=1.15.0",
            "huggingface_hub>=0.16.0",
            "tritonclient[all]>=2.40.0",
            "nvidia-ml-py3>=7.352.0",
            "pillow>=9.0.0",
            "accelerate>=0.20.0",
        ],
        "dev": [
            "pytest>=7.0.0",
            "black>=22.0.0",
            "flake8>=4.0.0",
            "mypy>=0.950",
        ],
    },
    entry_points={
        "console_scripts": [
            "trt-multimodal-deploy=trt_multimodal_deploy.cli:main",
        ],
    },
    include_package_data=True,
    zip_safe=False,
)
