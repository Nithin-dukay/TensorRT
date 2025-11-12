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

from setuptools import setup, find_packages
from pathlib import Path

# Read the README file
readme_file = Path(__file__).parent / "README.md"
long_description = readme_file.read_text() if readme_file.exists() else ""

# Read requirements
requirements_file = Path(__file__).parent / "requirements.txt"
requirements = []
if requirements_file.exists():
    requirements = [
        line.strip()
        for line in requirements_file.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]

setup(
    name="trt-multimodal-deploy",
    version="1.0.0",
    author="NVIDIA CORPORATION",
    author_email="tensorrt@nvidia.com",
    description="One-click containerized workflow for multi-modal model deployment (ONNX→TRT + Triton Server)",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/NVIDIA/TensorRT",
    packages=find_packages(),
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
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "black>=22.0.0",
            "flake8>=4.0.0",
            "mypy>=0.950",
        ],
    },
    scripts=[
        "bin/trt-multimodal-deploy",
    ],
    include_package_data=True,
    package_data={
        "multimodal_deploy": ["../configs/*.yaml"],
    },
    zip_safe=False,
    keywords="tensorrt triton onnx deployment multi-modal ai ml inference",
    project_urls={
        "Bug Reports": "https://github.com/NVIDIA/TensorRT/issues",
        "Documentation": "https://docs.nvidia.com/deeplearning/tensorrt/",
        "Source": "https://github.com/NVIDIA/TensorRT",
    },
)
