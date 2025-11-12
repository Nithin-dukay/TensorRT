#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
import os

# Read version from VERSION file in root
version_file = os.path.join(os.path.dirname(__file__), '..', '..', 'VERSION')
with open(version_file, 'r') as f:
    version = f.read().strip()

# Read README
with open('README.md', 'r', encoding='utf-8') as f:
    long_description = f.read()

setup(
    name='trt-multimodal-deploy',
    version=version,
    description='One-click containerized workflow for multi-modal model deployment with TensorRT and Triton Server',
    long_description=long_description,
    long_description_content_type='text/markdown',
    author='NVIDIA Corporation',
    author_email='tensorrt@nvidia.com',
    url='https://github.com/NVIDIA/TensorRT',
    license='Apache 2.0',
    packages=find_packages(),
    python_requires='>=3.8',
    install_requires=[
        'numpy>=1.20.0',
        'pyyaml>=5.4.0',
        'requests>=2.25.0',
        'tqdm>=4.60.0',
        'coloredlogs>=15.0',
        'huggingface-hub>=0.16.0',
        'onnx>=1.12.0',
        'onnxruntime>=1.12.0',
        'tensorrt>=8.6.0',
        'tritonclient[all]>=2.30.0',
    ],
    extras_require={
        'dev': [
            'pytest>=7.0.0',
            'pytest-cov>=3.0.0',
            'black>=22.0.0',
            'flake8>=4.0.0',
            'mypy>=0.950',
        ],
        'torch': [
            'torch>=2.0.0',
            'torchvision>=0.15.0',
        ],
        'tensorflow': [
            'tensorflow>=2.10.0',
        ],
    },
    entry_points={
        'console_scripts': [
            'trt-multimodal-deploy=multimodal_deploy.cli:main',
        ],
    },
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Developers',
        'Intended Audience :: Science/Research',
        'License :: OSI Approved :: Apache Software License',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
        'Topic :: Software Development :: Libraries :: Python Modules',
    ],
    keywords='tensorrt triton onnx deployment inference multi-modal',
    project_urls={
        'Documentation': 'https://docs.nvidia.com/deeplearning/tensorrt/',
        'Source': 'https://github.com/NVIDIA/TensorRT',
        'Tracker': 'https://github.com/NVIDIA/TensorRT/issues',
    },
)
