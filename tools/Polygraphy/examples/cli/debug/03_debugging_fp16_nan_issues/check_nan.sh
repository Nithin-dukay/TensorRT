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

# Check script for use with polygraphy debug reduce
# This script checks if a model produces NaN values when run with FP16 in TensorRT
#
# Usage:
#   polygraphy debug reduce model.onnx --output reduced.onnx --check ./check_nan.sh
#
# The script receives the model path as the first argument ($1)

MODEL_PATH="$1"

# Run the model with TensorRT FP16 and check for NaN
# The grep -q makes the script exit with code 0 if NaN is found, 1 otherwise
polygraphy run "$MODEL_PATH" \
    --trt --fp16 \
    --precision-constraints none \
    --validate \
    --fail-fast 2>&1 | grep -q "NaN Detected"

# Exit code 0 means NaN was detected (failure reproduced)
# Exit code 1 means no NaN (failure not reproduced)
exit $?
