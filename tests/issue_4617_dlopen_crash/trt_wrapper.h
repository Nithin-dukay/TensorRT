/*
 * SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef TRT_WRAPPER_H
#define TRT_WRAPPER_H

#ifdef __cplusplus
extern "C" {
#endif

//!
//! \brief Test function that creates and destroys a TensorRT IBuilder
//!
//! This function demonstrates the issue where TensorRT's internal cleanup
//! of libnvinfer_builder_resource.so causes crashes when called from a
//! dynamically loaded library.
//!
//! \return 0 on success, non-zero on failure
//!
int test_tensorrt_builder();

#ifdef __cplusplus
}
#endif

#endif // TRT_WRAPPER_H
