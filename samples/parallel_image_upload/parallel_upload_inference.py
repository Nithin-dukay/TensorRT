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
Parallel Image Upload and Inference with TensorRT

This sample demonstrates how to achieve truly parallel image uploads from host to device
using multiple CUDA streams, and how to perform parallel inference using multiple
TensorRT execution contexts.

Key concepts demonstrated:
1. Separate pinned memory buffers for each stream (CRITICAL for parallel transfers)
2. Separate device memory buffers for each stream (CRITICAL for parallel transfers)
3. Independent CUDA streams for upload operations
4. Event-based synchronization between upload and inference
5. Multiple TensorRT execution contexts for parallel inference
"""

import numpy as np
import tensorrt as trt
from cuda import cuda, cudart
import time
from typing import List, Tuple, Optional

def check_cuda_err(err):
    """Check CUDA error and raise exception if error occurred"""
    if isinstance(err, cuda.CUresult):
        if err != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"CUDA Error: {err}")
    if isinstance(err, cudart.cudaError_t):
        if err != cudart.cudaError_t.cudaSuccess:
            raise RuntimeError(f"CUDA Runtime Error: {err}")

def cuda_call(call):
    """Wrapper for CUDA calls that checks for errors"""
    err, *res = call
    check_cuda_err(err)
    if len(res) == 1:
        return res[0]
    return res


class ParallelImageUploader:
    """
    Manages parallel image uploads using multiple CUDA streams.
    
    This class demonstrates the correct way to achieve parallel HtoD transfers:
    - Separate pinned memory buffers for each stream
    - Separate device memory buffers for each stream
    - Independent CUDA streams for each upload operation
    - Events for synchronization between upload and inference
    """
    
    MAX_UPLOAD_STREAMS = 4
    
    def __init__(self, image_width: int, image_height: int, channels: int, max_images_per_stream: int):
        """
        Initialize the parallel image uploader.
        
        Args:
            image_width: Width of input images
            image_height: Height of input images
            channels: Number of channels (e.g., 3 for RGB)
            max_images_per_stream: Maximum images that can be uploaded per stream
        """
        self.image_width = image_width
        self.image_height = image_height
        self.channels = channels
        self.max_images_per_stream = max_images_per_stream
        
        # Calculate buffer size per stream
        image_bytes = image_width * image_height * channels
        self.buffer_size_per_stream = image_bytes * max_images_per_stream
        
        print("Initializing ParallelImageUploader:")
        print(f"  Image size: {image_width}x{image_height}x{channels}")
        print(f"  Max images per stream: {max_images_per_stream}")
        print(f"  Buffer size per stream: {self.buffer_size_per_stream} bytes")
        print(f"  Number of streams: {self.MAX_UPLOAD_STREAMS}")
        
        # Allocate resources for each stream
        self.pinned_buffers = []
        self.device_buffers = []
        self.upload_streams = []
        self.transfer_events = []
        self.image_counts = [0] * self.MAX_UPLOAD_STREAMS
        
        for i in range(self.MAX_UPLOAD_STREAMS):
            # Allocate separate pinned buffer for each stream
            # This is CRITICAL for parallel transfers
            pinned_buffer = cuda_call(cudart.cudaMallocHost(self.buffer_size_per_stream))
            self.pinned_buffers.append(pinned_buffer)
            
            # Allocate separate device buffer for each stream
            # This is also CRITICAL for parallel transfers
            device_buffer = cuda_call(cudart.cudaMalloc(self.buffer_size_per_stream))
            self.device_buffers.append(device_buffer)
            
            # Create independent CUDA stream
            stream = cuda_call(cudart.cudaStreamCreate())
            self.upload_streams.append(stream)
            
            # Create event for synchronization
            event = cuda_call(cudart.cudaEventCreate())
            self.transfer_events.append(event)
            
            print(f"  Stream {i} initialized successfully")
    
    def upload_images(self, images: List[np.ndarray]) -> bool:
        """
        Upload images to GPU in parallel across multiple streams.
        
        Args:
            images: List of numpy arrays containing image data (host memory)
            
        Returns:
            True if successful, False otherwise
        """
        total_images = len(images)
        images_per_stream = (total_images + self.MAX_UPLOAD_STREAMS - 1) // self.MAX_UPLOAD_STREAMS
        
        print(f"Uploading {total_images} images across {self.MAX_UPLOAD_STREAMS} streams")
        
        # Distribute images across streams
        for stream_idx in range(self.MAX_UPLOAD_STREAMS):
            start_idx = stream_idx * images_per_stream
            end_idx = min(start_idx + images_per_stream, total_images)
            
            if start_idx >= total_images:
                self.image_counts[stream_idx] = 0
                continue
            
            # Copy images to this stream's pinned buffer
            offset = 0
            image_count = 0
            
            # Create numpy array view of pinned buffer
            pinned_array = np.frombuffer(
                (ctypes.c_uint8 * self.buffer_size_per_stream).from_address(self.pinned_buffers[stream_idx]),
                dtype=np.uint8
            )
            
            for i in range(start_idx, end_idx):
                image_bytes = images[i].nbytes
                
                if offset + image_bytes > self.buffer_size_per_stream:
                    print(f"Warning: Buffer overflow for stream {stream_idx}, skipping remaining images")
                    break
                
                # Copy to stream-specific pinned buffer
                pinned_array[offset:offset + image_bytes] = images[i].ravel()
                offset += image_bytes
                image_count += 1
            
            self.image_counts[stream_idx] = image_count
            
            # Async copy from pinned buffer to GPU
            # Because each stream has its own pinned and device buffers,
            # these transfers can truly execute in parallel
            if offset > 0:
                cuda_call(cudart.cudaMemcpyAsync(
                    self.device_buffers[stream_idx],
                    self.pinned_buffers[stream_idx],
                    offset,
                    cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
                    self.upload_streams[stream_idx]
                ))
                
                # Record event to mark completion of this transfer
                cuda_call(cudart.cudaEventRecord(self.transfer_events[stream_idx], self.upload_streams[stream_idx]))
                
                print(f"  Stream {stream_idx}: uploaded {image_count} images ({offset} bytes)")
        
        return True
    
    def get_device_buffer(self, stream_idx: int) -> int:
        """Get the device buffer pointer for a specific stream"""
        if 0 <= stream_idx < self.MAX_UPLOAD_STREAMS:
            return self.device_buffers[stream_idx]
        return 0
    
    def get_upload_stream(self, stream_idx: int):
        """Get the upload stream for a specific stream index"""
        if 0 <= stream_idx < self.MAX_UPLOAD_STREAMS:
            return self.upload_streams[stream_idx]
        return None
    
    def get_transfer_event(self, stream_idx: int):
        """Get the transfer event for a specific stream index"""
        if 0 <= stream_idx < self.MAX_UPLOAD_STREAMS:
            return self.transfer_events[stream_idx]
        return None
    
    def get_image_count(self, stream_idx: int) -> int:
        """Get the number of images uploaded in a specific stream"""
        if 0 <= stream_idx < self.MAX_UPLOAD_STREAMS:
            return self.image_counts[stream_idx]
        return 0
    
    def synchronize(self):
        """Wait for all uploads to complete"""
        for i in range(self.MAX_UPLOAD_STREAMS):
            if self.image_counts[i] > 0:
                cuda_call(cudart.cudaStreamSynchronize(self.upload_streams[i]))
    
    def cleanup(self):
        """Free all allocated resources"""
        for i in range(self.MAX_UPLOAD_STREAMS):
            if self.pinned_buffers[i]:
                cuda_call(cudart.cudaFreeHost(self.pinned_buffers[i]))
            if self.device_buffers[i]:
                cuda_call(cudart.cudaFree(self.device_buffers[i]))
            if self.upload_streams[i]:
                cuda_call(cudart.cudaStreamDestroy(self.upload_streams[i]))
            if self.transfer_events[i]:
                cuda_call(cudart.cudaEventDestroy(self.transfer_events[i]))
    
    def __del__(self):
        """Destructor to ensure cleanup"""
        try:
            self.cleanup()
        except:
            pass


class ParallelInferenceEngine:
    """
    Manages parallel inference using multiple TensorRT execution contexts.
    """
    
    MAX_INFERENCE_STREAMS = 4
    
    def __init__(self, engine_path: str):
        """
        Initialize the inference engine.
        
        Args:
            engine_path: Path to the serialized TensorRT engine file
        """
        # TensorRT logger
        self.logger = trt.Logger(trt.Logger.WARNING)
        
        # Load engine from file
        print(f"Loading engine from {engine_path}...")
        with open(engine_path, 'rb') as f:
            engine_data = f.read()
        
        # Create runtime and deserialize engine
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(engine_data)
        
        if not self.engine:
            raise RuntimeError("Failed to deserialize engine")
        
        print("Engine loaded successfully")
        print(f"Creating {self.MAX_INFERENCE_STREAMS} execution contexts...")
        
        # Create multiple execution contexts for parallel inference
        self.contexts = []
        self.inference_streams = []
        self.inference_events = []
        
        for i in range(self.MAX_INFERENCE_STREAMS):
            context = self.engine.create_execution_context()
            if not context:
                raise RuntimeError(f"Failed to create execution context {i}")
            self.contexts.append(context)
            
            stream = cuda_call(cudart.cudaStreamCreate())
            self.inference_streams.append(stream)
            
            event = cuda_call(cudart.cudaEventCreate())
            self.inference_events.append(event)
            
            print(f"  Context {i} created successfully")
    
    def run_parallel_inference(self, uploader: ParallelImageUploader, output_buffers: List[int]) -> bool:
        """
        Run parallel inference on uploaded images.
        
        Args:
            uploader: Reference to the image uploader
            output_buffers: List of output buffer pointers (device memory)
            
        Returns:
            True if successful, False otherwise
        """
        print("Running parallel inference...")
        
        for stream_idx in range(self.MAX_INFERENCE_STREAMS):
            image_count = uploader.get_image_count(stream_idx)
            if image_count == 0:
                continue
            
            # Make inference stream wait for upload to complete
            # This is CRITICAL for correctness
            cuda_call(cudart.cudaStreamWaitEvent(
                self.inference_streams[stream_idx],
                uploader.get_transfer_event(stream_idx),
                0
            ))
            
            # Set tensor addresses for this context
            # Note: This is a simplified example. In practice, you need to:
            # 1. Get the actual tensor names from your engine
            # 2. Set appropriate input/output shapes if using dynamic shapes
            # 3. Handle multiple inputs/outputs as needed
            
            # Example (adjust based on your model):
            # self.contexts[stream_idx].set_tensor_address("input", uploader.get_device_buffer(stream_idx))
            # self.contexts[stream_idx].set_tensor_address("output", output_buffers[stream_idx])
            
            # Execute inference asynchronously
            # success = self.contexts[stream_idx].execute_async_v3(self.inference_streams[stream_idx])
            # if not success:
            #     print(f"Error: Inference failed for stream {stream_idx}")
            #     return False
            
            # Record completion event
            cuda_call(cudart.cudaEventRecord(self.inference_events[stream_idx], self.inference_streams[stream_idx]))
            
            print(f"  Stream {stream_idx}: inference enqueued for {image_count} images")
        
        # Wait for all inference to complete
        print("Waiting for all inference to complete...")
        for i in range(self.MAX_INFERENCE_STREAMS):
            if uploader.get_image_count(i) > 0:
                cuda_call(cudart.cudaEventSynchronize(self.inference_events[i]))
        
        print("All inference completed successfully")
        return True
    
    def cleanup(self):
        """Free all allocated resources"""
        for i in range(self.MAX_INFERENCE_STREAMS):
            if self.inference_streams[i]:
                cuda_call(cudart.cudaStreamDestroy(self.inference_streams[i]))
            if self.inference_events[i]:
                cuda_call(cudart.cudaEventDestroy(self.inference_events[i]))
    
    def __del__(self):
        """Destructor to ensure cleanup"""
        try:
            self.cleanup()
        except:
            pass


def main():
    """Main function demonstrating parallel upload and inference"""
    print("=== TensorRT Parallel Image Upload and Inference Demo ===")
    print()
    
    # Configuration
    IMAGE_WIDTH = 640
    IMAGE_HEIGHT = 640
    CHANNELS = 3
    TOTAL_IMAGES = 16
    MAX_IMAGES_PER_STREAM = 8
    
    # Initialize uploader
    uploader = ParallelImageUploader(IMAGE_WIDTH, IMAGE_HEIGHT, CHANNELS, MAX_IMAGES_PER_STREAM)
    print()
    
    # Create dummy image data for demonstration
    print("Creating dummy image data...")
    images = []
    image_bytes = IMAGE_WIDTH * IMAGE_HEIGHT * CHANNELS
    
    for i in range(TOTAL_IMAGES):
        # Create dummy image (in practice, load actual images)
        image = np.arange(image_bytes, dtype=np.uint8) + i * 10
        image = image.reshape((IMAGE_HEIGHT, IMAGE_WIDTH, CHANNELS))
        images.append(image)
    
    print(f"Created {TOTAL_IMAGES} dummy images")
    print()
    
    # Measure upload time
    upload_start = time.perf_counter()
    
    if not uploader.upload_images(images):
        print("Failed to upload images")
        return 1
    
    uploader.synchronize()
    
    upload_end = time.perf_counter()
    upload_duration = (upload_end - upload_start) * 1000  # Convert to ms
    
    print()
    print(f"Upload completed in {upload_duration:.2f} ms")
    print()
    
    # Note: For actual inference, you would:
    # 1. Load your TensorRT engine
    # 2. Allocate output buffers
    # 3. Run inference using ParallelInferenceEngine
    
    # Example:
    # engine = ParallelInferenceEngine("model.engine")
    # output_buffers = [cuda_call(cudart.cudaMalloc(output_size)) for _ in range(4)]
    # engine.run_parallel_inference(uploader, output_buffers)
    
    print("=== Demo completed successfully ===")
    print()
    print("To profile this application with Nsight Systems:")
    print("  nsys profile --trace=cuda,nvtx --output=profile python parallel_upload_inference.py")
    print()
    print("In the Nsight Systems timeline, you should see:")
    print("  - Multiple overlapping HtoD (Host-to-Device) transfers")
    print("  - Transfers occurring in different CUDA streams simultaneously")
    print("  - Proper synchronization between upload and inference streams")
    
    # Cleanup
    uploader.cleanup()
    
    return 0


if __name__ == "__main__":
    import ctypes
    exit(main())
