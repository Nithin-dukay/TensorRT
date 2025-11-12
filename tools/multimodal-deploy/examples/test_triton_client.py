#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Example Triton client for testing deployed models
#

import sys
import argparse
import numpy as np
import tritonclient.http as httpclient
from tritonclient.utils import InferenceServerException


def test_server_health(triton_url: str) -> bool:
    """Test if Triton Server is healthy."""
    try:
        client = httpclient.InferenceServerClient(url=triton_url)
        
        if not client.is_server_live():
            print("❌ Server is not live")
            return False
        
        if not client.is_server_ready():
            print("❌ Server is not ready")
            return False
        
        print("✅ Server is healthy")
        return True
        
    except Exception as e:
        print(f"❌ Failed to connect to server: {e}")
        return False


def list_models(triton_url: str) -> None:
    """List available models on Triton Server."""
    try:
        client = httpclient.InferenceServerClient(url=triton_url)
        models = client.get_model_repository_index()
        
        print("\nAvailable models:")
        for model in models:
            print(f"  - {model['name']}")
            
    except Exception as e:
        print(f"❌ Failed to list models: {e}")


def get_model_metadata(triton_url: str, model_name: str) -> dict:
    """Get model metadata."""
    try:
        client = httpclient.InferenceServerClient(url=triton_url)
        metadata = client.get_model_metadata(model_name)
        
        print(f"\nModel: {model_name}")
        print(f"Platform: {metadata.get('platform', 'N/A')}")
        print(f"Versions: {metadata.get('versions', [])}")
        
        print("\nInputs:")
        for input_meta in metadata.get('inputs', []):
            print(f"  - {input_meta['name']}: {input_meta['datatype']} {input_meta['shape']}")
        
        print("\nOutputs:")
        for output_meta in metadata.get('outputs', []):
            print(f"  - {output_meta['name']}: {output_meta['datatype']} {output_meta['shape']}")
        
        return metadata
        
    except Exception as e:
        print(f"❌ Failed to get model metadata: {e}")
        return {}


def test_inference(triton_url: str, model_name: str, model_version: str = "1") -> bool:
    """Test inference with dummy data."""
    try:
        client = httpclient.InferenceServerClient(url=triton_url)
        
        # Check if model is ready
        if not client.is_model_ready(model_name, model_version):
            print(f"❌ Model {model_name} is not ready")
            return False
        
        print(f"\n✅ Model {model_name} is ready")
        
        # Get model metadata to understand inputs
        metadata = client.get_model_metadata(model_name, model_version)
        
        # Prepare inputs (using dummy data)
        inputs = []
        for input_meta in metadata.get('inputs', []):
            name = input_meta['name']
            dtype = input_meta['datatype']
            shape = input_meta['shape']
            
            # Create dummy input data
            # Replace -1 with actual values
            actual_shape = [1 if s == -1 else s for s in shape]
            
            # Convert Triton dtype to numpy dtype
            np_dtype = _triton_to_numpy_dtype(dtype)
            
            # Generate random data
            data = np.random.randn(*actual_shape).astype(np_dtype)
            
            # Create input object
            input_obj = httpclient.InferInput(name, actual_shape, dtype)
            input_obj.set_data_from_numpy(data)
            inputs.append(input_obj)
            
            print(f"  Input: {name} {actual_shape} {dtype}")
        
        # Prepare outputs
        outputs = []
        for output_meta in metadata.get('outputs', []):
            name = output_meta['name']
            output_obj = httpclient.InferRequestedOutput(name)
            outputs.append(output_obj)
        
        # Run inference
        print("\nRunning inference...")
        results = client.infer(
            model_name=model_name,
            model_version=model_version,
            inputs=inputs,
            outputs=outputs
        )
        
        print("✅ Inference successful!")
        
        # Print output shapes
        for output_meta in metadata.get('outputs', []):
            name = output_meta['name']
            output_data = results.as_numpy(name)
            print(f"  Output: {name} {output_data.shape} {output_data.dtype}")
        
        return True
        
    except InferenceServerException as e:
        print(f"❌ Inference failed: {e}")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False


def _triton_to_numpy_dtype(triton_dtype: str):
    """Convert Triton data type to numpy dtype."""
    dtype_map = {
        'FP32': np.float32,
        'FP16': np.float16,
        'INT32': np.int32,
        'INT64': np.int64,
        'UINT8': np.uint8,
        'INT8': np.int8,
        'BOOL': np.bool_,
    }
    return dtype_map.get(triton_dtype, np.float32)


def main():
    parser = argparse.ArgumentParser(
        description='Test Triton Inference Server deployment'
    )
    parser.add_argument(
        '--url',
        type=str,
        default='localhost:8000',
        help='Triton Server URL (default: localhost:8000)'
    )
    parser.add_argument(
        '--model',
        type=str,
        help='Model name to test'
    )
    parser.add_argument(
        '--list-models',
        action='store_true',
        help='List available models'
    )
    parser.add_argument(
        '--test-inference',
        action='store_true',
        help='Test inference with dummy data'
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("Triton Inference Server Test Client")
    print("=" * 60)
    
    # Test server health
    if not test_server_health(args.url):
        sys.exit(1)
    
    # List models
    if args.list_models:
        list_models(args.url)
    
    # Test specific model
    if args.model:
        metadata = get_model_metadata(args.url, args.model)
        
        if args.test_inference and metadata:
            test_inference(args.url, args.model)
    
    print("\n" + "=" * 60)
    print("Test completed")
    print("=" * 60)


if __name__ == '__main__':
    main()
