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
Example Triton client for deployed multi-modal models
"""

import argparse
import numpy as np
import tritonclient.http as httpclient
from tritonclient.utils import InferenceServerException


def main():
    parser = argparse.ArgumentParser(description="Triton Inference Client Example")
    parser.add_argument(
        "--url",
        type=str,
        default="localhost:8000",
        help="Triton server URL (default: localhost:8000)"
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Model name"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Batch size (default: 1)"
    )
    args = parser.parse_args()

    try:
        # Create Triton client
        print(f"Connecting to Triton server at {args.url}...")
        triton_client = httpclient.InferenceServerClient(url=args.url)

        # Check server health
        if not triton_client.is_server_live():
            print("ERROR: Triton server is not live")
            return 1

        if not triton_client.is_server_ready():
            print("ERROR: Triton server is not ready")
            return 1

        print("✓ Server is live and ready")

        # Check if model is ready
        if not triton_client.is_model_ready(args.model):
            print(f"ERROR: Model '{args.model}' is not ready")
            return 1

        print(f"✓ Model '{args.model}' is ready")

        # Get model metadata
        metadata = triton_client.get_model_metadata(args.model)
        print(f"\nModel Metadata:")
        print(f"  Name: {metadata['name']}")
        print(f"  Versions: {metadata['versions']}")
        print(f"  Platform: {metadata['platform']}")

        # Get model configuration
        config = triton_client.get_model_config(args.model)
        print(f"\nModel Configuration:")
        print(f"  Max Batch Size: {config['config']['max_batch_size']}")
        
        print(f"\n  Inputs:")
        for inp in config['config']['input']:
            print(f"    - {inp['name']}: {inp['data_type']} {inp['dims']}")
        
        print(f"\n  Outputs:")
        for out in config['config']['output']:
            print(f"    - {out['name']}: {out['data_type']} {out['dims']}")

        # Prepare dummy input data (replace with actual data)
        print(f"\nPreparing input data...")
        inputs = []
        
        for inp in config['config']['input']:
            # Create dummy data based on input shape
            shape = [args.batch_size] + [dim if dim > 0 else 1 for dim in inp['dims']]
            
            # Determine data type
            if 'INT' in inp['data_type']:
                data = np.random.randint(0, 100, size=shape).astype(np.int32)
            else:
                data = np.random.randn(*shape).astype(np.float32)
            
            print(f"  {inp['name']}: shape={data.shape}, dtype={data.dtype}")
            
            # Create input object
            input_obj = httpclient.InferInput(
                inp['name'],
                data.shape,
                inp['data_type']
            )
            input_obj.set_data_from_numpy(data)
            inputs.append(input_obj)

        # Prepare outputs
        outputs = [
            httpclient.InferRequestedOutput(out['name'])
            for out in config['config']['output']
        ]

        # Perform inference
        print(f"\nPerforming inference...")
        response = triton_client.infer(
            args.model,
            inputs=inputs,
            outputs=outputs
        )

        # Get results
        print(f"\nInference Results:")
        for out in config['config']['output']:
            output_data = response.as_numpy(out['name'])
            print(f"  {out['name']}: shape={output_data.shape}, dtype={output_data.dtype}")
            print(f"    Sample values: {output_data.flatten()[:5]}")

        print(f"\n✓ Inference completed successfully!")
        return 0

    except InferenceServerException as e:
        print(f"ERROR: Inference failed: {e}")
        return 1
    except Exception as e:
        print(f"ERROR: {e}")
        return 1


if __name__ == "__main__":
    exit(main())
