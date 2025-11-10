#!/usr/bin/env python3
"""
Native TensorRT INT8 Calibration (Alternative to QDQ ONNX)

This script demonstrates how to use TensorRT's native INT8 calibration
instead of QDQ ONNX models, which can avoid the optimizer issue #4600.

Usage:
    python native_int8_calibration.py model.onnx calibration_data/ output.engine
"""

import argparse
import sys
import os
import numpy as np
from pathlib import Path

try:
    import tensorrt as trt
    import pycuda.driver as cuda
    import pycuda.autoinit
except ImportError as e:
    print(f"Error: Required package not found: {e}")
    print("Please install required packages:")
    print("  pip install tensorrt pycuda")
    sys.exit(1)


class Int8EntropyCalibrator(trt.IInt8EntropyCalibrator2):
    """
    INT8 Entropy Calibrator for TensorRT
    
    This calibrator uses entropy minimization to find optimal
    quantization scales for INT8 inference.
    """
    
    def __init__(self, calibration_data_dir, cache_file, batch_size=1):
        """
        Initialize the calibrator
        
        Args:
            calibration_data_dir: Directory containing calibration data (.npy files)
            cache_file: Path to save/load calibration cache
            batch_size: Batch size for calibration
        """
        trt.IInt8EntropyCalibrator2.__init__(self)
        
        self.cache_file = cache_file
        self.batch_size = batch_size
        self.current_index = 0
        
        # Load calibration data
        self.calibration_data = self._load_calibration_data(calibration_data_dir)
        
        if not self.calibration_data:
            raise ValueError(f"No calibration data found in {calibration_data_dir}")
        
        print(f"Loaded {len(self.calibration_data)} calibration samples")
        
        # Allocate device memory for input
        self.device_input = None
        self.input_shape = None
    
    def _load_calibration_data(self, data_dir):
        """Load calibration data from directory"""
        data_dir = Path(data_dir)
        
        if not data_dir.exists():
            raise ValueError(f"Calibration data directory not found: {data_dir}")
        
        # Load .npy files
        data_files = sorted(data_dir.glob("*.npy"))
        
        if not data_files:
            # Try loading from subdirectories
            data_files = sorted(data_dir.glob("**/*.npy"))
        
        calibration_data = []
        for data_file in data_files:
            try:
                data = np.load(data_file)
                calibration_data.append(data)
            except Exception as e:
                print(f"Warning: Failed to load {data_file}: {e}")
        
        return calibration_data
    
    def get_batch_size(self):
        """Return the batch size"""
        return self.batch_size
    
    def get_batch(self, names):
        """
        Get next batch for calibration
        
        Args:
            names: List of input tensor names
            
        Returns:
            List of device pointers to input data, or None if no more batches
        """
        if self.current_index >= len(self.calibration_data):
            return None
        
        # Get current batch
        batch = self.calibration_data[self.current_index]
        self.current_index += 1
        
        # Ensure batch is contiguous and in correct format
        batch = np.ascontiguousarray(batch, dtype=np.float32)
        
        # Allocate device memory if not already done
        if self.device_input is None:
            self.input_shape = batch.shape
            self.device_input = cuda.mem_alloc(batch.nbytes)
        
        # Copy batch to device
        cuda.memcpy_htod(self.device_input, batch)
        
        return [int(self.device_input)]
    
    def read_calibration_cache(self):
        """
        Read calibration cache from file
        
        Returns:
            Calibration cache data, or None if cache doesn't exist
        """
        if os.path.exists(self.cache_file):
            print(f"Reading calibration cache from {self.cache_file}")
            with open(self.cache_file, "rb") as f:
                return f.read()
        return None
    
    def write_calibration_cache(self, cache):
        """
        Write calibration cache to file
        
        Args:
            cache: Calibration cache data to write
        """
        print(f"Writing calibration cache to {self.cache_file}")
        with open(self.cache_file, "wb") as f:
            f.write(cache)


class Int8MinMaxCalibrator(trt.IInt8MinMaxCalibrator):
    """
    INT8 MinMax Calibrator for TensorRT
    
    This calibrator uses min-max range to find quantization scales.
    Generally faster but may be less accurate than entropy calibration.
    """
    
    def __init__(self, calibration_data_dir, cache_file, batch_size=1):
        trt.IInt8MinMaxCalibrator.__init__(self)
        
        self.cache_file = cache_file
        self.batch_size = batch_size
        self.current_index = 0
        
        # Load calibration data
        self.calibration_data = self._load_calibration_data(calibration_data_dir)
        
        if not self.calibration_data:
            raise ValueError(f"No calibration data found in {calibration_data_dir}")
        
        print(f"Loaded {len(self.calibration_data)} calibration samples")
        
        self.device_input = None
        self.input_shape = None
    
    def _load_calibration_data(self, data_dir):
        """Load calibration data from directory"""
        data_dir = Path(data_dir)
        
        if not data_dir.exists():
            raise ValueError(f"Calibration data directory not found: {data_dir}")
        
        data_files = sorted(data_dir.glob("*.npy"))
        if not data_files:
            data_files = sorted(data_dir.glob("**/*.npy"))
        
        calibration_data = []
        for data_file in data_files:
            try:
                data = np.load(data_file)
                calibration_data.append(data)
            except Exception as e:
                print(f"Warning: Failed to load {data_file}: {e}")
        
        return calibration_data
    
    def get_batch_size(self):
        return self.batch_size
    
    def get_batch(self, names):
        if self.current_index >= len(self.calibration_data):
            return None
        
        batch = self.calibration_data[self.current_index]
        self.current_index += 1
        
        batch = np.ascontiguousarray(batch, dtype=np.float32)
        
        if self.device_input is None:
            self.input_shape = batch.shape
            self.device_input = cuda.mem_alloc(batch.nbytes)
        
        cuda.memcpy_htod(self.device_input, batch)
        
        return [int(self.device_input)]
    
    def read_calibration_cache(self):
        if os.path.exists(self.cache_file):
            print(f"Reading calibration cache from {self.cache_file}")
            with open(self.cache_file, "rb") as f:
                return f.read()
        return None
    
    def write_calibration_cache(self, cache):
        print(f"Writing calibration cache to {self.cache_file}")
        with open(self.cache_file, "wb") as f:
            f.write(cache)


def build_int8_engine(onnx_path, calibration_data_dir, output_engine_path, 
                     calibrator_type="entropy", batch_size=1, workspace_size=1<<30):
    """
    Build TensorRT INT8 engine using native calibration
    
    Args:
        onnx_path: Path to ONNX model (without QDQ nodes)
        calibration_data_dir: Directory containing calibration data
        output_engine_path: Path to save the engine
        calibrator_type: Type of calibrator ("entropy" or "minmax")
        batch_size: Batch size for calibration
        workspace_size: Workspace size in bytes (default: 1GB)
    
    Returns:
        True if successful, False otherwise
    """
    
    print("=" * 70)
    print("Building TensorRT INT8 Engine with Native Calibration")
    print("=" * 70)
    print(f"ONNX Model: {onnx_path}")
    print(f"Calibration Data: {calibration_data_dir}")
    print(f"Output Engine: {output_engine_path}")
    print(f"Calibrator: {calibrator_type}")
    print(f"Batch Size: {batch_size}")
    print("")
    
    # Create logger
    TRT_LOGGER = trt.Logger(trt.Logger.INFO)
    
    # Create builder
    builder = trt.Builder(TRT_LOGGER)
    
    # Create network with explicit batch
    network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(network_flags)
    
    # Create ONNX parser
    parser = trt.OnnxParser(network, TRT_LOGGER)
    
    # Parse ONNX model
    print("Parsing ONNX model...")
    with open(onnx_path, 'rb') as model_file:
        if not parser.parse(model_file.read()):
            print("ERROR: Failed to parse ONNX model")
            for error_idx in range(parser.num_errors):
                print(f"  Error {error_idx}: {parser.get_error(error_idx)}")
            return False
    
    print(f"Successfully parsed ONNX model: {network.num_layers} layers")
    
    # Create builder config
    config = builder.create_builder_config()
    
    # Set workspace size
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_size)
    print(f"Workspace size: {workspace_size / (1<<20):.0f} MB")
    
    # Enable INT8 and FP16
    config.set_flag(trt.BuilderFlag.INT8)
    config.set_flag(trt.BuilderFlag.FP16)
    print("Enabled INT8 and FP16 precision")
    
    # Create calibrator
    cache_file = f"calibration_{calibrator_type}.cache"
    
    if calibrator_type == "entropy":
        calibrator = Int8EntropyCalibrator(
            calibration_data_dir, cache_file, batch_size
        )
    elif calibrator_type == "minmax":
        calibrator = Int8MinMaxCalibrator(
            calibration_data_dir, cache_file, batch_size
        )
    else:
        print(f"ERROR: Unknown calibrator type: {calibrator_type}")
        return False
    
    config.int8_calibrator = calibrator
    print(f"Using {calibrator_type} calibrator")
    
    # Build engine
    print("\nBuilding engine (this may take a while)...")
    print("=" * 70)
    
    try:
        serialized_engine = builder.build_serialized_network(network, config)
        
        if serialized_engine is None:
            print("ERROR: Failed to build engine")
            return False
        
        # Save engine
        print(f"\nSaving engine to {output_engine_path}...")
        with open(output_engine_path, 'wb') as f:
            f.write(serialized_engine)
        
        print("=" * 70)
        print("SUCCESS: Engine built and saved successfully!")
        print("=" * 70)
        
        # Print engine info
        engine_size = os.path.getsize(output_engine_path)
        print(f"Engine size: {engine_size / (1<<20):.2f} MB")
        
        return True
        
    except Exception as e:
        print(f"ERROR: Exception during engine build: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Build TensorRT INT8 engine using native calibration",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Build with entropy calibrator (recommended)
  python native_int8_calibration.py model.onnx calib_data/ output.engine
  
  # Build with minmax calibrator (faster)
  python native_int8_calibration.py model.onnx calib_data/ output.engine --calibrator minmax
  
  # Specify batch size and workspace
  python native_int8_calibration.py model.onnx calib_data/ output.engine --batch-size 4 --workspace 2048

Note: The ONNX model should NOT contain QDQ nodes. If your model has QDQ nodes,
      remove them first using ONNX-GraphSurgeon or similar tools.
        """
    )
    
    parser.add_argument("onnx_model", help="Path to ONNX model (without QDQ nodes)")
    parser.add_argument("calibration_data", help="Directory containing calibration data (.npy files)")
    parser.add_argument("output_engine", help="Path to save the TensorRT engine")
    parser.add_argument("--calibrator", choices=["entropy", "minmax"], default="entropy",
                       help="Calibrator type (default: entropy)")
    parser.add_argument("--batch-size", type=int, default=1,
                       help="Batch size for calibration (default: 1)")
    parser.add_argument("--workspace", type=int, default=1024,
                       help="Workspace size in MB (default: 1024)")
    
    args = parser.parse_args()
    
    # Validate inputs
    if not os.path.exists(args.onnx_model):
        print(f"ERROR: ONNX model not found: {args.onnx_model}")
        return 1
    
    if not os.path.exists(args.calibration_data):
        print(f"ERROR: Calibration data directory not found: {args.calibration_data}")
        return 1
    
    # Convert workspace to bytes
    workspace_bytes = args.workspace * (1 << 20)
    
    # Build engine
    success = build_int8_engine(
        args.onnx_model,
        args.calibration_data,
        args.output_engine,
        args.calibrator,
        args.batch_size,
        workspace_bytes
    )
    
    if success:
        print("\nNext steps:")
        print(f"1. Test the engine:")
        print(f"   trtexec --loadEngine={args.output_engine} --iterations=100")
        print(f"\n2. Benchmark performance:")
        print(f"   trtexec --loadEngine={args.output_engine} --warmUp=1000 --iterations=10000")
        print(f"\n3. Validate accuracy:")
        print(f"   Compare outputs with original model using your test dataset")
        return 0
    else:
        print("\nEngine build failed. Troubleshooting:")
        print("1. Ensure ONNX model does NOT contain QDQ nodes")
        print("2. Verify calibration data format (should be .npy files)")
        print("3. Check TensorRT version compatibility")
        print("4. Try with --calibrator minmax")
        return 1


if __name__ == "__main__":
    sys.exit(main())
