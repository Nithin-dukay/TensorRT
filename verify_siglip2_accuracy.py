#!/usr/bin/env python3
"""
Verification script for SigLIP2 FP16 accuracy fix.

This script compares ONNX and TensorRT outputs to verify that the
FP16 precision fix is working correctly.

Usage:
    python verify_siglip2_accuracy.py <onnx_model> <trt_engine> <test_image>
    
Example:
    python verify_siglip2_accuracy.py \\
        model/img_en_ori.onnx \\
        model/img_en_fixed.engine \\
        test_image.jpg
"""

import sys
import os
import numpy as np
from PIL import Image


def load_and_preprocess_image(image_path, size=(256, 256)):
    """
    Load and preprocess image for SigLIP2 model.
    
    Args:
        image_path: Path to image file or URL
        size: Target size (width, height)
        
    Returns:
        Preprocessed image as numpy array (H, W, C) in float32
    """
    if image_path.startswith('http://') or image_path.startswith('https://'):
        from urllib.request import urlopen
        img = Image.open(urlopen(image_path))
    else:
        img = Image.open(image_path)
    
    # Resize and convert to RGB
    img = img.resize(size).convert('RGB')
    
    # Convert to numpy array
    img_array = np.array(img).astype(np.float32)
    
    return img_array


def run_onnx_inference(onnx_path, input_data):
    """
    Run inference using ONNX Runtime.
    
    Args:
        onnx_path: Path to ONNX model
        input_data: Input image data (H, W, C)
        
    Returns:
        Output features as numpy array
    """
    try:
        import onnxruntime as ort
    except ImportError:
        print("ERROR: onnxruntime not installed. Install with: pip install onnxruntime")
        return None
    
    print(f"\nRunning ONNX inference...")
    print(f"  Model: {onnx_path}")
    
    # Create session
    session = ort.InferenceSession(onnx_path)
    
    # Get input name
    input_name = session.get_inputs()[0].name
    print(f"  Input name: {input_name}")
    print(f"  Input shape: {input_data.shape}")
    
    # Add batch dimension if needed
    if len(input_data.shape) == 3:
        input_data = input_data[np.newaxis, ...]
    
    # Run inference
    outputs = session.run(None, {input_name: input_data})
    output = outputs[0]
    
    print(f"  Output shape: {output.shape}")
    print(f"  Output dtype: {output.dtype}")
    print(f"  Output range: [{output.min():.6f}, {output.max():.6f}]")
    
    return output


def run_tensorrt_inference(engine_path, input_data):
    """
    Run inference using TensorRT.
    
    Args:
        engine_path: Path to TensorRT engine
        input_data: Input image data (H, W, C)
        
    Returns:
        Output features as numpy array
    """
    try:
        import tensorrt as trt
        import pycuda.driver as cuda
        import pycuda.autoinit
    except ImportError:
        print("ERROR: tensorrt or pycuda not installed")
        print("Install with: pip install tensorrt pycuda")
        return None
    
    print(f"\nRunning TensorRT inference...")
    print(f"  Engine: {engine_path}")
    
    # Load engine
    logger = trt.Logger(trt.Logger.WARNING)
    with open(engine_path, 'rb') as f:
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(f.read())
    
    if engine is None:
        print("ERROR: Failed to load TensorRT engine")
        return None
    
    # Create execution context
    context = engine.create_execution_context()
    
    # Add batch dimension if needed
    if len(input_data.shape) == 3:
        input_data = input_data[np.newaxis, ...]
    
    # Get input/output shapes
    input_shape = input_data.shape
    output_shape = context.get_tensor_shape(engine.get_tensor_name(1))
    
    print(f"  Input shape: {input_shape}")
    print(f"  Output shape: {output_shape}")
    
    # Allocate host and device buffers
    h_input = cuda.pagelocked_empty(trt.volume(input_shape), dtype=np.float32)
    h_output = cuda.pagelocked_empty(trt.volume(output_shape), dtype=np.float32)
    d_input = cuda.mem_alloc(h_input.nbytes)
    d_output = cuda.mem_alloc(h_output.nbytes)
    
    # Copy input data
    np.copyto(h_input, input_data.ravel())
    cuda.memcpy_htod(d_input, h_input)
    
    # Set tensor addresses
    context.set_tensor_address(engine.get_tensor_name(0), int(d_input))
    context.set_tensor_address(engine.get_tensor_name(1), int(d_output))
    
    # Run inference
    context.execute_async_v3(cuda.Stream().handle)
    
    # Copy output
    cuda.memcpy_dtoh(h_output, d_output)
    output = h_output.reshape(output_shape)
    
    print(f"  Output dtype: {output.dtype}")
    print(f"  Output range: [{output.min():.6f}, {output.max():.6f}]")
    
    return output


def calculate_metrics(onnx_output, trt_output):
    """
    Calculate accuracy metrics between ONNX and TensorRT outputs.
    
    Args:
        onnx_output: ONNX model output
        trt_output: TensorRT engine output
        
    Returns:
        Dictionary of metrics
    """
    # Flatten arrays
    onnx_flat = onnx_output.flatten()
    trt_flat = trt_output.flatten()
    
    # Cosine similarity
    cosine_sim = np.dot(onnx_flat, trt_flat) / (
        np.linalg.norm(onnx_flat) * np.linalg.norm(trt_flat)
    )
    
    # Absolute differences
    abs_diff = np.abs(onnx_output - trt_output)
    max_abs_diff = np.max(abs_diff)
    mean_abs_diff = np.mean(abs_diff)
    median_abs_diff = np.median(abs_diff)
    
    # Relative differences
    rel_diff = abs_diff / (np.abs(onnx_output) + 1e-8)
    max_rel_diff = np.max(rel_diff)
    mean_rel_diff = np.mean(rel_diff)
    
    # Percentage of values within tolerance
    within_1e3 = np.mean(abs_diff < 1e-3) * 100
    within_1e4 = np.mean(abs_diff < 1e-4) * 100
    within_1e5 = np.mean(abs_diff < 1e-5) * 100
    
    return {
        'cosine_similarity': cosine_sim,
        'max_abs_diff': max_abs_diff,
        'mean_abs_diff': mean_abs_diff,
        'median_abs_diff': median_abs_diff,
        'max_rel_diff': max_rel_diff,
        'mean_rel_diff': mean_rel_diff,
        'within_1e3': within_1e3,
        'within_1e4': within_1e4,
        'within_1e5': within_1e5,
    }


def print_metrics(metrics):
    """Print accuracy metrics in a formatted way."""
    print(f"\n{'='*70}")
    print("Accuracy Metrics (ONNX vs TensorRT)")
    print(f"{'='*70}")
    
    # Cosine similarity
    cosine_sim = metrics['cosine_similarity']
    print(f"\nCosine Similarity: {cosine_sim:.8f}")
    if cosine_sim > 0.9999:
        status = "✓ EXCELLENT"
        color = ""
    elif cosine_sim > 0.999:
        status = "✓ VERY GOOD"
        color = ""
    elif cosine_sim > 0.99:
        status = "✓ GOOD"
        color = ""
    elif cosine_sim > 0.95:
        status = "⚠ ACCEPTABLE"
        color = ""
    else:
        status = "✗ POOR"
        color = ""
    print(f"  Status: {color}{status}")
    
    # Absolute differences
    print(f"\nAbsolute Differences:")
    print(f"  Maximum:  {metrics['max_abs_diff']:.6e}")
    print(f"  Mean:     {metrics['mean_abs_diff']:.6e}")
    print(f"  Median:   {metrics['median_abs_diff']:.6e}")
    
    # Relative differences
    print(f"\nRelative Differences:")
    print(f"  Maximum:  {metrics['max_rel_diff']:.6e}")
    print(f"  Mean:     {metrics['mean_rel_diff']:.6e}")
    
    # Tolerance analysis
    print(f"\nValues Within Tolerance:")
    print(f"  < 1e-3:   {metrics['within_1e3']:.2f}%")
    print(f"  < 1e-4:   {metrics['within_1e4']:.2f}%")
    print(f"  < 1e-5:   {metrics['within_1e5']:.2f}%")
    
    print(f"\n{'='*70}")
    
    # Overall assessment
    print("\nOverall Assessment:")
    if cosine_sim > 0.999:
        print("  ✓ PASS: Excellent accuracy! The FP16 fix is working correctly.")
        print("  The model should produce reliable results in production.")
        return True
    elif cosine_sim > 0.99:
        print("  ✓ PASS: Good accuracy. The FP16 fix is working.")
        print("  Minor differences are expected due to FP16 precision.")
        return True
    elif cosine_sim > 0.95:
        print("  ⚠ WARNING: Acceptable accuracy, but could be better.")
        print("  Consider checking if all normalization layers are fixed.")
        return True
    else:
        print("  ✗ FAIL: Poor accuracy. The FP16 fix may not be working.")
        print("  Expected cosine similarity > 0.99, got {:.6f}".format(cosine_sim))
        print("\n  Troubleshooting steps:")
        print("    1. Verify the engine was built with fix_siglip2_fp16.py")
        print("    2. Check that normalization layers are using FP32 compute")
        print("    3. Try using OBEY_PRECISION_CONSTRAINTS instead of PREFER")
        print("    4. Inspect the model with: polygraphy inspect model <model.onnx>")
        return False


def main():
    """Main entry point."""
    if len(sys.argv) < 3:
        print(__doc__)
        print("\nError: Missing required arguments")
        print("\nUsage:")
        print(f"  {sys.argv[0]} <onnx_model> <trt_engine> [test_image]")
        print("\nExample:")
        print(f"  {sys.argv[0]} model/img_en_ori.onnx model/img_en_fixed.engine test.jpg")
        print("\nIf test_image is not provided, a default test image will be downloaded.")
        sys.exit(1)
    
    onnx_path = sys.argv[1]
    engine_path = sys.argv[2]
    
    # Get test image
    if len(sys.argv) >= 4:
        image_path = sys.argv[3]
    else:
        # Use default test image
        image_path = 'https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/beignets-task-guide.png'
        print(f"No test image provided, using default: {image_path}")
    
    print(f"\n{'='*70}")
    print("SigLIP2 FP16 Accuracy Verification")
    print(f"{'='*70}")
    print(f"ONNX Model:    {onnx_path}")
    print(f"TensorRT Engine: {engine_path}")
    print(f"Test Image:    {image_path}")
    
    # Check files exist
    if not os.path.exists(onnx_path):
        print(f"\nERROR: ONNX model not found: {onnx_path}")
        sys.exit(1)
    
    if not os.path.exists(engine_path):
        print(f"\nERROR: TensorRT engine not found: {engine_path}")
        sys.exit(1)
    
    # Load and preprocess image
    print(f"\nLoading and preprocessing image...")
    input_data = load_and_preprocess_image(image_path)
    print(f"  Image shape: {input_data.shape}")
    print(f"  Image dtype: {input_data.dtype}")
    print(f"  Image range: [{input_data.min():.2f}, {input_data.max():.2f}]")
    
    # Run ONNX inference
    onnx_output = run_onnx_inference(onnx_path, input_data)
    if onnx_output is None:
        sys.exit(1)
    
    # Run TensorRT inference
    trt_output = run_tensorrt_inference(engine_path, input_data)
    if trt_output is None:
        sys.exit(1)
    
    # Calculate and print metrics
    metrics = calculate_metrics(onnx_output, trt_output)
    success = print_metrics(metrics)
    
    # Exit with appropriate code
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
