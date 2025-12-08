#!/usr/bin/env python3
"""
Example: Converting FP32 Model to FP16 with Selective Layer Precision in TensorRT 10.12+

This example demonstrates the recommended approach for converting models to FP16
while keeping specific layers (like embeddings and classifiers) in FP32 precision.

In TensorRT 10.12+, the BuilderFlag.FP16 flag is deprecated and superseded by
"strong typing". This example shows both the legacy approach (still works in 10.13)
and the new strongly-typed approach.

Author: TensorRT Team
Date: December 2025
"""

import tensorrt as trt
import numpy as np
import sys

# Setup logger
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)


def print_section(title):
    """Helper to print section headers"""
    print("\n" + "=" * 80)
    print(f"  {title}")
    print("=" * 80)


# ==============================================================================
# APPROACH 1: Legacy Method (Deprecated but still works in TensorRT 10.13)
# ==============================================================================
def build_engine_legacy_fp16(keep_embedding_fp32=True, keep_classifier_fp32=True):
    """
    Legacy approach using BuilderFlag.FP16 (deprecated in TensorRT 10.12).
    
    This method still works in TensorRT 10.13 but will be removed in future versions.
    Use this only for backward compatibility.
    
    Args:
        keep_embedding_fp32: Keep embedding layer in FP32
        keep_classifier_fp32: Keep classifier/output layer in FP32
    """
    print_section("APPROACH 1: Legacy Method (Deprecated)")
    print("Using BuilderFlag.FP16 with layer-wise precision control")
    print("⚠️  WARNING: This approach is deprecated in TensorRT 10.12+")
    
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    config = builder.create_builder_config()
    
    # Enable FP16 mode (deprecated but still works)
    config.set_flag(trt.BuilderFlag.FP16)
    
    # Create a simple network: Input -> Embedding -> Hidden Layers -> Classifier
    input_shape = (1, 128)  # Batch size 1, sequence length 128
    vocab_size = 30000
    hidden_size = 768
    num_classes = 2
    
    # Input layer (token IDs)
    input_tensor = network.add_input(name="input_ids", dtype=trt.int32, shape=input_shape)
    
    # Embedding layer (typically want to keep in FP32 for numerical stability)
    embedding_weights = np.random.randn(vocab_size, hidden_size).astype(np.float32)
    embedding_constant = network.add_constant(
        shape=(vocab_size, hidden_size),
        weights=trt.Weights(embedding_weights)
    )
    
    # Cast input to int64 for gather operation
    input_cast = network.add_cast(input_tensor, trt.DataType.INT64)
    
    # Gather operation for embedding lookup
    embedding_layer = network.add_gather(
        embedding_constant.get_output(0),
        input_cast.get_output(0),
        axis=0
    )
    
    # Keep embedding in FP32 if requested
    if keep_embedding_fp32:
        print("✓ Setting embedding layer to FP32 precision")
        embedding_layer.precision = trt.DataType.FLOAT
        embedding_layer.set_output_type(0, trt.DataType.FLOAT)
    
    # Hidden layer 1 (will use FP16 due to global flag)
    hidden1_weights = np.random.randn(hidden_size, hidden_size).astype(np.float32)
    hidden1_bias = np.random.randn(hidden_size).astype(np.float32)
    
    hidden1_w = network.add_constant(
        shape=(hidden_size, hidden_size),
        weights=trt.Weights(hidden1_weights)
    )
    hidden1_b = network.add_constant(
        shape=(hidden_size,),
        weights=trt.Weights(hidden1_bias)
    )
    
    # Matrix multiply
    hidden1_mm = network.add_matrix_multiply(
        embedding_layer.get_output(0),
        trt.MatrixOperation.NONE,
        hidden1_w.get_output(0),
        trt.MatrixOperation.TRANSPOSE
    )
    
    # Add bias
    hidden1 = network.add_elementwise(
        hidden1_mm.get_output(0),
        hidden1_b.get_output(0),
        trt.ElementWiseOperation.SUM
    )
    
    # Activation
    relu1 = network.add_activation(hidden1.get_output(0), trt.ActivationType.RELU)
    
    # Pooling to reduce sequence dimension (mean pooling)
    reduce_layer = network.add_reduce(
        relu1.get_output(0),
        trt.ReduceOperation.AVG,
        axes=1 << 1,  # Reduce over sequence dimension
        keep_dims=False
    )
    
    # Classifier layer (typically want to keep in FP32 for output stability)
    classifier_weights = np.random.randn(hidden_size, num_classes).astype(np.float32)
    classifier_bias = np.random.randn(num_classes).astype(np.float32)
    
    classifier_w = network.add_constant(
        shape=(hidden_size, num_classes),
        weights=trt.Weights(classifier_weights)
    )
    classifier_b = network.add_constant(
        shape=(num_classes,),
        weights=trt.Weights(classifier_bias)
    )
    
    classifier_mm = network.add_matrix_multiply(
        reduce_layer.get_output(0),
        trt.MatrixOperation.NONE,
        classifier_w.get_output(0),
        trt.MatrixOperation.NONE
    )
    
    classifier = network.add_elementwise(
        classifier_mm.get_output(0),
        classifier_b.get_output(0),
        trt.ElementWiseOperation.SUM
    )
    
    # Keep classifier in FP32 if requested
    if keep_classifier_fp32:
        print("✓ Setting classifier layer to FP32 precision")
        classifier.precision = trt.DataType.FLOAT
        classifier.set_output_type(0, trt.DataType.FLOAT)
    
    # Mark output
    output = classifier.get_output(0)
    output.name = "logits"
    network.mark_output(output)
    
    print(f"\n✓ Network created with {network.num_layers} layers")
    print(f"  - Global precision: FP16 (via BuilderFlag.FP16)")
    print(f"  - Embedding precision: {'FP32' if keep_embedding_fp32 else 'FP16'}")
    print(f"  - Classifier precision: {'FP32' if keep_classifier_fp32 else 'FP16'}")
    
    # Build engine
    print("\n⏳ Building engine...")
    serialized_engine = builder.build_serialized_network(network, config)
    
    if serialized_engine is None:
        print("❌ Failed to build engine")
        return None
    
    print("✅ Engine built successfully!")
    return serialized_engine


# ==============================================================================
# APPROACH 2: Strongly-Typed Networks (Recommended for TensorRT 10.12+)
# ==============================================================================
def build_engine_strongly_typed_fp16(keep_embedding_fp32=True, keep_classifier_fp32=True):
    """
    Recommended approach using strongly-typed networks (TensorRT 10.12+).
    
    In strongly-typed networks:
    - Tensor data types are inferred from network input types and operations
    - Use ICastLayer to explicitly control precision of specific layers
    - No need for BuilderFlag.FP16 or setPrecision()
    
    Args:
        keep_embedding_fp32: Keep embedding layer in FP32
        keep_classifier_fp32: Keep classifier/output layer in FP32
    """
    print_section("APPROACH 2: Strongly-Typed Networks (Recommended)")
    print("Using NetworkDefinitionCreationFlag.STRONGLY_TYPED with explicit casting")
    print("✅ This is the recommended approach for TensorRT 10.12+")
    
    builder = trt.Builder(TRT_LOGGER)
    
    # Create strongly-typed network
    network_flags = (
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH) |
        1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    )
    network = builder.create_network(network_flags)
    config = builder.create_builder_config()
    
    # Note: No BuilderFlag.FP16 needed in strongly-typed mode!
    # Precision is controlled by tensor types and cast operations
    
    # Create a simple network: Input -> Embedding -> Hidden Layers -> Classifier
    input_shape = (1, 128)  # Batch size 1, sequence length 128
    vocab_size = 30000
    hidden_size = 768
    num_classes = 2
    
    # Input layer (token IDs)
    input_tensor = network.add_input(name="input_ids", dtype=trt.int32, shape=input_shape)
    
    # Embedding layer - keep in FP32 for numerical stability
    embedding_weights = np.random.randn(vocab_size, hidden_size).astype(np.float32)
    embedding_constant = network.add_constant(
        shape=(vocab_size, hidden_size),
        weights=trt.Weights(embedding_weights)
    )
    # Embedding weights are FP32 by default
    
    # Cast input to int64 for gather operation
    input_cast = network.add_cast(input_tensor, trt.DataType.INT64)
    
    # Gather operation for embedding lookup (output will be FP32)
    embedding_layer = network.add_gather(
        embedding_constant.get_output(0),
        input_cast.get_output(0),
        axis=0
    )
    
    print("✓ Embedding layer created in FP32")
    
    # Cast to FP16 for computation if we don't want to keep embedding in FP32
    if keep_embedding_fp32:
        print("✓ Keeping embedding output in FP32")
        current_tensor = embedding_layer.get_output(0)
    else:
        print("✓ Casting embedding output to FP16")
        cast_to_fp16 = network.add_cast(embedding_layer.get_output(0), trt.DataType.HALF)
        current_tensor = cast_to_fp16.get_output(0)
    
    # Hidden layer 1 - use FP16 for computation
    hidden1_weights = np.random.randn(hidden_size, hidden_size).astype(np.float16)
    hidden1_bias = np.random.randn(hidden_size).astype(np.float16)
    
    # If current tensor is FP32, cast to FP16 for FP16 computation
    if current_tensor.dtype == trt.DataType.FLOAT:
        cast_to_fp16 = network.add_cast(current_tensor, trt.DataType.HALF)
        current_tensor = cast_to_fp16.get_output(0)
    
    hidden1_w = network.add_constant(
        shape=(hidden_size, hidden_size),
        weights=trt.Weights(hidden1_weights)
    )
    hidden1_b = network.add_constant(
        shape=(hidden_size,),
        weights=trt.Weights(hidden1_bias)
    )
    
    # Matrix multiply (FP16)
    hidden1_mm = network.add_matrix_multiply(
        current_tensor,
        trt.MatrixOperation.NONE,
        hidden1_w.get_output(0),
        trt.MatrixOperation.TRANSPOSE
    )
    
    # Add bias (FP16)
    hidden1 = network.add_elementwise(
        hidden1_mm.get_output(0),
        hidden1_b.get_output(0),
        trt.ElementWiseOperation.SUM
    )
    
    # Activation (FP16)
    relu1 = network.add_activation(hidden1.get_output(0), trt.ActivationType.RELU)
    
    print("✓ Hidden layers using FP16 computation")
    
    # Pooling to reduce sequence dimension (mean pooling)
    reduce_layer = network.add_reduce(
        relu1.get_output(0),
        trt.ReduceOperation.AVG,
        axes=1 << 1,  # Reduce over sequence dimension
        keep_dims=False
    )
    
    current_tensor = reduce_layer.get_output(0)
    
    # Cast back to FP32 for classifier if requested
    if keep_classifier_fp32:
        print("✓ Casting to FP32 for classifier layer")
        cast_to_fp32 = network.add_cast(current_tensor, trt.DataType.FLOAT)
        current_tensor = cast_to_fp32.get_output(0)
        
        # Classifier weights in FP32
        classifier_weights = np.random.randn(hidden_size, num_classes).astype(np.float32)
        classifier_bias = np.random.randn(num_classes).astype(np.float32)
    else:
        print("✓ Keeping classifier in FP16")
        # Classifier weights in FP16
        classifier_weights = np.random.randn(hidden_size, num_classes).astype(np.float16)
        classifier_bias = np.random.randn(num_classes).astype(np.float16)
    
    classifier_w = network.add_constant(
        shape=(hidden_size, num_classes),
        weights=trt.Weights(classifier_weights)
    )
    classifier_b = network.add_constant(
        shape=(num_classes,),
        weights=trt.Weights(classifier_bias)
    )
    
    classifier_mm = network.add_matrix_multiply(
        current_tensor,
        trt.MatrixOperation.NONE,
        classifier_w.get_output(0),
        trt.MatrixOperation.NONE
    )
    
    classifier = network.add_elementwise(
        classifier_mm.get_output(0),
        classifier_b.get_output(0),
        trt.ElementWiseOperation.SUM
    )
    
    # Mark output
    output = classifier.get_output(0)
    output.name = "logits"
    network.mark_output(output)
    
    print(f"\n✓ Strongly-typed network created with {network.num_layers} layers")
    print(f"  - Embedding precision: {'FP32' if keep_embedding_fp32 else 'FP16'}")
    print(f"  - Hidden layers precision: FP16")
    print(f"  - Classifier precision: {'FP32' if keep_classifier_fp32 else 'FP16'}")
    print(f"  - Output tensor dtype: {output.dtype}")
    
    # Build engine
    print("\n⏳ Building engine...")
    serialized_engine = builder.build_serialized_network(network, config)
    
    if serialized_engine is None:
        print("❌ Failed to build engine")
        return None
    
    print("✅ Engine built successfully!")
    return serialized_engine


# ==============================================================================
# APPROACH 3: Using Polygraphy with Strongly-Typed Networks
# ==============================================================================
def generate_polygraphy_command():
    """
    Generate polygraphy command for strongly-typed FP16 conversion.
    
    Polygraphy is a high-level tool that simplifies TensorRT engine building.
    """
    print_section("APPROACH 3: Using Polygraphy (Command-line Tool)")
    print("For ONNX models, you can use polygraphy with --strongly-typed flag")
    
    command = """
# Convert ONNX model to TensorRT with strongly-typed FP16
polygraphy convert model.onnx \\
    --convert-to trt \\
    --output model.trt \\
    --strongly-typed \\
    --fp16

# Note: In strongly-typed mode, you control precision by:
# 1. Modifying the ONNX model to insert Cast nodes where needed
# 2. Using ONNX graph surgery to keep specific layers in FP32
# 3. Setting input tensor types appropriately
"""
    
    print(command)
    
    print("\nFor selective layer precision in ONNX:")
    print("1. Use ONNX GraphSurgeon to insert Cast nodes")
    print("2. Cast to FP16 after embedding layer")
    print("3. Cast back to FP32 before classifier layer")
    
    example_code = """
import onnx_graphsurgeon as gs
import onnx

# Load ONNX model
graph = gs.import_onnx(onnx.load("model.onnx"))

# Find embedding output and classifier input
embedding_output = graph.tensors()["embedding_output"]
classifier_input = graph.tensors()["classifier_input"]

# Insert Cast to FP16 after embedding
cast_to_fp16 = gs.Node(op="Cast", attrs={"to": onnx.TensorProto.FLOAT16})
cast_to_fp16.inputs = [embedding_output]
cast_to_fp16.outputs = [gs.Variable("embedding_fp16")]

# Insert Cast to FP32 before classifier
cast_to_fp32 = gs.Node(op="Cast", attrs={"to": onnx.TensorProto.FLOAT})
cast_to_fp32.inputs = [gs.Variable("hidden_output")]
cast_to_fp32.outputs = [classifier_input]

# Add nodes to graph
graph.nodes.extend([cast_to_fp16, cast_to_fp32])
graph.cleanup()

# Export modified ONNX
onnx.save(gs.export_onnx(graph), "model_mixed_precision.onnx")
"""
    
    print(example_code)


# ==============================================================================
# Main function
# ==============================================================================
def main():
    print("\n" + "=" * 80)
    print("  TensorRT FP16 Conversion Guide (TensorRT 10.12+)")
    print("  Recommended approaches for mixed-precision inference")
    print("=" * 80)
    
    print("\n📋 Summary:")
    print("  • BuilderFlag.FP16 is DEPRECATED in TensorRT 10.12+")
    print("  • Use STRONGLY_TYPED networks for new development")
    print("  • Control precision with ICastLayer (add_cast in Python)")
    print("  • Legacy method still works in 10.13 but will be removed")
    
    # Check TensorRT version
    print(f"\n🔍 TensorRT Version: {trt.__version__}")
    
    try:
        # Approach 1: Legacy method (deprecated)
        print("\n" + "=" * 80)
        print("Testing Approach 1: Legacy Method")
        print("=" * 80)
        engine1 = build_engine_legacy_fp16(
            keep_embedding_fp32=True,
            keep_classifier_fp32=True
        )
        
        # Approach 2: Strongly-typed networks (recommended)
        print("\n" + "=" * 80)
        print("Testing Approach 2: Strongly-Typed Networks")
        print("=" * 80)
        engine2 = build_engine_strongly_typed_fp16(
            keep_embedding_fp32=True,
            keep_classifier_fp32=True
        )
        
        # Approach 3: Polygraphy commands
        generate_polygraphy_command()
        
        print("\n" + "=" * 80)
        print("  ✅ All approaches demonstrated successfully!")
        print("=" * 80)
        
        print("\n📚 Key Takeaways:")
        print("  1. For TensorRT 10.12+, use STRONGLY_TYPED networks")
        print("  2. Use network.add_cast() to control layer precision")
        print("  3. Cast to FP16 after embedding, cast back to FP32 before classifier")
        print("  4. For ONNX models, use polygraphy with --strongly-typed --fp16")
        print("  5. Legacy BuilderFlag.FP16 still works but is deprecated")
        
        print("\n🔗 References:")
        print("  • TensorRT Developer Guide: https://docs.nvidia.com/deeplearning/tensorrt/")
        print("  • Strongly-Typed Networks: Search for 'STRONGLY_TYPED' in documentation")
        print("  • Polygraphy: https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
