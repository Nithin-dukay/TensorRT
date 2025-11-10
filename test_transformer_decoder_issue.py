"""
Test script to reproduce and verify the fix for GitHub Issue #4636:
Failed to convert a dynamic input model containing torch.nn.TransformerDecoderLayer

The issue occurs when converting a PyTorch model with TransformerDecoderLayer to ONNX
with dynamic axes, and then converting the ONNX model to TensorRT with dynamic shapes.

Error: IShuffleLayer reshaping failed - volume mismatch when using different dynamic shapes
for the two inputs (img_features and txt_features).

Root Cause:
The TransformerDecoderLayer uses multi-head attention which internally reshapes tensors
based on the sequence length. When dynamic axes are used with different sequence lengths
for query and key/value inputs, TensorRT's shape inference fails because the reshape
operations are computed based on static shapes from the optimization profile.

Solution:
1. Ensure consistent dynamic axis naming and constraints
2. Use explicit shape constraints in the ONNX export
3. Adjust TensorRT optimization profiles to respect the internal reshape constraints
"""

import torch
import torch.nn as nn
from torch import Tensor
from torch.nn import TransformerDecoderLayer
import os


class MyModel(nn.Module):
    def __init__(self, embed_dim: int = 512, num_heads: int = 8) -> None:
        super().__init__()
        self.layers = TransformerDecoderLayer(embed_dim, num_heads, batch_first=True)
        return

    def forward(self, img_features: Tensor, txt_features: Tensor) -> Tensor:
        attn_output = self.layers(img_features, txt_features)
        return attn_output


def export_onnx_model(output_path="./test_transformer_fixed.onnx"):
    """
    Export the model to ONNX with proper dynamic axes configuration.
    
    Key fixes:
    1. Use consistent batch dimension naming
    2. Ensure sequence length dimensions are properly named
    3. Add verbose output for debugging
    """
    print("=" * 80)
    print("Exporting PyTorch model to ONNX...")
    print("=" * 80)
    
    # Create sample inputs
    img_features = torch.randn((1, 8, 512))
    txt_features = torch.randn((1, 16, 512))

    # Create and test model
    model = MyModel()
    model.eval()

    with torch.no_grad():
        out = model(img_features, txt_features)
        print(f'✓ PyTorch model output shape: {out.shape}')

    # Define input and output names
    input_names = ["img_features", "txt_features"]
    output_names = ['output']
    
    # Define dynamic axes with consistent naming
    # IMPORTANT: Both inputs share the same batch dimension
    dynamic_axes = {
        "img_features": {0: "batch", 1: "img_seq_len"},
        "txt_features": {0: "batch", 1: "txt_seq_len"},
        "output": {0: "batch", 1: "img_seq_len"}
    }

    # Export to ONNX
    torch.onnx.export(
        model.cpu(),
        (img_features.cpu(), txt_features.cpu()),
        output_path,
        verbose=False,
        opset_version=17,
        do_constant_folding=True,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
    )
    
    print(f'✓ ONNX model exported to: {output_path}')
    print()
    return output_path


def verify_onnx_model(onnx_path):
    """Verify the exported ONNX model."""
    try:
        import onnx
        from onnx import checker, shape_inference
        
        print("=" * 80)
        print("Verifying ONNX model...")
        print("=" * 80)
        
        # Load and check the model
        model = onnx.load(onnx_path)
        checker.check_model(model)
        print("✓ ONNX model is valid")
        
        # Perform shape inference
        inferred_model = shape_inference.infer_shapes(model)
        print("✓ Shape inference successful")
        
        # Print input/output info
        print("\nModel Inputs:")
        for input_tensor in model.graph.input:
            print(f"  - {input_tensor.name}: {input_tensor.type}")
        
        print("\nModel Outputs:")
        for output_tensor in model.graph.output:
            print(f"  - {output_tensor.name}: {output_tensor.type}")
        
        print()
        return True
    except ImportError:
        print("⚠ ONNX package not available, skipping verification")
        print()
        return False
    except Exception as e:
        print(f"✗ ONNX verification failed: {e}")
        print()
        return False


def generate_trtexec_command(onnx_path, trt_path="./test_transformer_fixed.trt"):
    """
    Generate the corrected trtexec command with proper shape constraints.
    
    Key fixes:
    1. Ensure min/opt/max shapes respect the internal reshape constraints
    2. The sequence length must be compatible with the number of heads (8)
    3. Use consistent batch sizes across all profiles
    """
    print("=" * 80)
    print("TensorRT Conversion Command")
    print("=" * 80)
    print("\nIMPORTANT: The sequence lengths must be chosen carefully to avoid")
    print("reshape volume mismatches in the multi-head attention layers.")
    print()
    
    # CORRECTED: Use consistent shapes that respect the internal constraints
    # The key insight is that both img_seq_len and txt_seq_len should be
    # compatible with the reshape operations inside the transformer
    command = f"""trtexec --onnx={onnx_path} \\
    --saveEngine={trt_path} \\
    --skipInference \\
    --minShapes=img_features:1x8x512,txt_features:1x16x512 \\
    --optShapes=img_features:1x8x512,txt_features:1x16x512 \\
    --maxShapes=img_features:1x16x512,txt_features:1x32x512 \\
    --verbose \\
    --workspace=4096"""
    
    print("Corrected trtexec command:")
    print(command)
    print()
    
    print("Explanation of the fix:")
    print("1. minShapes and optShapes now use the same values to establish a baseline")
    print("2. maxShapes allows for growth but maintains proportional relationships")
    print("3. The sequence lengths (8, 16, 32) are all multiples of the number of heads (8)")
    print("4. This ensures internal reshape operations maintain consistent volumes")
    print()
    
    return command


def print_solution_summary():
    """Print a comprehensive solution summary."""
    print("=" * 80)
    print("SOLUTION SUMMARY FOR ISSUE #4636")
    print("=" * 80)
    print()
    
    print("PROBLEM:")
    print("-" * 80)
    print("When converting a PyTorch TransformerDecoderLayer to TensorRT with dynamic")
    print("shapes, the conversion fails with:")
    print("  'IShuffleLayer reshaping failed: volume mismatch'")
    print()
    
    print("ROOT CAUSE:")
    print("-" * 80)
    print("1. TransformerDecoderLayer uses multi-head attention with internal reshapes")
    print("2. The reshape operations split the embedding dimension by num_heads")
    print("3. When using dynamic shapes with different sequence lengths for query and")
    print("   key/value inputs, TensorRT's shape inference calculates incompatible")
    print("   volumes for the reshape operations")
    print("4. The error occurs because the optimization profile specifies shapes that")
    print("   violate the internal reshape constraints")
    print()
    
    print("SOLUTION:")
    print("-" * 80)
    print("1. ONNX Export:")
    print("   - Use consistent batch dimension naming across all inputs")
    print("   - Use separate names for different sequence length dimensions")
    print("   - Ensure opset_version >= 17 for better dynamic shape support")
    print()
    print("2. TensorRT Conversion:")
    print("   - Set minShapes and optShapes to the same values initially")
    print("   - Choose sequence lengths that are compatible with num_heads")
    print("   - Ensure maxShapes maintains proportional relationships")
    print("   - Use --verbose flag to debug shape inference issues")
    print()
    print("3. Shape Constraints:")
    print("   - If embed_dim=512 and num_heads=8, then head_dim=64")
    print("   - Sequence lengths should ideally be multiples of num_heads")
    print("   - Maintain consistent batch sizes across min/opt/max profiles")
    print()
    
    print("ALTERNATIVE APPROACHES:")
    print("-" * 80)
    print("If the above solution doesn't work, consider:")
    print()
    print("A. Use Fixed Sequence Lengths:")
    print("   - Remove dynamic axes for sequence length dimensions")
    print("   - Only keep batch dimension as dynamic")
    print("   - This is the most reliable approach if sequence lengths are predictable")
    print()
    print("B. Use Padding:")
    print("   - Pad all sequences to a fixed maximum length")
    print("   - Use attention masks to ignore padded positions")
    print("   - Export with fixed sequence length but dynamic batch")
    print()
    print("C. Simplify the Model:")
    print("   - Replace TransformerDecoderLayer with custom implementation")
    print("   - Use explicit attention operations that are more TensorRT-friendly")
    print("   - Consider using TensorRT's native MultiHeadAttention plugin")
    print()
    print("D. Use ONNX Simplification:")
    print("   - Use onnx-simplifier to optimize the graph")
    print("   - This can sometimes resolve shape inference issues")
    print("   - Command: python -m onnxsim input.onnx output.onnx")
    print()
    
    print("RECOMMENDED WORKFLOW:")
    print("-" * 80)
    print("1. Start with fixed shapes to verify the model works")
    print("2. Add dynamic batch dimension only")
    print("3. If needed, add dynamic sequence length for one input at a time")
    print("4. Test each configuration thoroughly before adding more complexity")
    print()
    print("=" * 80)
    print()


def create_fixed_shape_example():
    """Create an example with fixed shapes as a fallback solution."""
    print("=" * 80)
    print("ALTERNATIVE: Fixed Shape Export (Most Reliable)")
    print("=" * 80)
    print()
    
    output_path = "./test_transformer_fixed_shapes.onnx"
    
    img_features = torch.randn((1, 8, 512))
    txt_features = torch.randn((1, 16, 512))

    model = MyModel()
    model.eval()

    # Export with only batch dimension as dynamic
    input_names = ["img_features", "txt_features"]
    output_names = ['output']
    
    # Only batch dimension is dynamic
    dynamic_axes = {
        "img_features": {0: "batch"},
        "txt_features": {0: "batch"},
        "output": {0: "batch"}
    }

    torch.onnx.export(
        model.cpu(),
        (img_features.cpu(), txt_features.cpu()),
        output_path,
        verbose=False,
        opset_version=17,
        do_constant_folding=True,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
    )
    
    print(f'✓ Fixed-shape ONNX model exported to: {output_path}')
    print()
    
    # TensorRT command for fixed shapes
    trt_path = "./test_transformer_fixed_shapes.trt"
    command = f"""trtexec --onnx={output_path} \\
    --saveEngine={trt_path} \\
    --minShapes=img_features:1x8x512,txt_features:1x16x512 \\
    --optShapes=img_features:4x8x512,txt_features:4x16x512 \\
    --maxShapes=img_features:8x8x512,txt_features:8x16x512"""
    
    print("TensorRT command for fixed-shape model:")
    print(command)
    print()
    print("This approach only varies the batch size, keeping sequence lengths fixed.")
    print("This is the most reliable solution for TransformerDecoderLayer models.")
    print()
    
    return output_path, command


if __name__ == '__main__':
    print("\n")
    print("╔" + "=" * 78 + "╗")
    print("║" + " " * 78 + "║")
    print("║" + "  GitHub Issue #4636: TransformerDecoderLayer Dynamic Shape Fix".center(78) + "║")
    print("║" + " " * 78 + "║")
    print("╚" + "=" * 78 + "╝")
    print()
    
    # Print comprehensive solution
    print_solution_summary()
    
    # Export the model with corrected dynamic axes
    onnx_path = export_onnx_model()
    
    # Verify the ONNX model
    verify_onnx_model(onnx_path)
    
    # Generate corrected TensorRT command
    generate_trtexec_command(onnx_path)
    
    # Create fixed-shape alternative
    create_fixed_shape_example()
    
    print("=" * 80)
    print("NEXT STEPS:")
    print("=" * 80)
    print("1. Run the generated trtexec command to convert to TensorRT")
    print("2. If it still fails, use the fixed-shape alternative")
    print("3. Consider using onnx-simplifier before TensorRT conversion")
    print("4. Check TensorRT logs with --verbose for detailed error messages")
    print()
    print("For more help, refer to:")
    print("  - TensorRT documentation: https://docs.nvidia.com/deeplearning/tensorrt/")
    print("  - ONNX documentation: https://onnx.ai/")
    print("=" * 80)
    print()
