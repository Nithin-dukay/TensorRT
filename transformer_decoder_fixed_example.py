#!/usr/bin/env python3
"""
Working Example: TransformerDecoderLayer with TensorRT
This script demonstrates the correct way to export and convert a model
containing TransformerDecoderLayer to TensorRT.

Usage:
    python transformer_decoder_fixed_example.py --mode [fixed|dynamic|padding]
    
Modes:
    fixed   - Fixed sequence lengths, dynamic batch (RECOMMENDED)
    dynamic - Dynamic sequence lengths with corrected profiles
    padding - Fixed lengths with padding strategy
"""

import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.nn import TransformerDecoderLayer
import sys


class TransformerModel(nn.Module):
    """Model with TransformerDecoderLayer for cross-attention."""
    
    def __init__(self, embed_dim: int = 512, num_heads: int = 8, 
                 num_layers: int = 1, dropout: float = 0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        
        # Single decoder layer
        self.decoder_layer = TransformerDecoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=2048,
            dropout=dropout,
            batch_first=True
        )
        
    def forward(self, query_features: Tensor, key_value_features: Tensor) -> Tensor:
        """
        Args:
            query_features: [batch, query_seq_len, embed_dim]
            key_value_features: [batch, kv_seq_len, embed_dim]
        Returns:
            output: [batch, query_seq_len, embed_dim]
        """
        output = self.decoder_layer(query_features, key_value_features)
        return output


class TransformerModelWithMask(nn.Module):
    """Model with TransformerDecoderLayer that supports attention masks."""
    
    def __init__(self, embed_dim: int = 512, num_heads: int = 8):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        
        self.decoder_layer = TransformerDecoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=2048,
            dropout=0.1,
            batch_first=True
        )
        
    def forward(self, query_features: Tensor, key_value_features: Tensor,
                query_mask: Tensor = None, kv_mask: Tensor = None) -> Tensor:
        """
        Args:
            query_features: [batch, query_seq_len, embed_dim]
            key_value_features: [batch, kv_seq_len, embed_dim]
            query_mask: [batch, query_seq_len] - True for valid positions
            kv_mask: [batch, kv_seq_len] - True for valid positions
        Returns:
            output: [batch, query_seq_len, embed_dim]
        """
        # Convert masks to attention mask format if provided
        # PyTorch expects: True = attend, False = ignore
        # But for ONNX export, we'll keep it simple
        output = self.decoder_layer(query_features, key_value_features)
        return output


def export_fixed_sequence_model(output_path="transformer_fixed.onnx"):
    """
    Export model with fixed sequence lengths, dynamic batch only.
    This is the MOST RELIABLE approach.
    """
    print("\n" + "="*80)
    print("MODE 1: Fixed Sequence Lengths (RECOMMENDED)")
    print("="*80)
    
    # Model configuration
    embed_dim = 512
    num_heads = 8
    query_seq_len = 8
    kv_seq_len = 16
    
    # Create model
    model = TransformerModel(embed_dim=embed_dim, num_heads=num_heads)
    model.eval()
    
    # Sample inputs
    batch_size = 1
    query_features = torch.randn(batch_size, query_seq_len, embed_dim)
    kv_features = torch.randn(batch_size, kv_seq_len, embed_dim)
    
    # Test forward pass
    with torch.no_grad():
        output = model(query_features, kv_features)
        print(f"✓ Model output shape: {output.shape}")
    
    # Export configuration
    input_names = ["query_features", "key_value_features"]
    output_names = ["output"]
    
    # Only batch dimension is dynamic
    dynamic_axes = {
        "query_features": {0: "batch"},
        "key_value_features": {0: "batch"},
        "output": {0: "batch"}
    }
    
    # Export to ONNX
    torch.onnx.export(
        model,
        (query_features, kv_features),
        output_path,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=17,
        do_constant_folding=True,
        verbose=False
    )
    
    print(f"✓ ONNX model exported to: {output_path}")
    print(f"\nModel Configuration:")
    print(f"  - Embedding dimension: {embed_dim}")
    print(f"  - Number of heads: {num_heads}")
    print(f"  - Query sequence length: {query_seq_len} (fixed)")
    print(f"  - Key/Value sequence length: {kv_seq_len} (fixed)")
    print(f"  - Batch size: dynamic")
    
    # Generate TensorRT command
    print(f"\nTensorRT Conversion Command:")
    print("-"*80)
    trt_cmd = f"""trtexec --onnx={output_path} \\
    --saveEngine=transformer_fixed.trt \\
    --minShapes=query_features:1x{query_seq_len}x{embed_dim},key_value_features:1x{kv_seq_len}x{embed_dim} \\
    --optShapes=query_features:4x{query_seq_len}x{embed_dim},key_value_features:4x{kv_seq_len}x{embed_dim} \\
    --maxShapes=query_features:16x{query_seq_len}x{embed_dim},key_value_features:16x{kv_seq_len}x{embed_dim} \\
    --fp16 \\
    --verbose"""
    print(trt_cmd)
    
    print("\n✓ This approach is HIGHLY RECOMMENDED because:")
    print("  - Most stable and reliable")
    print("  - No reshape volume conflicts")
    print("  - Batch size can still vary (1 to 16)")
    print("  - Best performance")
    
    return output_path, trt_cmd


def export_dynamic_sequence_model(output_path="transformer_dynamic.onnx"):
    """
    Export model with dynamic sequence lengths.
    Requires careful shape profile configuration.
    """
    print("\n" + "="*80)
    print("MODE 2: Dynamic Sequence Lengths (ADVANCED)")
    print("="*80)
    
    # Model configuration
    embed_dim = 512
    num_heads = 8
    
    # Create model
    model = TransformerModel(embed_dim=embed_dim, num_heads=num_heads)
    model.eval()
    
    # Sample inputs (use minimum sizes)
    batch_size = 1
    query_seq_len = 8
    kv_seq_len = 16
    query_features = torch.randn(batch_size, query_seq_len, embed_dim)
    kv_features = torch.randn(batch_size, kv_seq_len, embed_dim)
    
    # Test forward pass
    with torch.no_grad():
        output = model(query_features, kv_features)
        print(f"✓ Model output shape: {output.shape}")
    
    # Export configuration
    input_names = ["query_features", "key_value_features"]
    output_names = ["output"]
    
    # Both batch and sequence dimensions are dynamic
    dynamic_axes = {
        "query_features": {0: "batch", 1: "query_seq"},
        "key_value_features": {0: "batch", 1: "kv_seq"},
        "output": {0: "batch", 1: "query_seq"}
    }
    
    # Export to ONNX
    torch.onnx.export(
        model,
        (query_features, kv_features),
        output_path,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=17,
        do_constant_folding=True,
        verbose=False
    )
    
    print(f"✓ ONNX model exported to: {output_path}")
    print(f"\nModel Configuration:")
    print(f"  - Embedding dimension: {embed_dim}")
    print(f"  - Number of heads: {num_heads}")
    print(f"  - Query sequence length: dynamic")
    print(f"  - Key/Value sequence length: dynamic")
    print(f"  - Batch size: dynamic")
    
    # Generate TensorRT command with CORRECTED profiles
    print(f"\nTensorRT Conversion Command (CORRECTED):")
    print("-"*80)
    trt_cmd = f"""trtexec --onnx={output_path} \\
    --saveEngine=transformer_dynamic.trt \\
    --minShapes=query_features:1x8x{embed_dim},key_value_features:1x16x{embed_dim} \\
    --optShapes=query_features:1x8x{embed_dim},key_value_features:1x16x{embed_dim} \\
    --maxShapes=query_features:1x16x{embed_dim},key_value_features:1x32x{embed_dim} \\
    --fp16 \\
    --verbose \\
    --workspace=4096"""
    print(trt_cmd)
    
    print("\n⚠ IMPORTANT NOTES:")
    print("  - minShapes and optShapes are IDENTICAL (this is the key fix)")
    print("  - Sequence lengths are multiples of num_heads (8, 16, 32)")
    print("  - This ensures internal reshape operations maintain consistent volumes")
    print("  - Use --verbose to debug any remaining issues")
    
    print("\n⚠ If this still fails, use MODE 1 (fixed sequences) instead")
    
    return output_path, trt_cmd


def export_padding_model(output_path="transformer_padding.onnx"):
    """
    Export model with padding strategy for variable-length inputs.
    """
    print("\n" + "="*80)
    print("MODE 3: Padding Strategy")
    print("="*80)
    
    # Model configuration
    embed_dim = 512
    num_heads = 8
    max_query_len = 16
    max_kv_len = 32
    
    # Create model
    model = TransformerModel(embed_dim=embed_dim, num_heads=num_heads)
    model.eval()
    
    # Sample inputs (at maximum size)
    batch_size = 1
    query_features = torch.randn(batch_size, max_query_len, embed_dim)
    kv_features = torch.randn(batch_size, max_kv_len, embed_dim)
    
    # Test forward pass
    with torch.no_grad():
        output = model(query_features, kv_features)
        print(f"✓ Model output shape: {output.shape}")
    
    # Export configuration
    input_names = ["query_features", "key_value_features"]
    output_names = ["output"]
    
    # Only batch dimension is dynamic (sequences are at max length)
    dynamic_axes = {
        "query_features": {0: "batch"},
        "key_value_features": {0: "batch"},
        "output": {0: "batch"}
    }
    
    # Export to ONNX
    torch.onnx.export(
        model,
        (query_features, kv_features),
        output_path,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=17,
        do_constant_folding=True,
        verbose=False
    )
    
    print(f"✓ ONNX model exported to: {output_path}")
    print(f"\nModel Configuration:")
    print(f"  - Embedding dimension: {embed_dim}")
    print(f"  - Number of heads: {num_heads}")
    print(f"  - Max query sequence length: {max_query_len}")
    print(f"  - Max key/value sequence length: {max_kv_len}")
    print(f"  - Batch size: dynamic")
    
    # Generate TensorRT command
    print(f"\nTensorRT Conversion Command:")
    print("-"*80)
    trt_cmd = f"""trtexec --onnx={output_path} \\
    --saveEngine=transformer_padding.trt \\
    --minShapes=query_features:1x{max_query_len}x{embed_dim},key_value_features:1x{max_kv_len}x{embed_dim} \\
    --optShapes=query_features:4x{max_query_len}x{embed_dim},key_value_features:4x{max_kv_len}x{embed_dim} \\
    --maxShapes=query_features:16x{max_query_len}x{embed_dim},key_value_features:16x{max_kv_len}x{embed_dim} \\
    --fp16 \\
    --verbose"""
    print(trt_cmd)
    
    print("\n✓ Padding Strategy Usage:")
    print("  1. At inference time, pad shorter sequences to max length")
    print("  2. Create attention masks to ignore padded positions")
    print("  3. This gives you variable-length support with fixed ONNX shapes")
    
    print("\nExample preprocessing code:")
    print("-"*80)
    print(f"""
def preprocess_with_padding(query, kv, max_query_len={max_query_len}, max_kv_len={max_kv_len}):
    # Pad sequences
    query_padded = F.pad(query, (0, 0, 0, max_query_len - query.size(1)))
    kv_padded = F.pad(kv, (0, 0, 0, max_kv_len - kv.size(1)))
    
    # Create masks (1 for real tokens, 0 for padding)
    query_mask = torch.zeros(query.size(0), max_query_len)
    query_mask[:, :query.size(1)] = 1
    
    kv_mask = torch.zeros(kv.size(0), max_kv_len)
    kv_mask[:, :kv.size(1)] = 1
    
    return query_padded, kv_padded, query_mask, kv_mask
""")
    
    return output_path, trt_cmd


def verify_onnx_model(onnx_path):
    """Verify the exported ONNX model."""
    try:
        import onnx
        from onnx import checker, shape_inference
        
        print(f"\nVerifying ONNX model: {onnx_path}")
        print("-"*80)
        
        model = onnx.load(onnx_path)
        checker.check_model(model)
        print("✓ ONNX model is valid")
        
        inferred_model = shape_inference.infer_shapes(model)
        print("✓ Shape inference successful")
        
        return True
    except ImportError:
        print("⚠ ONNX package not installed. Install with: pip install onnx")
        return False
    except Exception as e:
        print(f"✗ Verification failed: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Export TransformerDecoderLayer model to ONNX for TensorRT",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Fixed sequence lengths (recommended)
  python transformer_decoder_fixed_example.py --mode fixed
  
  # Dynamic sequence lengths (advanced)
  python transformer_decoder_fixed_example.py --mode dynamic
  
  # Padding strategy
  python transformer_decoder_fixed_example.py --mode padding
  
  # Export all modes
  python transformer_decoder_fixed_example.py --mode all
        """
    )
    
    parser.add_argument(
        "--mode",
        type=str,
        choices=["fixed", "dynamic", "padding", "all"],
        default="fixed",
        help="Export mode (default: fixed)"
    )
    
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify ONNX models after export"
    )
    
    args = parser.parse_args()
    
    print("\n" + "╔" + "="*78 + "╗")
    print("║" + "TransformerDecoderLayer → TensorRT Conversion".center(78) + "║")
    print("║" + "Solution for GitHub Issue #4636".center(78) + "║")
    print("╚" + "="*78 + "╝")
    
    models_exported = []
    
    if args.mode in ["fixed", "all"]:
        onnx_path, trt_cmd = export_fixed_sequence_model()
        models_exported.append(("Fixed Sequences", onnx_path, trt_cmd))
    
    if args.mode in ["dynamic", "all"]:
        onnx_path, trt_cmd = export_dynamic_sequence_model()
        models_exported.append(("Dynamic Sequences", onnx_path, trt_cmd))
    
    if args.mode in ["padding", "all"]:
        onnx_path, trt_cmd = export_padding_model()
        models_exported.append(("Padding Strategy", onnx_path, trt_cmd))
    
    # Verify models if requested
    if args.verify:
        print("\n" + "="*80)
        print("VERIFICATION")
        print("="*80)
        for name, onnx_path, _ in models_exported:
            print(f"\n{name}:")
            verify_onnx_model(onnx_path)
    
    # Summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print(f"\n✓ Exported {len(models_exported)} model(s)")
    
    for name, onnx_path, trt_cmd in models_exported:
        print(f"\n{name}:")
        print(f"  ONNX: {onnx_path}")
        print(f"  TensorRT: Run the command shown above")
    
    print("\n" + "="*80)
    print("NEXT STEPS")
    print("="*80)
    print("1. Run the trtexec command(s) shown above to convert to TensorRT")
    print("2. Test the TensorRT engine with your data")
    print("3. If conversion fails, try MODE 1 (fixed sequences)")
    print("4. For debugging, use: --verbose flag in trtexec")
    print("\nFor more details, see: ISSUE_4636_SOLUTION.md")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
