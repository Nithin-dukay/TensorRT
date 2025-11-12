#!/usr/bin/env python3
"""
Generic ONNX Converter for transformer models
Handles standard HuggingFace models
"""

import argparse
import logging
import sys
from pathlib import Path

import torch
from transformers import AutoModel, AutoConfig

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def export_generic_to_onnx(model_path: str, output_path: str, opset_version: int = 17):
    """Export generic transformer model to ONNX format."""
    
    logger.info(f"Loading model from {model_path}")
    
    try:
        config = AutoConfig.from_pretrained(model_path)
        model = AutoModel.from_pretrained(model_path)
        model.eval()
        
        # Create dummy inputs based on config
        batch_size = 1
        seq_length = 128
        
        # Determine vocab size
        vocab_size = getattr(config, 'vocab_size', 50000)
        
        dummy_input = torch.randint(0, vocab_size, (batch_size, seq_length))
        
        logger.info(f"Exporting model to ONNX (opset {opset_version})...")
        logger.info(f"Input shape: {dummy_input.shape}")
        
        # Export to ONNX
        torch.onnx.export(
            model,
            dummy_input,
            output_path,
            input_names=['input_ids'],
            output_names=['last_hidden_state'],
            dynamic_axes={
                'input_ids': {0: 'batch', 1: 'sequence'},
                'last_hidden_state': {0: 'batch', 1: 'sequence'}
            },
            opset_version=opset_version,
            do_constant_folding=True,
            export_params=True
        )
        
        logger.info(f"✓ Model exported successfully to {output_path}")
        
        # Verify ONNX model
        import onnx
        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)
        logger.info("✓ ONNX model validation passed")
        
    except Exception as e:
        logger.error(f"Export failed: {str(e)}")
        raise


def main():
    parser = argparse.ArgumentParser(description='Export generic model to ONNX')
    parser.add_argument('--model', required=True, help='Model name or path')
    parser.add_argument('--model-dir', required=True, help='Local model directory')
    parser.add_argument('--output', required=True, help='Output ONNX file path')
    parser.add_argument('--opset', type=int, default=17, help='ONNX opset version')
    parser.add_argument('--revision', help='Model revision')
    
    args = parser.parse_args()
    
    try:
        export_generic_to_onnx(args.model_dir, args.output, args.opset)
    except Exception as e:
        logger.error(f"Export failed: {str(e)}")
        sys.exit(1)


if __name__ == '__main__':
    main()
