#!/usr/bin/env python3
"""
ONNX Converter for Whisper models
Handles encoder-decoder architecture and audio preprocessing
"""

import argparse
import logging
import sys
from pathlib import Path

import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def export_whisper_to_onnx(model_path: str, output_path: str, opset_version: int = 17):
    """Export Whisper model to ONNX format."""
    
    logger.info(f"Loading Whisper model from {model_path}")
    model = WhisperForConditionalGeneration.from_pretrained(model_path)
    model.eval()
    
    processor = WhisperProcessor.from_pretrained(model_path)
    
    # Create dummy inputs
    batch_size = 1
    n_mels = 80
    seq_length = 3000  # 30 seconds of audio
    
    input_features = torch.randn(batch_size, n_mels, seq_length)
    decoder_input_ids = torch.tensor([[processor.tokenizer.bos_token_id]])
    
    logger.info("Exporting encoder...")
    encoder_output_path = str(Path(output_path).parent / f"{Path(output_path).stem}_encoder.onnx")
    
    # Export encoder
    torch.onnx.export(
        model.model.encoder,
        input_features,
        encoder_output_path,
        input_names=['input_features'],
        output_names=['last_hidden_state'],
        dynamic_axes={
            'input_features': {0: 'batch', 2: 'time'},
            'last_hidden_state': {0: 'batch'}
        },
        opset_version=opset_version,
        do_constant_folding=True
    )
    
    logger.info(f"✓ Encoder exported to {encoder_output_path}")
    
    # For decoder, we need encoder outputs
    with torch.no_grad():
        encoder_outputs = model.model.encoder(input_features)
    
    logger.info("Exporting decoder...")
    decoder_output_path = str(Path(output_path).parent / f"{Path(output_path).stem}_decoder.onnx")
    
    # Export decoder
    torch.onnx.export(
        model.model.decoder,
        (decoder_input_ids, encoder_outputs.last_hidden_state),
        decoder_output_path,
        input_names=['decoder_input_ids', 'encoder_hidden_states'],
        output_names=['logits'],
        dynamic_axes={
            'decoder_input_ids': {0: 'batch', 1: 'sequence'},
            'encoder_hidden_states': {0: 'batch'},
            'logits': {0: 'batch', 1: 'sequence'}
        },
        opset_version=opset_version,
        do_constant_folding=True
    )
    
    logger.info(f"✓ Decoder exported to {decoder_output_path}")
    logger.info(f"✓ Whisper model exported successfully")
    logger.info(f"  Note: Encoder and decoder are separate ONNX files")
    
    return encoder_output_path, decoder_output_path


def main():
    parser = argparse.ArgumentParser(description='Export Whisper model to ONNX')
    parser.add_argument('--model', required=True, help='Model name or path')
    parser.add_argument('--model-dir', required=True, help='Local model directory')
    parser.add_argument('--output', required=True, help='Output ONNX file path')
    parser.add_argument('--opset', type=int, default=17, help='ONNX opset version')
    parser.add_argument('--revision', help='Model revision')
    
    args = parser.parse_args()
    
    try:
        export_whisper_to_onnx(args.model_dir, args.output, args.opset)
    except Exception as e:
        logger.error(f"Export failed: {str(e)}")
        sys.exit(1)


if __name__ == '__main__':
    main()
