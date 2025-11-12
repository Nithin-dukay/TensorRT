#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""
ONNX Exporter

Handles model export to ONNX format from various frameworks.
"""

import logging
import os
from pathlib import Path
from typing import Dict, Optional, Any, List
import subprocess

logger = logging.getLogger(__name__)


class ONNXExporter:
    """Exports models to ONNX format."""
    
    def __init__(self, output_dir: str, verbose: bool = False):
        """
        Initialize the ONNX exporter.
        
        Args:
            output_dir: Directory to save ONNX models
            verbose: Enable verbose logging
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.verbose = verbose
    
    def export_from_huggingface(
        self,
        model_id: str,
        model_config: Dict[str, Any],
        revision: Optional[str] = None
    ) -> str:
        """
        Export a HuggingFace model to ONNX.
        
        Args:
            model_id: HuggingFace model identifier
            model_config: Model configuration from profile
            revision: Model revision/commit hash
        
        Returns:
            Path to the exported ONNX model
        """
        logger.info(f"Exporting HuggingFace model '{model_id}' to ONNX...")
        
        framework = model_config.get('framework', 'transformers')
        model_type = model_config.get('model_type', 'auto')
        
        onnx_path = self.output_dir / "model.onnx"
        
        try:
            if framework == 'transformers':
                return self._export_transformers_model(
                    model_id, onnx_path, model_config, revision
                )
            elif framework == 'diffusers':
                return self._export_diffusers_model(
                    model_id, onnx_path, model_config, revision
                )
            else:
                raise ValueError(f"Unsupported framework: {framework}")
        
        except Exception as e:
            logger.error(f"Failed to export model to ONNX: {e}")
            raise
    
    def _export_transformers_model(
        self,
        model_id: str,
        onnx_path: Path,
        model_config: Dict[str, Any],
        revision: Optional[str]
    ) -> str:
        """Export a Transformers model to ONNX."""
        logger.info("Using Transformers export pipeline...")
        
        try:
            # Try using optimum for export
            cmd = [
                "python", "-m", "optimum.exporters.onnx",
                "--model", model_id,
                "--task", "auto",
                str(self.output_dir)
            ]
            
            if revision:
                cmd.extend(["--revision", revision])
            
            logger.info(f"Running command: {' '.join(cmd)}")
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=False
            )
            
            if result.returncode == 0:
                logger.info("Model exported successfully using optimum")
                return str(onnx_path)
            else:
                logger.warning(f"Optimum export failed: {result.stderr}")
                # Fall back to manual export
                return self._manual_transformers_export(
                    model_id, onnx_path, model_config, revision
                )
        
        except Exception as e:
            logger.warning(f"Optimum export failed: {e}")
            return self._manual_transformers_export(
                model_id, onnx_path, model_config, revision
            )
    
    def _manual_transformers_export(
        self,
        model_id: str,
        onnx_path: Path,
        model_config: Dict[str, Any],
        revision: Optional[str]
    ) -> str:
        """Manually export a Transformers model using torch.onnx."""
        logger.info("Attempting manual export with torch.onnx...")
        
        # Create a Python script for export
        export_script = self.output_dir / "export_script.py"
        
        script_content = f"""
import torch
from transformers import AutoModel, AutoTokenizer
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    logger.info("Loading model and tokenizer...")
    model = AutoModel.from_pretrained("{model_id}", revision={repr(revision)})
    tokenizer = AutoTokenizer.from_pretrained("{model_id}", revision={repr(revision)})
    
    model.eval()
    
    # Create dummy inputs
    dummy_text = "This is a sample input for ONNX export"
    inputs = tokenizer(dummy_text, return_tensors="pt", padding=True)
    
    logger.info("Exporting to ONNX...")
    torch.onnx.export(
        model,
        tuple(inputs.values()),
        "{onnx_path}",
        input_names=list(inputs.keys()),
        output_names=["output"],
        dynamic_axes={{k: {{0: "batch", 1: "sequence"}} for k in inputs.keys()}},
        opset_version=17,
        do_constant_folding=True
    )
    
    logger.info("Export completed successfully")
    print("SUCCESS")
    
except Exception as e:
    logger.error(f"Export failed: {{e}}")
    print(f"FAILED: {{e}}")
"""
        
        with open(export_script, 'w') as f:
            f.write(script_content)
        
        result = subprocess.run(
            ["python", str(export_script)],
            capture_output=True,
            text=True
        )
        
        if "SUCCESS" in result.stdout and onnx_path.exists():
            logger.info("Manual export completed successfully")
            return str(onnx_path)
        else:
            raise RuntimeError(f"Manual export failed: {result.stderr}")
    
    def _export_diffusers_model(
        self,
        model_id: str,
        onnx_path: Path,
        model_config: Dict[str, Any],
        revision: Optional[str]
    ) -> str:
        """Export a Diffusers model to ONNX."""
        logger.info("Exporting Diffusers model...")
        
        # For diffusers, we typically export the UNet component
        export_script = self.output_dir / "export_diffusers.py"
        
        script_content = f"""
import torch
from diffusers import DiffusionPipeline
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    logger.info("Loading diffusion pipeline...")
    pipe = DiffusionPipeline.from_pretrained(
        "{model_id}",
        revision={repr(revision)},
        torch_dtype=torch.float32
    )
    
    unet = pipe.unet
    unet.eval()
    
    # Create dummy inputs for UNet
    batch_size = 1
    channels = 4
    height = 64
    width = 64
    
    dummy_latents = torch.randn(batch_size, channels, height, width)
    dummy_timestep = torch.tensor([1])
    dummy_encoder_hidden_states = torch.randn(batch_size, 77, 768)
    
    logger.info("Exporting UNet to ONNX...")
    torch.onnx.export(
        unet,
        (dummy_latents, dummy_timestep, dummy_encoder_hidden_states),
        "{onnx_path}",
        input_names=["sample", "timestep", "encoder_hidden_states"],
        output_names=["out_sample"],
        dynamic_axes={{
            "sample": {{0: "batch", 2: "height", 3: "width"}},
            "encoder_hidden_states": {{0: "batch", 1: "sequence"}},
            "out_sample": {{0: "batch", 2: "height", 3: "width"}}
        }},
        opset_version=17,
        do_constant_folding=True
    )
    
    logger.info("Export completed successfully")
    print("SUCCESS")
    
except Exception as e:
    logger.error(f"Export failed: {{e}}")
    print(f"FAILED: {{e}}")
"""
        
        with open(export_script, 'w') as f:
            f.write(script_content)
        
        result = subprocess.run(
            ["python", str(export_script)],
            capture_output=True,
            text=True
        )
        
        if "SUCCESS" in result.stdout and onnx_path.exists():
            logger.info("Diffusers export completed successfully")
            return str(onnx_path)
        else:
            raise RuntimeError(f"Diffusers export failed: {result.stderr}")
    
    def validate_onnx(self, onnx_path: str) -> bool:
        """
        Validate an ONNX model.
        
        Args:
            onnx_path: Path to the ONNX model
        
        Returns:
            True if valid, False otherwise
        """
        try:
            import onnx
            logger.info(f"Validating ONNX model: {onnx_path}")
            model = onnx.load(onnx_path)
            onnx.checker.check_model(model)
            logger.info("ONNX model is valid")
            return True
        except Exception as e:
            logger.error(f"ONNX validation failed: {e}")
            return False
    
    def get_model_info(self, onnx_path: str) -> Dict[str, Any]:
        """
        Get information about an ONNX model.
        
        Args:
            onnx_path: Path to the ONNX model
        
        Returns:
            Dictionary with model information
        """
        try:
            import onnx
            model = onnx.load(onnx_path)
            
            inputs = []
            for inp in model.graph.input:
                shape = [dim.dim_value if dim.dim_value > 0 else -1 
                        for dim in inp.type.tensor_type.shape.dim]
                inputs.append({
                    'name': inp.name,
                    'shape': shape,
                    'dtype': inp.type.tensor_type.elem_type
                })
            
            outputs = []
            for out in model.graph.output:
                shape = [dim.dim_value if dim.dim_value > 0 else -1 
                        for dim in out.type.tensor_type.shape.dim]
                outputs.append({
                    'name': out.name,
                    'shape': shape,
                    'dtype': out.type.tensor_type.elem_type
                })
            
            return {
                'inputs': inputs,
                'outputs': outputs,
                'opset_version': model.opset_import[0].version
            }
        
        except Exception as e:
            logger.error(f"Failed to get model info: {e}")
            return {}
