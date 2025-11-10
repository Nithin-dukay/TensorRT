#!/bin/bash
################################################################################
# Example Usage Script for Issue #4600 Fix
#
# This script demonstrates how to use the fix tools with a sample workflow
################################################################################

set -e

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

echo "========================================================================"
echo "TensorRT Issue #4600 - Example Usage Workflow"
echo "========================================================================"
echo ""

# Configuration
MODEL_NAME="your_model.onnx"
FIXED_MODEL="fixed_model.onnx"
ENGINE_NAME="model.engine"
CALIB_DIR="calibration_data"

# Step 1: Check prerequisites
echo -e "${BLUE}Step 1: Checking prerequisites...${NC}"
echo "------------------------------------------------------------------------"

# Check Python
if command -v python3 &> /dev/null; then
    echo "✓ Python3 found: $(python3 --version)"
else
    echo "✗ Python3 not found. Please install Python 3.6+"
    exit 1
fi

# Check pip packages
echo "Checking required Python packages..."
python3 -c "import onnx" 2>/dev/null && echo "✓ onnx installed" || echo "✗ onnx not installed (pip install onnx)"
python3 -c "import onnx_graphsurgeon" 2>/dev/null && echo "✓ onnx-graphsurgeon installed" || echo "✗ onnx-graphsurgeon not installed (pip install onnx-graphsurgeon)"
python3 -c "import numpy" 2>/dev/null && echo "✓ numpy installed" || echo "✗ numpy not installed (pip install numpy)"

# Check TensorRT
if command -v trtexec &> /dev/null; then
    echo "✓ trtexec found: $(trtexec --version 2>&1 | head -1)"
else
    echo "✗ trtexec not found. Please install TensorRT"
    exit 1
fi

echo ""

# Step 2: Demonstrate model fixing
echo -e "${BLUE}Step 2: Fixing QDQ Model${NC}"
echo "------------------------------------------------------------------------"
echo "This step would fix your QDQ ONNX model to work with TensorRT 8.4"
echo ""
echo "Command:"
echo "  python fix_qdq_model.py $MODEL_NAME $FIXED_MODEL"
echo ""
echo "What it does:"
echo "  - Removes redundant QDQ pairs"
echo "  - Simplifies complex patterns"
echo "  - Unfuses problematic operations"
echo "  - Optimizes graph structure"
echo ""

# Uncomment to actually run (when you have a model)
# python fix_qdq_model.py "$MODEL_NAME" "$FIXED_MODEL"

echo -e "${YELLOW}Note: Replace '$MODEL_NAME' with your actual model file${NC}"
echo ""

# Step 3: Demonstrate testing
echo -e "${BLUE}Step 3: Testing Fixed Model${NC}"
echo "------------------------------------------------------------------------"
echo "This step tests the fixed model with various TensorRT configurations"
echo ""
echo "Command:"
echo "  ./test_qdq_fix.sh $FIXED_MODEL $ENGINE_NAME"
echo ""
echo "What it does:"
echo "  - Tests original configuration (INT8 + FP16)"
echo "  - Tests FP16 only"
echo "  - Tests with disabled tactics"
echo "  - Tests with precision constraints"
echo "  - Tests with increased workspace"
echo "  - Generates detailed diagnostic log"
echo ""

# Uncomment to actually run (when you have a fixed model)
# ./test_qdq_fix.sh "$FIXED_MODEL" "$ENGINE_NAME"

echo -e "${YELLOW}Note: This will create a detailed log file${NC}"
echo ""

# Step 4: Demonstrate native calibration (alternative)
echo -e "${BLUE}Step 4: Alternative - Native INT8 Calibration${NC}"
echo "------------------------------------------------------------------------"
echo "If the automated fix doesn't work, try native TensorRT calibration"
echo ""
echo "First, prepare calibration data:"
echo "  mkdir -p $CALIB_DIR"
echo "  # Save your calibration samples as .npy files"
echo "  python -c \"import numpy as np; np.save('$CALIB_DIR/sample_0.npy', data)\""
echo ""
echo "Then build engine with calibration:"
echo "  python native_int8_calibration.py $MODEL_NAME $CALIB_DIR $ENGINE_NAME"
echo ""
echo "What it does:"
echo "  - Uses TensorRT's native INT8 calibration"
echo "  - Bypasses QDQ ONNX entirely"
echo "  - Requires calibration dataset"
echo ""

# Uncomment to actually run (when you have calibration data)
# python native_int8_calibration.py "$MODEL_NAME" "$CALIB_DIR" "$ENGINE_NAME"

echo -e "${YELLOW}Note: Requires ONNX model WITHOUT QDQ nodes${NC}"
echo ""

# Step 5: Demonstrate manual workarounds
echo -e "${BLUE}Step 5: Manual Workarounds (if needed)${NC}"
echo "------------------------------------------------------------------------"
echo "If automated approaches don't work, try these manual workarounds:"
echo ""

echo "Workaround A: Disable specific tactics"
echo "  trtexec --onnx=$FIXED_MODEL \\"
echo "          --int8 --fp16 \\"
echo "          --tacticSources=-CUDNN,-CUBLAS,-CUBLAS_LT \\"
echo "          --saveEngine=$ENGINE_NAME"
echo ""

echo "Workaround B: Use precision constraints"
echo "  trtexec --onnx=$FIXED_MODEL \\"
echo "          --int8 --fp16 \\"
echo "          --precisionConstraints=obey \\"
echo "          --saveEngine=$ENGINE_NAME"
echo ""

echo "Workaround C: Increase workspace size"
echo "  trtexec --onnx=$FIXED_MODEL \\"
echo "          --int8 --fp16 \\"
echo "          --workspace=8192 \\"
echo "          --saveEngine=$ENGINE_NAME"
echo ""

# Step 6: Validation
echo -e "${BLUE}Step 6: Validating the Engine${NC}"
echo "------------------------------------------------------------------------"
echo "After successfully building the engine, validate it:"
echo ""

echo "Test inference:"
echo "  trtexec --loadEngine=$ENGINE_NAME --iterations=100"
echo ""

echo "Benchmark performance:"
echo "  trtexec --loadEngine=$ENGINE_NAME \\"
echo "          --warmUp=1000 \\"
echo "          --iterations=10000 \\"
echo "          --dumpProfile=true"
echo ""

echo "Check accuracy (with your test script):"
echo "  python validate_accuracy.py --engine $ENGINE_NAME --dataset test_data/"
echo ""

# Summary
echo "========================================================================"
echo -e "${GREEN}Summary${NC}"
echo "========================================================================"
echo ""
echo "To fix your QDQ model and build a TensorRT engine:"
echo ""
echo "1. Install dependencies:"
echo "   pip install onnx onnx-graphsurgeon numpy tensorrt pycuda"
echo ""
echo "2. Fix the model:"
echo "   python fix_qdq_model.py your_model.onnx fixed_model.onnx"
echo ""
echo "3. Test the fix:"
echo "   ./test_qdq_fix.sh fixed_model.onnx"
echo ""
echo "4. If that doesn't work, try native calibration:"
echo "   python native_int8_calibration.py model.onnx calib_data/ output.engine"
echo ""
echo "5. Validate the engine:"
echo "   trtexec --loadEngine=output.engine --iterations=100"
echo ""
echo "For detailed documentation, see:"
echo "  - README_ISSUE_4600.md (Quick start guide)"
echo "  - ISSUE_4600_SUMMARY.md (Executive summary)"
echo "  - ISSUE_4600_ANALYSIS.md (Technical details)"
echo "  - ISSUE_4600_FIX_README.md (Comprehensive guide)"
echo ""
echo "========================================================================"
echo ""

# Create a sample Python script for calibration data preparation
cat > prepare_calibration_data.py << 'EOF'
#!/usr/bin/env python3
"""
Example script to prepare calibration data for native INT8 calibration

Modify this script according to your data loading pipeline
"""

import numpy as np
from pathlib import Path

def prepare_calibration_data(output_dir, num_samples=100):
    """
    Prepare calibration data samples
    
    Args:
        output_dir: Directory to save calibration samples
        num_samples: Number of calibration samples to generate
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Preparing {num_samples} calibration samples...")
    
    for i in range(num_samples):
        # TODO: Replace this with your actual data loading logic
        # Example: Load from dataset, preprocess, etc.
        
        # Dummy data (replace with real data)
        # Adjust shape to match your model input
        sample = np.random.randn(1, 3, 224, 224).astype(np.float32)
        
        # Save as .npy file
        output_file = output_dir / f"sample_{i:04d}.npy"
        np.save(output_file, sample)
        
        if (i + 1) % 10 == 0:
            print(f"  Saved {i + 1}/{num_samples} samples")
    
    print(f"Done! Calibration data saved to {output_dir}")
    print(f"\nNext step:")
    print(f"  python native_int8_calibration.py model.onnx {output_dir} output.engine")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Prepare calibration data")
    parser.add_argument("--output-dir", default="calibration_data",
                       help="Output directory for calibration data")
    parser.add_argument("--num-samples", type=int, default=100,
                       help="Number of calibration samples")
    
    args = parser.parse_args()
    
    prepare_calibration_data(args.output_dir, args.num_samples)
EOF

chmod +x prepare_calibration_data.py

echo "Created helper script: prepare_calibration_data.py"
echo "Use it to prepare calibration data for native INT8 calibration"
echo ""
echo "Example usage:"
echo "  python prepare_calibration_data.py --output-dir calib_data --num-samples 100"
echo ""
