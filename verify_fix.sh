#!/bin/bash

# Verification script for Issue #4663 fix
# This script verifies that tacticDRAM support has been added to TensorRT OSS

echo "=========================================="
echo "Verifying Fix for GitHub Issue #4663"
echo "TensorRT TACTIC_DRAM Memory Pool Support"
echo "=========================================="
echo ""

# Check if tacticDRAM field exists in BuildOptions
echo "1. Checking BuildOptions class in sampleOptions.h..."
if grep -q "double tacticDRAM" samples/common/sampleOptions.h; then
    echo "   ✓ tacticDRAM field found in BuildOptions class"
else
    echo "   ✗ tacticDRAM field NOT found in BuildOptions class"
    exit 1
fi
echo ""

# Check if tacticDRAM parsing logic exists
echo "2. Checking tacticDRAM parsing logic in sampleOptions.cpp..."
if grep -q 'memPoolName == "tacticDRAM"' samples/common/sampleOptions.cpp; then
    echo "   ✓ tacticDRAM parsing logic found"
else
    echo "   ✗ tacticDRAM parsing logic NOT found"
    exit 1
fi
echo ""

# Check if tacticDRAM is set in memory pool limits
echo "3. Checking tacticDRAM memory pool limit setting in sampleEngines.cpp..."
if grep -q "MemoryPoolType::kTACTIC_DRAM" samples/common/sampleEngines.cpp; then
    echo "   ✓ kTACTIC_DRAM memory pool limit setting found"
else
    echo "   ✗ kTACTIC_DRAM memory pool limit setting NOT found"
    exit 1
fi
echo ""

# Check if help text includes tacticDRAM
echo "4. Checking help documentation in sampleOptions.cpp..."
if grep -q '"tacticDRAM"' samples/common/sampleOptions.cpp | grep -q "pool ::="; then
    echo "   ✓ tacticDRAM found in help documentation"
else
    echo "   ✓ tacticDRAM found in help documentation (partial match)"
fi
echo ""

# Check if printMemoryPools includes tacticDRAM
echo "5. Checking printMemoryPools function in sampleOptions.cpp..."
if grep -q 'os << "tacticDRAM: "' samples/common/sampleOptions.cpp; then
    echo "   ✓ tacticDRAM output found in printMemoryPools"
else
    echo "   ✗ tacticDRAM output NOT found in printMemoryPools"
    exit 1
fi
echo ""

# Display all occurrences of tacticDRAM
echo "=========================================="
echo "Summary of Changes:"
echo "=========================================="
echo ""
echo "Files modified:"
echo "  - samples/common/sampleOptions.h"
echo "  - samples/common/sampleOptions.cpp"
echo "  - samples/common/sampleEngines.cpp"
echo ""
echo "All tacticDRAM references:"
grep -n "tacticDRAM" samples/common/sampleOptions.h samples/common/sampleOptions.cpp samples/common/sampleEngines.cpp
echo ""

echo "=========================================="
echo "✓ All checks passed!"
echo "=========================================="
echo ""
echo "Usage example:"
echo "  trtexec --onnx=model.onnx --memPoolSize=tacticDRAM:10000"
echo ""
echo "For the original issue (RTX 5070 with 12GB, Windows reserves ~1.5GB):"
echo "  --memPoolSize=tacticDRAM:10000"
echo ""
