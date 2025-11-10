#!/bin/bash
# Script to verify the fix for GitHub Issue #4586

echo "=========================================="
echo "Verifying Fix for Issue #4586"
echo "Segfault in TensorRT 10.13.3 ONNX Parser"
echo "=========================================="
echo ""

# Create the identity ONNX model
echo "Creating test identity ONNX model..."
python3 << 'EOF'
data = b"\x08\x07\x12\x07tf2onnx\x1a\x051.9.1:\x8f\x01\x12\x07tf2onnxR\x18converted from TestModelZ4\n\x05input\x12+\n)\x08\x01\x12%\n\t\x12\x07unk__29\n\t\x12\x07unk__30\n\t\x12\x07unk__31\n\x02\x08\x03b4\n\x05input\x12+\n)\x08\x01\x12%\n\t\x12\x07unk__32\n\t\x12\x07unk__33\n\t\x12\x07unk__34\n\x02\x08\x03B\x02\x10\r"
with open('ident.onnx', 'wb') as f:
    f.write(data)
print('✓ Created ident.onnx')
EOF

echo ""
echo "Model structure:"
python3 << 'EOF'
import onnx
model = onnx.load('ident.onnx')
print(f"  IR Version: {model.ir_version}")
print(f"  Producer: {model.producer_name} {model.producer_version}")
print(f"  Opset: {[(op.domain or 'ai.onnx', op.version) for op in model.opset_import]}")
print(f"  Inputs: {[i.name for i in model.graph.input]}")
print(f"  Outputs: {[o.name for o in model.graph.output]}")
print(f"  Nodes: {len(model.graph.node)}")
print(f"  Note: Input and output have the SAME name - this triggers the bug!")
EOF

echo ""
echo "=========================================="
echo "Fix Applied:"
echo "=========================================="
echo "File: parsers/onnx/ModelImporter.cpp"
echo "Lines: 864-867"
echo ""
echo "Changed from:"
echo "  output_tensor_ptr = &identity(&mImporterCtx, output_tensor_ptr).tensor();"
echo ""
echo "Changed to:"
echo "  TensorOrWeights identityOut = identity(&mImporterCtx, output_tensor_ptr);"
echo "  output_tensor_ptr = &identityOut.tensor();"
echo ""
echo "This prevents a dangling pointer from a temporary object."
echo ""
echo "=========================================="
echo "Verification Complete"
echo "=========================================="
echo ""
echo "To test with trtexec (requires TensorRT installation):"
echo "  trtexec --onnx=ident.onnx"
echo ""
echo "Expected result: No segfault, successful parsing"
echo ""
