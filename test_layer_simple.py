#!/usr/bin/env python3
"""
Simple test to verify the layer.py syntax is correct.
"""

import sys
import ast

def test_syntax():
    """Test that the layer.py file has valid Python syntax."""
    print("Testing layer.py syntax...")
    
    with open('/vercel/sandbox/tools/experimental/trt-engine-explorer/trex/layer.py', 'r') as f:
        code = f.read()
    
    try:
        ast.parse(code)
        print("✓ Syntax is valid!")
        return True
    except SyntaxError as e:
        print(f"✗ Syntax error: {e}")
        return False

def test_imports():
    """Test that we can at least parse the imports."""
    print("\nTesting imports structure...")
    
    with open('/vercel/sandbox/tools/experimental/trt-engine-explorer/trex/layer.py', 'r') as f:
        lines = f.readlines()
    
    # Check for our new methods
    methods_to_find = [
        '_is_myelin_layer',
        '_is_attention_layer',
        '_detect_fusion_type',
        '_get_quantization_info',
        '_parse_tactic_name'
    ]
    
    code = ''.join(lines)
    found_methods = []
    
    for method in methods_to_find:
        if f'def {method}' in code:
            found_methods.append(method)
            print(f"✓ Found method: {method}")
        else:
            print(f"✗ Missing method: {method}")
    
    return len(found_methods) == len(methods_to_find)

def test_tooltip_enhancement():
    """Test that tooltip method was enhanced."""
    print("\nTesting tooltip enhancement...")
    
    with open('/vercel/sandbox/tools/experimental/trt-engine-explorer/trex/layer.py', 'r') as f:
        code = f.read()
    
    # Check for key enhancements
    checks = [
        ('MYELIN LAYER', 'Myelin detection'),
        ('QUANTIZATION INFO', 'Quantization info'),
        ('TACTIC INFO', 'Tactic info'),
        ('Attention Operation Detected', 'Attention detection'),
        ('_detect_fusion_type()', 'Fusion detection call')
    ]
    
    all_passed = True
    for check_str, description in checks:
        if check_str in code:
            print(f"✓ {description} present")
        else:
            print(f"✗ {description} missing")
            all_passed = False
    
    return all_passed

if __name__ == '__main__':
    print("=" * 80)
    print("SIMPLE LAYER.PY VALIDATION TEST")
    print("=" * 80 + "\n")
    
    results = []
    results.append(("Syntax Check", test_syntax()))
    results.append(("Method Check", test_imports()))
    results.append(("Enhancement Check", test_tooltip_enhancement()))
    
    print("\n" + "=" * 80)
    print("TEST RESULTS:")
    print("=" * 80)
    
    all_passed = True
    for test_name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{test_name}: {status}")
        if not passed:
            all_passed = False
    
    print("=" * 80)
    if all_passed:
        print("ALL TESTS PASSED!")
        sys.exit(0)
    else:
        print("SOME TESTS FAILED!")
        sys.exit(1)
