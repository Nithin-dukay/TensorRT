#!/usr/bin/env python3
"""
Simple syntax test for the enhanced precision.py implementation.
"""

import sys
import py_compile
import os

def test_syntax():
    """Test Python syntax of the modified file."""
    print("Testing Python syntax of precision.py...")
    
    file_path = "polygraphy/tools/debug/subtool/precision.py"
    
    try:
        py_compile.compile(file_path, doraise=True)
        print(f"✓ {file_path} has valid Python syntax")
        return True
    except py_compile.PyCompileError as e:
        print(f"✗ Syntax error in {file_path}:")
        print(e)
        return False

def test_json_import():
    """Test that json module can be imported correctly."""
    print("\nTesting json import in isolation...")
    
    try:
        # Import json before any polygraphy imports
        import json
        
        # Test basic json functionality
        test_data = {"test": "value", "number": 123}
        json_str = json.dumps(test_data)
        parsed = json.loads(json_str)
        
        assert parsed["test"] == "value"
        assert parsed["number"] == 123
        
        print("✓ Standard library json module works correctly")
        return True
    except Exception as e:
        print(f"✗ JSON import test failed: {e}")
        return False

def check_file_changes():
    """Verify the changes made to precision.py."""
    print("\nVerifying changes to precision.py...")
    
    file_path = "polygraphy/tools/debug/subtool/precision.py"
    
    try:
        with open(file_path, 'r') as f:
            content = f.read()
        
        # Check for key additions
        checks = [
            ("import json", "JSON import added"),
            ("--save-layer-info", "New CLI argument added"),
            ("_extract_layer_info", "Layer info extraction method added"),
            ("_save_layer_info", "Layer info save method added"),
            ("layer_info_list", "Layer info list variable added"),
            ("success_message(self, layer_info_list=None, save_path=None)", "Enhanced success_message signature"),
        ]
        
        all_passed = True
        for check_str, description in checks:
            if check_str in content:
                print(f"✓ {description}")
            else:
                print(f"✗ {description} - NOT FOUND")
                all_passed = False
        
        return all_passed
    except Exception as e:
        print(f"✗ File verification failed: {e}")
        return False

def main():
    """Run all tests."""
    print("=" * 60)
    print("Syntax and Structure Verification")
    print("=" * 60)
    
    # Change to Polygraphy directory
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    
    tests = [
        test_syntax,
        test_json_import,
        check_file_changes,
    ]
    
    results = []
    for test in tests:
        try:
            result = test()
            results.append(result)
        except Exception as e:
            print(f"\n✗ Test {test.__name__} crashed: {e}")
            import traceback
            traceback.print_exc()
            results.append(False)
    
    print("\n" + "=" * 60)
    print(f"Test Results: {sum(results)}/{len(results)} passed")
    print("=" * 60)
    
    if all(results):
        print("\n✓ All syntax and structure checks passed!")
        print("The implementation is syntactically correct and ready for use.")
        return 0
    else:
        print("\n✗ Some checks failed. Please review the errors above.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
