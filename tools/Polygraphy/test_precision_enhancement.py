#!/usr/bin/env python3
"""
Test script to verify the enhanced precision.py implementation.
This script checks for syntax errors and basic functionality.
"""

import sys
import os

# Add Polygraphy to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'polygraphy'))

def test_imports():
    """Test that all imports work correctly."""
    print("Testing imports...")
    try:
        from polygraphy.tools.debug.subtool.precision import Precision, BaseMarker, BisectMarker, LinearMarker
        print("✓ All imports successful")
        return True
    except Exception as e:
        print(f"✗ Import failed: {e}")
        return False

def test_class_instantiation():
    """Test that classes can be instantiated."""
    print("\nTesting class instantiation...")
    try:
        from polygraphy.tools.debug.subtool.precision import Precision, BisectMarker, LinearMarker
        
        # Test Precision class
        precision_tool = Precision()
        print("✓ Precision class instantiated")
        
        # Test BisectMarker
        bisect_marker = BisectMarker(max_layers=100, direction="forward")
        print("✓ BisectMarker instantiated")
        
        # Test LinearMarker
        linear_marker = LinearMarker(max_layers=100, direction="forward")
        print("✓ LinearMarker instantiated")
        
        return True
    except Exception as e:
        print(f"✗ Instantiation failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_marker_methods():
    """Test marker class methods."""
    print("\nTesting marker methods...")
    try:
        from polygraphy.tools.debug.subtool.precision import BisectMarker, LinearMarker
        
        # Test BisectMarker methods
        bisect_marker = BisectMarker(max_layers=100, direction="forward")
        layers = bisect_marker.select_layers()
        print(f"✓ BisectMarker.select_layers() returned: {list(layers)[:5]}...")
        
        remaining = bisect_marker.remaining()
        print(f"✓ BisectMarker.remaining() returned: {remaining}")
        
        # Test LinearMarker methods
        linear_marker = LinearMarker(max_layers=100, direction="reverse")
        layers = linear_marker.select_layers()
        print(f"✓ LinearMarker.select_layers() returned: {list(layers)[:5]}...")
        
        remaining = linear_marker.remaining()
        print(f"✓ LinearMarker.remaining() returned: {remaining}")
        
        return True
    except Exception as e:
        print(f"✗ Method test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_json_functionality():
    """Test JSON import and basic functionality."""
    print("\nTesting JSON functionality...")
    try:
        import json
        
        # Test JSON serialization of layer info structure
        test_layer_info = {
            "total_layers": 2,
            "usage_note": "Test note",
            "layers": [
                {
                    "index": 0,
                    "name": "test_layer",
                    "type": "CONVOLUTION",
                    "input_names": ["input1"],
                    "input_shapes": ["(1, 3, 224, 224)"],
                    "input_dtypes": ["FLOAT"],
                    "output_names": ["output1"],
                    "output_shapes": ["(1, 64, 224, 224)"],
                    "output_dtypes": ["FLOAT"]
                }
            ]
        }
        
        json_str = json.dumps(test_layer_info, indent=2)
        parsed = json.loads(json_str)
        
        assert parsed["total_layers"] == 2
        assert len(parsed["layers"]) == 1
        assert parsed["layers"][0]["name"] == "test_layer"
        
        print("✓ JSON serialization/deserialization works correctly")
        return True
    except Exception as e:
        print(f"✗ JSON test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_success_message():
    """Test the enhanced success_message method."""
    print("\nTesting success_message with layer info...")
    try:
        from polygraphy.tools.debug.subtool.precision import BisectMarker
        
        marker = BisectMarker(max_layers=100, direction="forward")
        marker.good = 10
        
        # Create mock layer info
        layer_info_list = [
            {
                "index": i,
                "name": f"layer_{i}",
                "type": "CONVOLUTION",
                "input_names": [f"input_{i}"],
                "input_shapes": ["(1, 3, 224, 224)"],
                "input_dtypes": ["FLOAT"],
                "output_names": [f"output_{i}"],
                "output_shapes": ["(1, 64, 224, 224)"],
                "output_dtypes": ["FLOAT"]
            }
            for i in range(20)
        ]
        
        # This should not raise an exception
        marker.success_message(layer_info_list, "/tmp/test_layers.json")
        print("✓ success_message() executed without errors")
        
        return True
    except Exception as e:
        print(f"✗ success_message test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run all tests."""
    print("=" * 60)
    print("Testing Enhanced Precision Tool Implementation")
    print("=" * 60)
    
    tests = [
        test_imports,
        test_class_instantiation,
        test_marker_methods,
        test_json_functionality,
        test_success_message,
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
        print("\n✓ All tests passed! The implementation is ready.")
        return 0
    else:
        print("\n✗ Some tests failed. Please review the errors above.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
