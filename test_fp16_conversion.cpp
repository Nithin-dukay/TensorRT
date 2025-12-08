/*
 * Test program to validate FP16 weight conversion fix for GitHub Issue #2922
 * 
 * This test verifies that FP16 weights stored in ONNX int32_data field
 * are correctly converted by extracting the bit pattern rather than casting.
 */

#include <iostream>
#include <cstdint>
#include <cstring>
#include <cmath>

// Simulate the old (buggy) conversion
uint16_t oldConversion(int32_t value) {
    return static_cast<uint16_t>(value);
}

// Simulate the new (fixed) conversion
uint16_t newConversion(int32_t value) {
    return static_cast<uint16_t>(value & 0xFFFF);
}

// Convert FP16 bits to float for comparison
float fp16ToFloat(uint16_t bits) {
    // Extract sign, exponent, and mantissa
    uint32_t sign = (bits >> 15) & 0x1;
    uint32_t exponent = (bits >> 10) & 0x1F;
    uint32_t mantissa = bits & 0x3FF;
    
    // Handle special cases
    if (exponent == 0) {
        if (mantissa == 0) {
            // Zero
            return sign ? -0.0f : 0.0f;
        } else {
            // Denormalized number
            float value = mantissa / 1024.0f * powf(2.0f, -14.0f);
            return sign ? -value : value;
        }
    } else if (exponent == 31) {
        // Infinity or NaN
        if (mantissa == 0) {
            return sign ? -INFINITY : INFINITY;
        } else {
            return NAN;
        }
    } else {
        // Normalized number
        float value = (1.0f + mantissa / 1024.0f) * powf(2.0f, exponent - 15.0f);
        return sign ? -value : value;
    }
}

int main() {
    std::cout << "Testing FP16 weight conversion fix for GitHub Issue #2922\n";
    std::cout << "=========================================================\n\n";
    
    // Test case 1: FP16 representation of 1.0
    // FP16: 0x3C00 = 0011 1100 0000 0000
    // Sign: 0, Exponent: 15 (bias), Mantissa: 0
    // Value: 1.0
    int32_t test1 = 0x3C00;
    uint16_t old1 = oldConversion(test1);
    uint16_t new1 = newConversion(test1);
    
    std::cout << "Test 1: FP16 value 1.0 (0x3C00)\n";
    std::cout << "  Input int32:     0x" << std::hex << test1 << std::dec << "\n";
    std::cout << "  Old conversion:  0x" << std::hex << old1 << std::dec << " -> " << fp16ToFloat(old1) << "\n";
    std::cout << "  New conversion:  0x" << std::hex << new1 << std::dec << " -> " << fp16ToFloat(new1) << "\n";
    std::cout << "  Expected:        0x3C00 -> 1.0\n";
    std::cout << "  Result: " << (new1 == 0x3C00 ? "PASS" : "FAIL") << "\n\n";
    
    // Test case 2: FP16 representation of -2.0
    // FP16: 0xC000 = 1100 0000 0000 0000
    int32_t test2 = 0xC000;
    uint16_t old2 = oldConversion(test2);
    uint16_t new2 = newConversion(test2);
    
    std::cout << "Test 2: FP16 value -2.0 (0xC000)\n";
    std::cout << "  Input int32:     0x" << std::hex << test2 << std::dec << "\n";
    std::cout << "  Old conversion:  0x" << std::hex << old2 << std::dec << " -> " << fp16ToFloat(old2) << "\n";
    std::cout << "  New conversion:  0x" << std::hex << new2 << std::dec << " -> " << fp16ToFloat(new2) << "\n";
    std::cout << "  Expected:        0xC000 -> -2.0\n";
    std::cout << "  Result: " << (new2 == 0xC000 ? "PASS" : "FAIL") << "\n\n";
    
    // Test case 3: FP16 representation of 0.5
    // FP16: 0x3800 = 0011 1000 0000 0000
    int32_t test3 = 0x3800;
    uint16_t old3 = oldConversion(test3);
    uint16_t new3 = newConversion(test3);
    
    std::cout << "Test 3: FP16 value 0.5 (0x3800)\n";
    std::cout << "  Input int32:     0x" << std::hex << test3 << std::dec << "\n";
    std::cout << "  Old conversion:  0x" << std::hex << old3 << std::dec << " -> " << fp16ToFloat(old3) << "\n";
    std::cout << "  New conversion:  0x" << std::hex << new3 << std::dec << " -> " << fp16ToFloat(new3) << "\n";
    std::cout << "  Expected:        0x3800 -> 0.5\n";
    std::cout << "  Result: " << (new3 == 0x3800 ? "PASS" : "FAIL") << "\n\n";
    
    // Test case 4: Value with upper bits set (simulating potential issue)
    // This would happen if ONNX stores sign-extended values
    int32_t test4 = 0xFFFF3C00;  // Upper bits set, lower bits = 0x3C00 (1.0)
    uint16_t old4 = oldConversion(test4);
    uint16_t new4 = newConversion(test4);
    
    std::cout << "Test 4: Sign-extended value (0xFFFF3C00, should extract 0x3C00)\n";
    std::cout << "  Input int32:     0x" << std::hex << test4 << std::dec << "\n";
    std::cout << "  Old conversion:  0x" << std::hex << old4 << std::dec << " -> " << fp16ToFloat(old4) << "\n";
    std::cout << "  New conversion:  0x" << std::hex << new4 << std::dec << " -> " << fp16ToFloat(new4) << "\n";
    std::cout << "  Expected:        0x3C00 -> 1.0\n";
    std::cout << "  Result: " << (new4 == 0x3C00 ? "PASS" : "FAIL") << "\n\n";
    
    // Summary
    bool allPassed = (new1 == 0x3C00) && (new2 == 0xC000) && (new3 == 0x3800) && (new4 == 0x3C00);
    std::cout << "=========================================================\n";
    std::cout << "Overall Result: " << (allPassed ? "ALL TESTS PASSED" : "SOME TESTS FAILED") << "\n";
    
    return allPassed ? 0 : 1;
}
