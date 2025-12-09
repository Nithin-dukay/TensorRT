/*
 * Test to verify FP16 conversion from int32_data is correct
 * 
 * This test simulates how ONNX stores FP16 values in int32_data field
 * and verifies that the conversion preserves the bit pattern correctly.
 */

#include <iostream>
#include <cstdint>
#include <cstring>
#include <cmath>

// Simulate the old (buggy) conversion
uint16_t convertInt32Data_old(int32_t value) {
    return static_cast<uint16_t>(value);
}

// Simulate the new (fixed) conversion
uint16_t convertInt32Data_new(int32_t value) {
    uint16_t bits = static_cast<uint16_t>(value & 0xFFFF);
    return bits;
}

// Helper to convert FP16 bits to float for display
float fp16_to_float(uint16_t bits) {
    // Extract sign, exponent, and mantissa
    uint32_t sign = (bits & 0x8000) << 16;
    uint32_t exponent = (bits & 0x7C00) >> 10;
    uint32_t mantissa = (bits & 0x03FF);
    
    if (exponent == 0) {
        if (mantissa == 0) {
            // Zero
            uint32_t f32_bits = sign;
            float result;
            std::memcpy(&result, &f32_bits, sizeof(float));
            return result;
        } else {
            // Subnormal
            exponent = 1;
            while ((mantissa & 0x0400) == 0) {
                mantissa <<= 1;
                exponent--;
            }
            mantissa &= 0x03FF;
        }
    } else if (exponent == 31) {
        // Inf or NaN
        uint32_t f32_bits = sign | 0x7F800000 | (mantissa << 13);
        float result;
        std::memcpy(&result, &f32_bits, sizeof(float));
        return result;
    }
    
    // Normal number
    uint32_t f32_bits = sign | ((exponent + 112) << 23) | (mantissa << 13);
    float result;
    std::memcpy(&result, &f32_bits, sizeof(float));
    return result;
}

void test_conversion(const char* name, int32_t int32_value, uint16_t expected_bits) {
    uint16_t old_result = convertInt32Data_old(int32_value);
    uint16_t new_result = convertInt32Data_new(int32_value);
    
    float expected_float = fp16_to_float(expected_bits);
    float old_float = fp16_to_float(old_result);
    float new_float = fp16_to_float(new_result);
    
    std::cout << "Test: " << name << std::endl;
    std::cout << "  Input int32: " << int32_value << " (0x" << std::hex << int32_value << std::dec << ")" << std::endl;
    std::cout << "  Expected bits: 0x" << std::hex << expected_bits << std::dec << " -> " << expected_float << std::endl;
    std::cout << "  Old result: 0x" << std::hex << old_result << std::dec << " -> " << old_float;
    if (old_result == expected_bits) {
        std::cout << " ✓" << std::endl;
    } else {
        std::cout << " ✗ (WRONG)" << std::endl;
    }
    std::cout << "  New result: 0x" << std::hex << new_result << std::dec << " -> " << new_float;
    if (new_result == expected_bits) {
        std::cout << " ✓" << std::endl;
    } else {
        std::cout << " ✗ (WRONG)" << std::endl;
    }
    std::cout << std::endl;
}

int main() {
    std::cout << "Testing FP16 conversion from int32_data" << std::endl;
    std::cout << "========================================" << std::endl << std::endl;
    
    // Test case 1: Positive value (1.0 in FP16 = 0x3C00 = 15360)
    test_conversion("FP16 1.0", 15360, 0x3C00);
    
    // Test case 2: Negative value (-1.0 in FP16 = 0xBC00 = 48128)
    test_conversion("FP16 -1.0", 48128, 0xBC00);
    
    // Test case 3: Small positive (0.5 in FP16 = 0x3800 = 14336)
    test_conversion("FP16 0.5", 14336, 0x3800);
    
    // Test case 4: Small negative (-0.5 in FP16 = 0xB800 = 47104)
    test_conversion("FP16 -0.5", 47104, 0xB800);
    
    // Test case 5: Zero (0.0 in FP16 = 0x0000 = 0)
    test_conversion("FP16 0.0", 0, 0x0000);
    
    // Test case 6: Negative zero (-0.0 in FP16 = 0x8000 = 32768)
    test_conversion("FP16 -0.0", 32768, 0x8000);
    
    std::cout << "========================================" << std::endl;
    std::cout << "Note: Both old and new should give same results" << std::endl;
    std::cout << "because static_cast<uint16_t> truncates correctly." << std::endl;
    std::cout << "The fix ensures we explicitly extract the bit pattern." << std::endl;
    
    return 0;
}
