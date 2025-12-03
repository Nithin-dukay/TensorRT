/*
 * Test program to demonstrate the solution for Issue #4654
 * 
 * This test simulates multiple calls to configurePlugin() and shows
 * that the graph is only built once (or when shapes change).
 */

#include <iostream>
#include <memory>
#include <vector>

// Mock structures to simulate TensorRT types
namespace nvinfer1 {

struct Dims {
    int32_t nbDims;
    int64_t d[8];
};

enum class DataType {
    kBF16
};

enum class TensorFormat {
    kLINEAR
};

struct PluginTensorDesc {
    Dims dims;
    DataType type;
    TensorFormat format;
};

struct DynamicPluginTensorDesc {
    PluginTensorDesc desc;
    PluginTensorDesc min;
    PluginTensorDesc max;
};

} // namespace nvinfer1

// Simplified version of the plugin for testing
class SdpaCudnnPluginTest {
public:
    SdpaCudnnPluginTest() 
        : is_graph_initialized_(false)
        , graph_build_count_(0)
    {
        std::cout << "=== Plugin Created ===" << std::endl;
    }

    void configurePlugin(const nvinfer1::DynamicPluginTensorDesc* in, 
                        int32_t nbInputs) {
        std::cout << "\n--- configurePlugin() called ---" << std::endl;
        
        // Extract shape
        ShapeConfig new_config;
        new_config.b = in[0].desc.dims.d[0];
        new_config.h_q = in[0].desc.dims.d[1];
        new_config.s_q = in[0].desc.dims.d[2];
        new_config.d_qk = in[0].desc.dims.d[3];
        
        std::cout << "Shape: [" << new_config.b << ", " << new_config.h_q 
                  << ", " << new_config.s_q << ", " << new_config.d_qk << "]" << std::endl;
        
        // KEY OPTIMIZATION: Only build graph when necessary
        if (!is_graph_initialized_) {
            std::cout << "✓ First initialization - building graph" << std::endl;
            buildGraph(new_config);
            current_shape_config_ = new_config;
            is_graph_initialized_ = true;
        } 
        else if (new_config != current_shape_config_) {
            std::cout << "✓ Shape changed - rebuilding graph" << std::endl;
            buildGraph(new_config);
            current_shape_config_ = new_config;
        }
        else {
            std::cout << "✗ Shape unchanged - SKIPPING graph rebuild (optimization working!)" << std::endl;
        }
    }
    
    int getGraphBuildCount() const {
        return graph_build_count_;
    }

private:
    struct ShapeConfig {
        int64_t b, h_q, s_q, d_qk;
        
        bool operator==(const ShapeConfig& other) const {
            return b == other.b && h_q == other.h_q && 
                   s_q == other.s_q && d_qk == other.d_qk;
        }
        
        bool operator!=(const ShapeConfig& other) const {
            return !(*this == other);
        }
    };
    
    void buildGraph(const ShapeConfig& config) {
        std::cout << "  >> Building CUDNN graph (expensive operation)..." << std::endl;
        graph_build_count_++;
        // Simulate expensive graph building
        std::cout << "  >> Graph built successfully (build count: " 
                  << graph_build_count_ << ")" << std::endl;
    }
    
    bool is_graph_initialized_;
    ShapeConfig current_shape_config_;
    int graph_build_count_;
};

// Test helper
nvinfer1::DynamicPluginTensorDesc createTensorDesc(int64_t b, int64_t h, int64_t s, int64_t d) {
    nvinfer1::DynamicPluginTensorDesc desc;
    desc.desc.dims.nbDims = 4;
    desc.desc.dims.d[0] = b;
    desc.desc.dims.d[1] = h;
    desc.desc.dims.d[2] = s;
    desc.desc.dims.d[3] = d;
    desc.desc.type = nvinfer1::DataType::kBF16;
    desc.desc.format = nvinfer1::TensorFormat::kLINEAR;
    return desc;
}

int main() {
    std::cout << "========================================" << std::endl;
    std::cout << "Testing Issue #4654 Solution" << std::endl;
    std::cout << "========================================" << std::endl;
    
    SdpaCudnnPluginTest plugin;
    
    // Simulate TensorRT calling configurePlugin multiple times
    
    std::cout << "\n[Test 1] Build phase - first call with shape [2, 8, 128, 64]" << std::endl;
    nvinfer1::DynamicPluginTensorDesc inputs1[3];
    inputs1[0] = createTensorDesc(2, 8, 128, 64);  // Q
    inputs1[1] = createTensorDesc(2, 8, 128, 64);  // K
    inputs1[2] = createTensorDesc(2, 8, 128, 64);  // V
    plugin.configurePlugin(inputs1, 3);
    
    std::cout << "\n[Test 2] Execution phase - same shape [2, 8, 128, 64]" << std::endl;
    std::cout << "(Simulating IExecutionContext calling configurePlugin)" << std::endl;
    plugin.configurePlugin(inputs1, 3);
    
    std::cout << "\n[Test 3] Execution phase - same shape again [2, 8, 128, 64]" << std::endl;
    std::cout << "(Simulating another inference with same shape)" << std::endl;
    plugin.configurePlugin(inputs1, 3);
    
    std::cout << "\n[Test 4] Execution phase - different batch size [4, 8, 128, 64]" << std::endl;
    std::cout << "(Simulating setInputShape with different batch)" << std::endl;
    nvinfer1::DynamicPluginTensorDesc inputs2[3];
    inputs2[0] = createTensorDesc(4, 8, 128, 64);  // Q
    inputs2[1] = createTensorDesc(4, 8, 128, 64);  // K
    inputs2[2] = createTensorDesc(4, 8, 128, 64);  // V
    plugin.configurePlugin(inputs2, 3);
    
    std::cout << "\n[Test 5] Execution phase - back to original shape [2, 8, 128, 64]" << std::endl;
    plugin.configurePlugin(inputs1, 3);
    
    std::cout << "\n[Test 6] Execution phase - same shape [2, 8, 128, 64]" << std::endl;
    plugin.configurePlugin(inputs1, 3);
    
    std::cout << "\n========================================" << std::endl;
    std::cout << "Test Results" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "Total configurePlugin() calls: 6" << std::endl;
    std::cout << "Total graph builds: " << plugin.getGraphBuildCount() << std::endl;
    
    if (plugin.getGraphBuildCount() == 3) {
        std::cout << "\n✓ SUCCESS: Graph was built only when necessary!" << std::endl;
        std::cout << "  - Build 1: First initialization" << std::endl;
        std::cout << "  - Build 2: Shape changed (batch 2->4)" << std::endl;
        std::cout << "  - Build 3: Shape changed (batch 4->2)" << std::endl;
        std::cout << "\nThe optimization is working correctly!" << std::endl;
        return 0;
    } else {
        std::cout << "\n✗ FAILURE: Unexpected number of graph builds" << std::endl;
        return 1;
    }
}
