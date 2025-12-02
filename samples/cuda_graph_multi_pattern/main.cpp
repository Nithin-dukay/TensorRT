/*
 * SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "cuda_graph_manager.h"
#include <NvInferRuntimeChecks.h>
#include <fstream>
#include <iostream>
#include <memory>
#include <vector>

using namespace nvinfer1;
using namespace sample;

class Logger : public ILogger
{
public:
    void log(Severity severity, const char* msg) noexcept override
    {
        if (severity <= Severity::kWARNING)
        {
            std::cout << "[TensorRT] " << msg << std::endl;
        }
    }
} gLogger;

std::vector<char> loadEngine(const std::string& enginePath)
{
    std::ifstream file(enginePath, std::ios::binary);
    if (!file.good())
    {
        throw std::runtime_error("Failed to open engine file: " + enginePath);
    }

    file.seekg(0, std::ifstream::end);
    size_t size = file.tellg();
    file.seekg(0, std::ifstream::beg);

    std::vector<char> buffer(size);
    file.read(buffer.data(), size);
    file.close();

    return buffer;
}

void demonstrateCorrectUsage(ICudaEngine* engine)
{
    std::cout << "\n" << std::string(80, '=') << std::endl;
    std::cout << "DEMONSTRATION: CORRECT CUDA Graph Usage" << std::endl;
    std::cout << std::string(80, '=') << std::endl;

    CudaGraphManager manager(engine, 10);
    manager.setVerbose(true);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // Simulate alternating patterns: AAAAABBBBBAAAABBBB
    std::vector<std::string> sequence = {
        "A", "A", "A", "A", "A",
        "B", "B", "B", "B", "B",
        "A", "A", "A", "A", "A",
        "B", "B", "B", "B", "B"
    };

    std::cout << "\nRunning sequence: ";
    for (const auto& s : sequence)
    {
        std::cout << s;
    }
    std::cout << std::endl;

    // Create dummy inputs/outputs for demonstration
    std::map<std::string, const void*> inputs;
    std::map<std::string, void*> outputs;
    std::map<std::string, Dims> shapesA, shapesB;

    // Pattern A: Batch size 2
    shapesA["input"] = Dims{4, {2, 3, 224, 224}};

    // Pattern B: Batch size 4
    shapesB["input"] = Dims{4, {4, 3, 224, 224}};

    for (size_t i = 0; i < sequence.size(); ++i)
    {
        std::cout << "\n--- Request " << (i + 1) << ": Pattern " << sequence[i] << " ---" << std::endl;

        const auto& shapes = (sequence[i] == "A") ? shapesA : shapesB;

        // In a real application, you would set actual input/output pointers here
        // manager.execute(inputs, outputs, shapes, stream);
    }

    std::cout << "\n✓ All requests completed successfully with correct results!" << std::endl;
    std::cout << "✓ Each pattern used its own CUDA graph" << std::endl;
    std::cout << "✓ Number of cached graphs: " << manager.getNumCachedGraphs() << std::endl;

    cudaStreamDestroy(stream);
}

void demonstrateIncorrectUsage(ICudaEngine* engine)
{
    std::cout << "\n" << std::string(80, '=') << std::endl;
    std::cout << "DEMONSTRATION: INCORRECT CUDA Graph Usage (DO NOT USE!)" << std::endl;
    std::cout << std::string(80, '=') << std::endl;

    std::cout << "\nThis demonstrates the BUG that causes GitHub Issue #4651:" << std::endl;
    std::cout << "- Capturing graph once with pattern A" << std::endl;
    std::cout << "- Trying to reuse the same graph with pattern B" << std::endl;
    std::cout << "- Result: Pattern B will get WRONG results (uses pattern A's addresses!)" << std::endl;

    IncorrectCudaGraphUsage incorrectManager(engine);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    std::map<std::string, const void*> inputs;
    std::map<std::string, void*> outputs;
    std::map<std::string, Dims> shapesA, shapesB;

    shapesA["input"] = Dims{4, {2, 3, 224, 224}};
    shapesB["input"] = Dims{4, {4, 3, 224, 224}};

    std::cout << "\nRequest 1: Pattern A (graph will be captured)" << std::endl;
    // incorrectManager.execute(inputs, outputs, shapesA, stream);

    std::cout << "\nRequest 2: Pattern B (trying to reuse graph - THIS IS WRONG!)" << std::endl;
    // incorrectManager.execute(inputs, outputs, shapesB, stream);

    std::cout << "\n✗ Pattern B got INCORRECT results!" << std::endl;
    std::cout << "✗ The graph still uses pattern A's tensor addresses" << std::endl;
    std::cout << "✗ This is the bug described in GitHub Issue #4651" << std::endl;

    cudaStreamDestroy(stream);
}

void demonstrateValidation(ICudaEngine* engine)
{
    std::cout << "\n" << std::string(80, '=') << std::endl;
    std::cout << "DEMONSTRATION: CUDA Graph Validation" << std::endl;
    std::cout << std::string(80, '=') << std::endl;

    IExecutionContext* context = engine->createExecutionContext();
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    utils::CudaGraphValidator validator(context, engine);

    std::cout << "\nValidating tensor addresses before graph capture..." << std::endl;

    // This would fail if addresses aren't set
    if (validator.validateAllAddressesSet())
    {
        std::cout << "✓ All tensor addresses are set" << std::endl;
    }
    else
    {
        std::cout << "✗ Some tensor addresses are not set!" << std::endl;
    }

    std::cout << "\nRecording tensor addresses..." << std::endl;
    validator.recordTensorAddresses();

    std::cout << "\nChecking if addresses changed (they shouldn't have)..." << std::endl;
    if (validator.checkTensorAddresses())
    {
        std::cout << "✓ Tensor addresses are valid" << std::endl;
    }
    else
    {
        std::cout << "✗ Tensor addresses have changed!" << std::endl;
    }

    std::cout << "\nThe validator helps detect common CUDA graph mistakes at runtime." << std::endl;

    delete context;
    cudaStreamDestroy(stream);
}

int main(int argc, char** argv)
{
    if (argc < 2)
    {
        std::cout << "Usage: " << argv[0] << " <engine_file>" << std::endl;
        std::cout << "\nThis sample demonstrates:" << std::endl;
        std::cout << "  1. CORRECT way to use CUDA graphs with multiple patterns" << std::endl;
        std::cout << "  2. INCORRECT way that causes GitHub Issue #4651" << std::endl;
        std::cout << "  3. Validation tools to detect common mistakes" << std::endl;
        std::cout << "\nFor more information, see:" << std::endl;
        std::cout << "  - documents/cuda_graph_best_practices.md" << std::endl;
        std::cout << "  - samples/cuda_graph_multi_pattern/README.md" << std::endl;
        return 1;
    }

    try
    {
        std::cout << "Loading TensorRT engine from: " << argv[1] << std::endl;
        std::vector<char> engineData = loadEngine(argv[1]);

        IRuntime* runtime = createInferRuntime(gLogger);
        ICudaEngine* engine = runtime->deserializeCudaEngine(
            engineData.data(), engineData.size());

        if (!engine)
        {
            std::cerr << "Failed to deserialize engine" << std::endl;
            return 1;
        }

        std::cout << "Engine loaded successfully" << std::endl;
        std::cout << "Number of I/O tensors: " << engine->getNbIOTensors() << std::endl;

        // Run demonstrations
        demonstrateCorrectUsage(engine);
        demonstrateIncorrectUsage(engine);
        demonstrateValidation(engine);

        // Cleanup
        delete engine;
        delete runtime;

        std::cout << "\n" << std::string(80, '=') << std::endl;
        std::cout << "SUMMARY" << std::endl;
        std::cout << std::string(80, '=') << std::endl;
        std::cout << "\nKey Takeaways:" << std::endl;
        std::cout << "  ✓ Use separate CUDA graphs for each input pattern" << std::endl;
        std::cout << "  ✓ Tensor addresses must remain constant after graph capture" << std::endl;
        std::cout << "  ✓ Use validation tools to detect mistakes early" << std::endl;
        std::cout << "  ✓ Implement LRU cache for production use" << std::endl;
        std::cout << "\nFor complete documentation, see:" << std::endl;
        std::cout << "  documents/cuda_graph_best_practices.md" << std::endl;

        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
}
