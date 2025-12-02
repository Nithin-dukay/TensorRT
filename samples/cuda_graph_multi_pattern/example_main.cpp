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
#include "NvInferRuntimeChecks.h"
#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime.h>
#include <fstream>
#include <iostream>
#include <memory>
#include <vector>

using namespace nvinfer1;
using namespace sample;

//!
//! \brief Logger for TensorRT
//!
class Logger : public ILogger
{
public:
    void log(Severity severity, const char* msg) noexcept override
    {
        if (severity <= Severity::kWARNING)
        {
            std::cout << msg << std::endl;
        }
    }
} gLogger;

//!
//! \brief Create a simple TensorRT engine for testing
//!
ICudaEngine* createSimpleEngine()
{
    auto builder = std::unique_ptr<IBuilder>(createInferBuilder(gLogger));
    if (!builder)
    {
        std::cerr << "Failed to create builder" << std::endl;
        return nullptr;
    }

    const auto explicitBatch = 1U << static_cast<uint32_t>(NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
    auto network = std::unique_ptr<INetworkDefinition>(builder->createNetworkV2(explicitBatch));
    if (!network)
    {
        std::cerr << "Failed to create network" << std::endl;
        return nullptr;
    }

    // Create a simple identity network: input -> output
    auto input = network->addInput("input", DataType::kFLOAT, Dims4{1, 1, 10, 1});
    if (!input)
    {
        std::cerr << "Failed to add input" << std::endl;
        return nullptr;
    }

    auto identity = network->addIdentity(*input);
    if (!identity)
    {
        std::cerr << "Failed to add identity layer" << std::endl;
        return nullptr;
    }

    identity->getOutput(0)->setName("output");
    network->markOutput(*identity->getOutput(0));

    // Build engine
    auto config = std::unique_ptr<IBuilderConfig>(builder->createBuilderConfig());
    if (!config)
    {
        std::cerr << "Failed to create builder config" << std::endl;
        return nullptr;
    }

    auto serializedEngine = std::unique_ptr<IHostMemory>(
        builder->buildSerializedNetwork(*network, *config));
    if (!serializedEngine)
    {
        std::cerr << "Failed to build engine" << std::endl;
        return nullptr;
    }

    auto runtime = std::unique_ptr<IRuntime>(createInferRuntime(gLogger));
    if (!runtime)
    {
        std::cerr << "Failed to create runtime" << std::endl;
        return nullptr;
    }

    return runtime->deserializeCudaEngine(serializedEngine->data(), serializedEngine->size());
}

//!
//! \brief Test alternating patterns with CUDA graphs
//!
void testAlternatingPatterns()
{
    std::cout << "========================================" << std::endl;
    std::cout << "Testing CUDA Graph Multi-Pattern Sample" << std::endl;
    std::cout << "========================================" << std::endl;

    // Create engine
    auto engine = std::unique_ptr<ICudaEngine>(createSimpleEngine());
    if (!engine)
    {
        std::cerr << "Failed to create engine" << std::endl;
        return;
    }

    // Create CUDA stream
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // Create test data
    std::vector<float> patternA(10, 1.0f);
    std::vector<float> patternB(10, 2.0f);
    std::vector<float> output(10);

    // Test pattern sequence: AAAAABBBBBAAAABBBB
    std::vector<std::string> patterns = {
        "A", "A", "A", "A", "A",
        "B", "B", "B", "B", "B",
        "A", "A", "A", "A",
        "B", "B", "B", "B"
    };

    std::cout << "\n========================================" << std::endl;
    std::cout << "TEST 1: INCORRECT Usage (Single Graph)" << std::endl;
    std::cout << "========================================" << std::endl;

    {
        IncorrectCudaGraphUsage incorrect(engine.get());

        std::cout << "\nPattern sequence: ";
        for (const auto& p : patterns)
        {
            std::cout << p;
        }
        std::cout << "\n\nExpected: A=1.0, B=2.0\n" << std::endl;

        int correctCount = 0;
        int totalCount = 0;

        for (size_t i = 0; i < patterns.size(); ++i)
        {
            const std::string& pattern = patterns[i];
            const std::vector<float>& input = (pattern == "A") ? patternA : patternB;
            float expected = (pattern == "A") ? 1.0f : 2.0f;

            std::map<std::string, Dims> shapes;
            shapes["input"] = Dims4{1, 1, 10, 1};

            std::map<std::string, const void*> inputData;
            inputData["input"] = input.data();

            std::map<std::string, void*> outputData;
            outputData["output"] = output.data();

            incorrect.execute(shapes, inputData, outputData, stream);

            float actual = output[0];
            bool correct = std::abs(actual - expected) < 0.01f;
            correctCount += correct ? 1 : 0;
            totalCount++;

            std::cout << "  " << (i + 1) << ". Pattern " << pattern
                      << ": expected=" << expected
                      << ", actual=" << actual
                      << " " << (correct ? "✓" : "✗") << std::endl;
        }

        std::cout << "\nResult: " << correctCount << "/" << totalCount << " correct" << std::endl;
    }

    std::cout << "\n========================================" << std::endl;
    std::cout << "TEST 2: CORRECT Usage (Multiple Graphs)" << std::endl;
    std::cout << "========================================" << std::endl;

    {
        CudaGraphManager manager(engine.get());
        manager.setVerbose(true);

        std::cout << "\nPattern sequence: ";
        for (const auto& p : patterns)
        {
            std::cout << p;
        }
        std::cout << "\n\nExpected: A=1.0, B=2.0\n" << std::endl;

        int correctCount = 0;
        int totalCount = 0;

        for (size_t i = 0; i < patterns.size(); ++i)
        {
            const std::string& pattern = patterns[i];
            const std::vector<float>& input = (pattern == "A") ? patternA : patternB;
            float expected = (pattern == "A") ? 1.0f : 2.0f;

            std::map<std::string, Dims> shapes;
            shapes["input"] = Dims4{1, 1, 10, 1};

            std::map<std::string, const void*> inputData;
            inputData["input"] = input.data();

            std::map<std::string, void*> outputData;
            outputData["output"] = output.data();

            manager.execute(pattern, shapes, inputData, outputData, stream);

            float actual = output[0];
            bool correct = std::abs(actual - expected) < 0.01f;
            correctCount += correct ? 1 : 0;
            totalCount++;

            std::cout << "  " << (i + 1) << ". Pattern " << pattern
                      << ": expected=" << expected
                      << ", actual=" << actual
                      << " " << (correct ? "✓" : "✗") << std::endl;
        }

        std::cout << "\nResult: " << correctCount << "/" << totalCount << " correct" << std::endl;
        std::cout << "Cached graphs: " << manager.getCacheSize() << std::endl;
    }

    std::cout << "\n========================================" << std::endl;
    std::cout << "Summary" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "INCORRECT: Reusing same graph causes wrong results" << std::endl;
    std::cout << "CORRECT: Separate graphs per pattern gives correct results" << std::endl;
    std::cout << "\nSolution: Use CudaGraphManager or maintain separate" << std::endl;
    std::cout << "          CUDA graphs for each unique input pattern!" << std::endl;
    std::cout << "========================================" << std::endl;

    cudaStreamDestroy(stream);
}

int main(int argc, char** argv)
{
    try
    {
        testAlternatingPatterns();
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
}
