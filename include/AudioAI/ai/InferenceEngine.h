/**
 * @file InferenceEngine.h
 * @brief Neural network inference using ONNX Runtime
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#ifndef AUDIOAI_INFERENCEENGINE_H
#define AUDIOAI_INFERENCEENGINE_H

#include "AudioAI/Common.h"
#include <string>
#include <vector>
#include <memory>

namespace AudioAI {

enum class ExecutionProvider {
    CPU,
    CUDA,
    CoreML,
    DirectML
};

struct InferenceConfig {
    ExecutionProvider provider = ExecutionProvider::CPU;
    int numThreads = 4;
    bool enableMemoryPattern = true;
    bool enableCpuArena = true;
};

class AUDIOAI_API InferenceEngine {
public:
    InferenceEngine();
    explicit InferenceEngine(const InferenceConfig& config);
    ~InferenceEngine();
    InferenceEngine(InferenceEngine&&) noexcept;
    InferenceEngine& operator=(InferenceEngine&&) noexcept;
    
    Result loadModel(const std::string& modelPath);
    bool isReady() const;
    
    void setInput(const std::string& name, const float* data, const std::vector<int64_t>& shape);
    void setInput(size_t index, const float* data, const std::vector<int64_t>& shape);
    
    Result run();
    
    const float* getOutput(const std::string& name) const;
    const float* getOutput(size_t index) const;
    std::vector<int64_t> getOutputShape(const std::string& name) const;
    std::vector<int64_t> getOutputShape(size_t index) const;
    
    std::vector<std::string> getInputNames() const;
    std::vector<std::string> getOutputNames() const;
    
private:
    class Impl;
    std::unique_ptr<Impl> pImpl;
};

} // namespace AudioAI

#endif // AUDIOAI_INFERENCEENGINE_H
