/**
 * @file ModelLoader.h
 * @brief ONNX model loading utilities
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#ifndef AUDIOAI_MODELLOADER_H
#define AUDIOAI_MODELLOADER_H

#include "AudioAI/Common.h"
#include <string>
#include <vector>
#include <memory>

namespace AudioAI {

struct ModelInfo {
    std::string name;
    std::vector<std::string> inputNames;
    std::vector<std::string> outputNames;
    std::vector<std::vector<int64_t>> inputShapes;
    std::vector<std::vector<int64_t>> outputShapes;
};

class AUDIOAI_API ModelLoader {
public:
    ModelLoader();
    ~ModelLoader();
    ModelLoader(ModelLoader&&) noexcept;
    ModelLoader& operator=(ModelLoader&&) noexcept;
    
    Result load(const std::string& modelPath);
    Result loadFromMemory(const void* data, size_t size);
    
    bool isLoaded() const;
    const ModelInfo& getInfo() const;
    
    void* getSession() const;
    
private:
    class Impl;
    std::unique_ptr<Impl> pImpl;
};

} // namespace AudioAI

#endif // AUDIOAI_MODELLOADER_H
