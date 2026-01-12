/**
 * @file ModelLoader.cpp
 * @brief AI model loading implementation
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#include "AudioAI/ai/ModelLoader.h"
#include "AudioAI/util/Logger.h"
#include <fstream>
#include <filesystem>

#ifdef AUDIOAI_HAS_ONNX
#include <onnxruntime/onnxruntime_cxx_api.h>
#endif

namespace fs = std::filesystem;

namespace AudioAI {

struct ModelLoader::Impl {
#ifdef AUDIOAI_HAS_ONNX
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "AudioAIToolkit"};
#endif
};

ModelLoader& ModelLoader::getInstance() {
    static ModelLoader instance;
    return instance;
}

ModelLoader::ModelLoader() : m_impl(std::make_unique<Impl>()) {
    // Default model path
#if defined(AUDIOAI_PLATFORM_WINDOWS)
    m_modelPath = "C:/ProgramData/AudioAIToolkit/models";
#elif defined(AUDIOAI_PLATFORM_MACOS)
    m_modelPath = "/usr/local/share/AudioAIToolkit/models";
#else
    m_modelPath = "/usr/share/AudioAIToolkit/models";
#endif
}

ModelLoader::~ModelLoader() {
    unloadAllModels();
}

void ModelLoader::setModelPath(const std::string& path) {
    m_modelPath = path;
}

Result<ModelHandle> ModelLoader::loadModel(const std::string& filename) {
    // Resolve path
    std::string fullPath = filename;
    if (!fs::path(filename).is_absolute()) {
        fullPath = m_modelPath + "/" + filename;
    }
    
    // Check if file exists
    if (!fs::exists(fullPath)) {
        AUDIOAI_ERROR("Model file not found: " + fullPath);
        return ErrorCode::FileNotFound;
    }
    
    // Determine format
    ModelFormat format = ModelFormat::ONNX;
    if (fullPath.ends_with(".onnx")) {
        format = ModelFormat::ONNX;
    } else if (fullPath.ends_with(".trt") || fullPath.ends_with(".engine")) {
        format = ModelFormat::TensorRT;
    }
    
    // Read file into memory
    std::ifstream file(fullPath, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        AUDIOAI_ERROR("Failed to open model file: " + fullPath);
        return ErrorCode::FileNotFound;
    }
    
    size_t fileSize = static_cast<size_t>(file.tellg());
    file.seekg(0, std::ios::beg);
    
    std::vector<char> buffer(fileSize);
    if (!file.read(buffer.data(), fileSize)) {
        AUDIOAI_ERROR("Failed to read model file: " + fullPath);
        return ErrorCode::ModelLoadFailed;
    }
    
    return loadModelFromMemory(buffer.data(), fileSize, format);
}

Result<ModelHandle> ModelLoader::loadModelFromMemory(const void* data, size_t size,
                                                      ModelFormat format) {
    if (format == ModelFormat::ONNX) {
#ifdef AUDIOAI_HAS_ONNX
        try {
            Ort::SessionOptions sessionOptions;
            sessionOptions.SetIntraOpNumThreads(1);
            sessionOptions.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
            
            auto* session = new Ort::Session(m_impl->env, data, size, sessionOptions);
            m_loadedModels.push_back(static_cast<ModelHandle>(session));
            
            AUDIOAI_INFO("Loaded ONNX model from memory (" + std::to_string(size) + " bytes)");
            return static_cast<ModelHandle>(session);
        } catch (const Ort::Exception& e) {
            AUDIOAI_ERROR(std::string("ONNX model load failed: ") + e.what());
            return ErrorCode::ModelLoadFailed;
        }
#else
        AUDIOAI_ERROR("ONNX Runtime not available");
        return ErrorCode::UnsupportedFormat;
#endif
    }
    
    return ErrorCode::UnsupportedFormat;
}

void ModelLoader::unloadModel(ModelHandle model) {
    auto it = std::find(m_loadedModels.begin(), m_loadedModels.end(), model);
    if (it != m_loadedModels.end()) {
#ifdef AUDIOAI_HAS_ONNX
        delete static_cast<Ort::Session*>(model);
#endif
        m_loadedModels.erase(it);
    }
}

void ModelLoader::unloadAllModels() {
    for (auto model : m_loadedModels) {
#ifdef AUDIOAI_HAS_ONNX
        delete static_cast<Ort::Session*>(model);
#endif
    }
    m_loadedModels.clear();
    m_preloadedModels.clear();
}

bool ModelLoader::isModelLoaded(ModelHandle model) const {
    return std::find(m_loadedModels.begin(), m_loadedModels.end(), model) != m_loadedModels.end();
}

ModelInfo ModelLoader::getModelInfo(ModelHandle model) const {
    ModelInfo info;
    
#ifdef AUDIOAI_HAS_ONNX
    if (isModelLoaded(model)) {
        auto* session = static_cast<Ort::Session*>(model);
        Ort::AllocatorWithDefaultOptions allocator;
        
        // Get input info
        size_t numInputs = session->GetInputCount();
        for (size_t i = 0; i < numInputs; ++i) {
            auto inputName = session->GetInputNameAllocated(i, allocator);
            info.inputNames.push_back(inputName.get());
            
            auto typeInfo = session->GetInputTypeInfo(i);
            auto tensorInfo = typeInfo.GetTensorTypeAndShapeInfo();
            info.inputShapes.push_back(tensorInfo.GetShape());
        }
        
        // Get output info
        size_t numOutputs = session->GetOutputCount();
        for (size_t i = 0; i < numOutputs; ++i) {
            auto outputName = session->GetOutputNameAllocated(i, allocator);
            info.outputNames.push_back(outputName.get());
            
            auto typeInfo = session->GetOutputTypeInfo(i);
            auto tensorInfo = typeInfo.GetTensorTypeAndShapeInfo();
            info.outputShapes.push_back(tensorInfo.GetShape());
        }
        
        info.format = ModelFormat::ONNX;
    }
#else
    (void)model;
#endif
    
    return info;
}

size_t ModelLoader::getLoadedModelCount() const {
    return m_loadedModels.size();
}

bool ModelLoader::validateModel(ModelHandle model, int sampleRate) const {
    ModelInfo info = getModelInfo(model);
    if (info.sampleRate != 0 && info.sampleRate != sampleRate) {
        AUDIOAI_WARN("Model sample rate mismatch: expected " + 
                     std::to_string(info.sampleRate) + ", got " + 
                     std::to_string(sampleRate));
        return false;
    }
    return true;
}

void ModelLoader::preloadBundledModels() {
    const std::vector<std::pair<std::string, std::string>> models = {
        {"noise_suppressor", "noise_suppressor.onnx"},
        {"voice_transformer", "voice_transformer.onnx"},
        {"auto_eq", "auto_eq.onnx"},
        {"separator", "separator.onnx"},
        {"beat_detector", "beat_detector.onnx"},
        {"key_detector", "key_detector.onnx"},
        {"classifier", "classifier.onnx"}
    };
    
    for (const auto& [name, filename] : models) {
        auto result = loadModel(filename);
        if (result) {
            m_preloadedModels[name] = result.value();
            AUDIOAI_INFO("Preloaded model: " + name);
        }
    }
}

ModelHandle ModelLoader::getPreloadedModel(const std::string& name) const {
    auto it = m_preloadedModels.find(name);
    return (it != m_preloadedModels.end()) ? it->second : nullptr;
}

} // namespace AudioAI



