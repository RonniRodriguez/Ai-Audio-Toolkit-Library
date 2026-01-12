/**
 * @file InferenceEngine.cpp
 * @brief Neural network inference engine implementation
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#include "AudioAI/ai/InferenceEngine.h"
#include "AudioAI/util/Logger.h"
#include <chrono>

#ifdef AUDIOAI_HAS_ONNX
#include <onnxruntime/onnxruntime_cxx_api.h>
#endif

namespace AudioAI {

// ============================================================================
// InferenceSession Implementation
// ============================================================================

struct InferenceSession::Impl {
#ifdef AUDIOAI_HAS_ONNX
    std::unique_ptr<Ort::Session> session;
    std::unique_ptr<Ort::Env> env;
    Ort::MemoryInfo memoryInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    
    std::vector<std::string> inputNames;
    std::vector<std::string> outputNames;
    std::vector<const char*> inputNamePtrs;
    std::vector<const char*> outputNamePtrs;
#endif
    
    bool loaded = false;
    double lastInferenceTimeMs = 0.0;
    double totalInferenceTimeMs = 0.0;
    size_t inferenceCount = 0;
};

InferenceSession::InferenceSession() : m_impl(std::make_unique<Impl>()) {
#ifdef AUDIOAI_HAS_ONNX
    m_impl->env = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "AudioAI");
#endif
}

InferenceSession::InferenceSession(const std::string& modelPath,
                                   const InferenceConfig& config)
    : InferenceSession()
{
    loadModel(modelPath, config);
}

InferenceSession::~InferenceSession() = default;

InferenceSession::InferenceSession(InferenceSession&& other) noexcept = default;
InferenceSession& InferenceSession::operator=(InferenceSession&& other) noexcept = default;

Result<void> InferenceSession::loadModel(const std::string& modelPath,
                                          const InferenceConfig& config) {
#ifdef AUDIOAI_HAS_ONNX
    try {
        Ort::SessionOptions sessionOptions;
        
        // Thread settings
        int numThreads = config.numThreads > 0 ? config.numThreads : 1;
        sessionOptions.SetIntraOpNumThreads(numThreads);
        sessionOptions.SetInterOpNumThreads(numThreads);
        
        // Optimization
        if (config.enableOptimization) {
            sessionOptions.SetGraphOptimizationLevel(
                static_cast<GraphOptimizationLevel>(config.graphOptimizationLevel));
        }
        
        // Memory settings
        if (config.enableMemoryPattern) {
            sessionOptions.EnableMemPattern();
        }
        
        // Create session
        m_impl->session = std::make_unique<Ort::Session>(
            *m_impl->env, modelPath.c_str(), sessionOptions);
        
        // Get input/output names
        Ort::AllocatorWithDefaultOptions allocator;
        
        size_t numInputs = m_impl->session->GetInputCount();
        m_impl->inputNames.reserve(numInputs);
        m_impl->inputNamePtrs.reserve(numInputs);
        
        for (size_t i = 0; i < numInputs; ++i) {
            auto name = m_impl->session->GetInputNameAllocated(i, allocator);
            m_impl->inputNames.push_back(name.get());
        }
        
        size_t numOutputs = m_impl->session->GetOutputCount();
        m_impl->outputNames.reserve(numOutputs);
        m_impl->outputNamePtrs.reserve(numOutputs);
        
        for (size_t i = 0; i < numOutputs; ++i) {
            auto name = m_impl->session->GetOutputNameAllocated(i, allocator);
            m_impl->outputNames.push_back(name.get());
        }
        
        // Set up name pointers
        for (const auto& name : m_impl->inputNames) {
            m_impl->inputNamePtrs.push_back(name.c_str());
        }
        for (const auto& name : m_impl->outputNames) {
            m_impl->outputNamePtrs.push_back(name.c_str());
        }
        
        m_impl->loaded = true;
        AUDIOAI_INFO("Loaded model: " + modelPath);
        return Result<void>();
        
    } catch (const Ort::Exception& e) {
        AUDIOAI_ERROR(std::string("Failed to load model: ") + e.what());
        return ErrorCode::ModelLoadFailed;
    }
#else
    (void)modelPath;
    (void)config;
    AUDIOAI_ERROR("ONNX Runtime not available");
    return ErrorCode::UnsupportedFormat;
#endif
}

Result<void> InferenceSession::loadModelFromMemory(const void* data, size_t size,
                                                    const InferenceConfig& config) {
#ifdef AUDIOAI_HAS_ONNX
    try {
        Ort::SessionOptions sessionOptions;
        sessionOptions.SetIntraOpNumThreads(config.numThreads > 0 ? config.numThreads : 1);
        
        if (config.enableOptimization) {
            sessionOptions.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        }
        
        m_impl->session = std::make_unique<Ort::Session>(
            *m_impl->env, data, size, sessionOptions);
        
        // Set up names (same as file loading)
        Ort::AllocatorWithDefaultOptions allocator;
        
        for (size_t i = 0; i < m_impl->session->GetInputCount(); ++i) {
            auto name = m_impl->session->GetInputNameAllocated(i, allocator);
            m_impl->inputNames.push_back(name.get());
            m_impl->inputNamePtrs.push_back(m_impl->inputNames.back().c_str());
        }
        
        for (size_t i = 0; i < m_impl->session->GetOutputCount(); ++i) {
            auto name = m_impl->session->GetOutputNameAllocated(i, allocator);
            m_impl->outputNames.push_back(name.get());
            m_impl->outputNamePtrs.push_back(m_impl->outputNames.back().c_str());
        }
        
        m_impl->loaded = true;
        return Result<void>();
        
    } catch (const Ort::Exception& e) {
        AUDIOAI_ERROR(std::string("Failed to load model from memory: ") + e.what());
        return ErrorCode::ModelLoadFailed;
    }
#else
    (void)data;
    (void)size;
    (void)config;
    return ErrorCode::UnsupportedFormat;
#endif
}

Result<void> InferenceSession::loadModel(ModelHandle model,
                                          const InferenceConfig& /*config*/) {
    if (!model) {
        return ErrorCode::InvalidParameter;
    }
    // This would need to reference the ModelLoader's session
    // For now, return not implemented
    return ErrorCode::Unknown;
}

bool InferenceSession::isLoaded() const {
    return m_impl->loaded;
}

void InferenceSession::unload() {
#ifdef AUDIOAI_HAS_ONNX
    m_impl->session.reset();
    m_impl->inputNames.clear();
    m_impl->outputNames.clear();
    m_impl->inputNamePtrs.clear();
    m_impl->outputNamePtrs.clear();
#endif
    m_impl->loaded = false;
}

std::vector<std::string> InferenceSession::getInputNames() const {
    return m_impl->inputNames;
}

std::vector<std::string> InferenceSession::getOutputNames() const {
    return m_impl->outputNames;
}

std::vector<int64_t> InferenceSession::getInputShape(size_t inputIndex) const {
#ifdef AUDIOAI_HAS_ONNX
    if (m_impl->session && inputIndex < m_impl->session->GetInputCount()) {
        auto typeInfo = m_impl->session->GetInputTypeInfo(inputIndex);
        return typeInfo.GetTensorTypeAndShapeInfo().GetShape();
    }
#else
    (void)inputIndex;
#endif
    return {};
}

std::vector<int64_t> InferenceSession::getOutputShape(size_t outputIndex) const {
#ifdef AUDIOAI_HAS_ONNX
    if (m_impl->session && outputIndex < m_impl->session->GetOutputCount()) {
        auto typeInfo = m_impl->session->GetOutputTypeInfo(outputIndex);
        return typeInfo.GetTensorTypeAndShapeInfo().GetShape();
    }
#else
    (void)outputIndex;
#endif
    return {};
}

size_t InferenceSession::getNumInputs() const {
    return m_impl->inputNames.size();
}

size_t InferenceSession::getNumOutputs() const {
    return m_impl->outputNames.size();
}

Tensor<float> InferenceSession::run(const Tensor<float>& input) {
#ifdef AUDIOAI_HAS_ONNX
    if (!m_impl->loaded) {
        AUDIOAI_ERROR("Model not loaded");
        return Tensor<float>();
    }
    
    auto start = std::chrono::high_resolution_clock::now();
    
    try {
        // Create input tensor
        std::vector<int64_t> inputShape(input.shape().begin(), input.shape().end());
        Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
            m_impl->memoryInfo,
            const_cast<float*>(input.data()),
            input.size(),
            inputShape.data(),
            inputShape.size()
        );
        
        // Run inference
        auto outputTensors = m_impl->session->Run(
            Ort::RunOptions{nullptr},
            m_impl->inputNamePtrs.data(),
            &inputTensor,
            1,
            m_impl->outputNamePtrs.data(),
            m_impl->outputNamePtrs.size()
        );
        
        // Extract output
        auto& outputTensor = outputTensors[0];
        auto typeInfo = outputTensor.GetTensorTypeAndShapeInfo();
        auto outputShape = typeInfo.GetShape();
        
        const float* outputData = outputTensor.GetTensorData<float>();
        Tensor<float> result(outputShape, outputData);
        
        auto end = std::chrono::high_resolution_clock::now();
        m_impl->lastInferenceTimeMs = std::chrono::duration<double, std::milli>(end - start).count();
        m_impl->totalInferenceTimeMs += m_impl->lastInferenceTimeMs;
        ++m_impl->inferenceCount;
        
        return result;
        
    } catch (const Ort::Exception& e) {
        AUDIOAI_ERROR(std::string("Inference failed: ") + e.what());
        return Tensor<float>();
    }
#else
    (void)input;
    AUDIOAI_ERROR("ONNX Runtime not available");
    return Tensor<float>();
#endif
}

std::vector<Tensor<float>> InferenceSession::run(const std::vector<Tensor<float>>& inputs) {
#ifdef AUDIOAI_HAS_ONNX
    if (!m_impl->loaded) {
        return {};
    }
    
    // Create input tensors
    std::vector<Ort::Value> inputTensors;
    for (const auto& input : inputs) {
        std::vector<int64_t> shape(input.shape().begin(), input.shape().end());
        inputTensors.push_back(Ort::Value::CreateTensor<float>(
            m_impl->memoryInfo,
            const_cast<float*>(input.data()),
            input.size(),
            shape.data(),
            shape.size()
        ));
    }
    
    // Run
    auto outputTensors = m_impl->session->Run(
        Ort::RunOptions{nullptr},
        m_impl->inputNamePtrs.data(),
        inputTensors.data(),
        inputTensors.size(),
        m_impl->outputNamePtrs.data(),
        m_impl->outputNamePtrs.size()
    );
    
    // Extract outputs
    std::vector<Tensor<float>> results;
    for (auto& outputTensor : outputTensors) {
        auto typeInfo = outputTensor.GetTensorTypeAndShapeInfo();
        auto shape = typeInfo.GetShape();
        const float* data = outputTensor.GetTensorData<float>();
        results.emplace_back(shape, data);
    }
    
    return results;
#else
    (void)inputs;
    return {};
#endif
}

Result<void> InferenceSession::run(const float* inputData, 
                                    const std::vector<int64_t>& inputShape,
                                    float* outputData, 
                                    const std::vector<int64_t>& outputShape) {
#ifdef AUDIOAI_HAS_ONNX
    if (!m_impl->loaded) {
        return ErrorCode::NotInitialized;
    }
    
    try {
        size_t inputSize = 1;
        for (auto dim : inputShape) inputSize *= dim;
        
        Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
            m_impl->memoryInfo,
            const_cast<float*>(inputData),
            inputSize,
            inputShape.data(),
            inputShape.size()
        );
        
        auto outputTensors = m_impl->session->Run(
            Ort::RunOptions{nullptr},
            m_impl->inputNamePtrs.data(),
            &inputTensor,
            1,
            m_impl->outputNamePtrs.data(),
            1
        );
        
        const float* result = outputTensors[0].GetTensorData<float>();
        size_t outputSize = 1;
        for (auto dim : outputShape) outputSize *= dim;
        
        std::memcpy(outputData, result, outputSize * sizeof(float));
        
        return Result<void>();
        
    } catch (const Ort::Exception& e) {
        AUDIOAI_ERROR(std::string("Inference failed: ") + e.what());
        return ErrorCode::InferenceFailed;
    }
#else
    (void)inputData;
    (void)inputShape;
    (void)outputData;
    (void)outputShape;
    return ErrorCode::UnsupportedFormat;
#endif
}

void InferenceSession::warmUp(int numRuns) {
    if (!m_impl->loaded) return;
    
    auto inputShape = getInputShape(0);
    size_t inputSize = 1;
    for (auto dim : inputShape) {
        if (dim > 0) inputSize *= dim;
    }
    
    Tensor<float> dummyInput(inputShape);
    dummyInput.fill(0.0f);
    
    for (int i = 0; i < numRuns; ++i) {
        run(dummyInput);
    }
    
    resetStats();
}

double InferenceSession::getLastInferenceTimeMs() const {
    return m_impl->lastInferenceTimeMs;
}

double InferenceSession::getAverageInferenceTimeMs() const {
    if (m_impl->inferenceCount == 0) return 0.0;
    return m_impl->totalInferenceTimeMs / static_cast<double>(m_impl->inferenceCount);
}

void InferenceSession::resetStats() {
    m_impl->lastInferenceTimeMs = 0.0;
    m_impl->totalInferenceTimeMs = 0.0;
    m_impl->inferenceCount = 0;
}

void InferenceSession::setIOBinding(bool /*enable*/) {
    // Implementation for GPU memory binding
}

// ============================================================================
// InferenceEngine Implementation
// ============================================================================

struct InferenceEngine::Impl {
    InferenceConfig defaultConfig;
    bool initialized = false;
    std::vector<ExecutionProvider> availableProviders;
};

InferenceEngine& InferenceEngine::getInstance() {
    static InferenceEngine instance;
    return instance;
}

InferenceEngine::InferenceEngine() : m_impl(std::make_unique<Impl>()) {}
InferenceEngine::~InferenceEngine() = default;

Result<void> InferenceEngine::initialize(const InferenceConfig& config) {
    m_impl->defaultConfig = config;
    m_impl->availableProviders.push_back(ExecutionProvider::CPU);
    
#ifdef AUDIOAI_HAS_ONNX
    // Check for available providers
    auto providers = Ort::GetAvailableProviders();
    for (const auto& provider : providers) {
        if (provider == "CUDAExecutionProvider") {
            m_impl->availableProviders.push_back(ExecutionProvider::CUDA);
        } else if (provider == "TensorrtExecutionProvider") {
            m_impl->availableProviders.push_back(ExecutionProvider::TensorRT);
        } else if (provider == "CoreMLExecutionProvider") {
            m_impl->availableProviders.push_back(ExecutionProvider::CoreML);
        } else if (provider == "DmlExecutionProvider") {
            m_impl->availableProviders.push_back(ExecutionProvider::DirectML);
        }
    }
#endif
    
    m_impl->initialized = true;
    AUDIOAI_INFO("InferenceEngine initialized");
    return Result<void>();
}

void InferenceEngine::shutdown() {
    m_impl->initialized = false;
}

bool InferenceEngine::isInitialized() const {
    return m_impl->initialized;
}

std::vector<ExecutionProvider> InferenceEngine::getAvailableProviders() const {
    return m_impl->availableProviders;
}

bool InferenceEngine::isProviderAvailable(ExecutionProvider provider) const {
    return std::find(m_impl->availableProviders.begin(),
                     m_impl->availableProviders.end(),
                     provider) != m_impl->availableProviders.end();
}

const InferenceConfig& InferenceEngine::getDefaultConfig() const {
    return m_impl->defaultConfig;
}

void InferenceEngine::setDefaultConfig(const InferenceConfig& config) {
    m_impl->defaultConfig = config;
}

std::unique_ptr<InferenceSession> InferenceEngine::createSession(const std::string& modelPath) {
    auto session = std::make_unique<InferenceSession>();
    session->loadModel(modelPath, m_impl->defaultConfig);
    return session;
}

size_t InferenceEngine::getMemoryUsage() const {
    // Implementation would depend on ONNX Runtime memory tracking
    return 0;
}

} // namespace AudioAI



