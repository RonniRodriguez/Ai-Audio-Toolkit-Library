#include "AudioAI/processors/EmotionRecognizer.h"
#include <cmath>
#include <algorithm>
#include <numeric>
#include <stdexcept>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// ONNX Runtime (optional)
#ifdef USE_ONNX_RUNTIME
#include <onnxruntime_cxx_api.h>
#endif

namespace AudioAI {

struct EmotionRecognizer::Impl {
#ifdef USE_ONNX_RUNTIME
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "EmotionRecognizer"};
    Ort::SessionOptions sessionOptions;
    std::unique_ptr<Ort::Session> session;
    Ort::MemoryInfo memoryInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
#endif
    bool modelLoaded = false;
    
    // Mel filterbank
    std::vector<std::vector<float>> melFilterbank;
    int nMels = 80;
    int nFft = 1024;
    int hopLength = 256;
};

EmotionRecognizer::EmotionRecognizer() : m_impl(std::make_unique<Impl>()) {
    // Pre-compute mel filterbank
    const int sampleRate = m_config.sampleRate;
    const int nFft = m_impl->nFft;
    const int nMels = m_impl->nMels;
    
    // Mel scale conversion
    auto hzToMel = [](float hz) { return 2595.0f * std::log10(1.0f + hz / 700.0f); };
    auto melToHz = [](float mel) { return 700.0f * (std::pow(10.0f, mel / 2595.0f) - 1.0f); };
    
    float melMin = hzToMel(0.0f);
    float melMax = hzToMel(sampleRate / 2.0f);
    
    std::vector<float> melPoints(nMels + 2);
    for (int i = 0; i < nMels + 2; ++i) {
        float mel = melMin + (melMax - melMin) * i / (nMels + 1);
        melPoints[i] = melToHz(mel);
    }
    
    // Convert to FFT bins
    std::vector<int> fftBins(nMels + 2);
    for (int i = 0; i < nMels + 2; ++i) {
        fftBins[i] = static_cast<int>(std::floor((nFft + 1) * melPoints[i] / sampleRate));
    }
    
    // Create filterbank
    m_impl->melFilterbank.resize(nMels);
    int numBins = nFft / 2 + 1;
    
    for (int m = 0; m < nMels; ++m) {
        m_impl->melFilterbank[m].resize(numBins, 0.0f);
        
        for (int k = fftBins[m]; k < fftBins[m + 1]; ++k) {
            if (k < numBins) {
                m_impl->melFilterbank[m][k] = 
                    static_cast<float>(k - fftBins[m]) / (fftBins[m + 1] - fftBins[m]);
            }
        }
        
        for (int k = fftBins[m + 1]; k < fftBins[m + 2]; ++k) {
            if (k < numBins) {
                m_impl->melFilterbank[m][k] = 
                    static_cast<float>(fftBins[m + 2] - k) / (fftBins[m + 2] - fftBins[m + 1]);
            }
        }
    }
}

EmotionRecognizer::~EmotionRecognizer() = default;

EmotionRecognizer::EmotionRecognizer(EmotionRecognizer&&) noexcept = default;
EmotionRecognizer& EmotionRecognizer::operator=(EmotionRecognizer&&) noexcept = default;

bool EmotionRecognizer::loadModel(const std::string& modelPath) {
#ifdef USE_ONNX_RUNTIME
    try {
        m_impl->sessionOptions.SetIntraOpNumThreads(1);
        m_impl->sessionOptions.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        
        m_impl->session = std::make_unique<Ort::Session>(
            m_impl->env, modelPath.c_str(), m_impl->sessionOptions);
        
        m_impl->modelLoaded = true;
        return true;
    } catch (const Ort::Exception& e) {
        m_impl->modelLoaded = false;
        return false;
    }
#else
    // Stub: pretend model is loaded for testing without ONNX Runtime
    m_impl->modelLoaded = true;
    return true;
#endif
}

bool EmotionRecognizer::isModelLoaded() const {
    return m_impl->modelLoaded;
}

std::vector<float> EmotionRecognizer::computeMelSpectrogram(const float* audioData, size_t numSamples) {
    const int nFft = m_impl->nFft;
    const int hopLength = m_impl->hopLength;
    const int nMels = m_impl->nMels;
    const int numBins = nFft / 2 + 1;
    
    // Number of frames
    int numFrames = (static_cast<int>(numSamples) - nFft) / hopLength + 1;
    if (numFrames <= 0) numFrames = 1;
    
    std::vector<float> melSpec(nMels * numFrames, 0.0f);
    
    // Hann window
    std::vector<float> window(nFft);
    for (int i = 0; i < nFft; ++i) {
        window[i] = 0.5f * (1.0f - std::cos(2.0f * M_PI * i / (nFft - 1)));
    }
    
    // Process each frame
    for (int frame = 0; frame < numFrames; ++frame) {
        int start = frame * hopLength;
        
        // Apply window and compute magnitude spectrum (simplified DFT for demo)
        std::vector<float> spectrum(numBins, 0.0f);
        
        for (int k = 0; k < numBins; ++k) {
            float real = 0.0f, imag = 0.0f;
            
            for (int n = 0; n < nFft; ++n) {
                int idx = start + n;
                float sample = (idx < static_cast<int>(numSamples)) ? audioData[idx] : 0.0f;
                float windowed = sample * window[n];
                
                float angle = -2.0f * M_PI * k * n / nFft;
                real += windowed * std::cos(angle);
                imag += windowed * std::sin(angle);
            }
            
            spectrum[k] = std::sqrt(real * real + imag * imag);
        }
        
        // Apply mel filterbank
        for (int m = 0; m < nMels; ++m) {
            float sum = 0.0f;
            for (int k = 0; k < numBins; ++k) {
                sum += spectrum[k] * m_impl->melFilterbank[m][k];
            }
            // Log scale
            melSpec[m * numFrames + frame] = std::log(sum + 1e-9f);
        }
    }
    
    // Normalize
    float mean = 0.0f, var = 0.0f;
    for (float v : melSpec) mean += v;
    mean /= melSpec.size();
    
    for (float v : melSpec) var += (v - mean) * (v - mean);
    var = std::sqrt(var / melSpec.size() + 1e-9f);
    
    for (float& v : melSpec) v = (v - mean) / var;
    
    return melSpec;
}

EmotionRecognizer::Result EmotionRecognizer::recognize(const float* audioData, size_t numSamples) {
    Result result;
    result.emotion = Emotion::Unknown;
    result.confidence = 0.0f;
    result.scores.fill(0.0f);
    
    if (!m_impl->modelLoaded) {
        return result;
    }
    
    // Compute mel spectrogram
    auto melSpec = computeMelSpectrogram(audioData, numSamples);
    
    int numFrames = static_cast<int>(melSpec.size()) / m_impl->nMels;
    
#ifdef USE_ONNX_RUNTIME
    // Run inference
    std::array<int64_t, 3> inputShape = {1, m_impl->nMels, numFrames};
    
    Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
        m_impl->memoryInfo,
        melSpec.data(),
        melSpec.size(),
        inputShape.data(),
        inputShape.size()
    );
    
    const char* inputNames[] = {"mel_spectrogram"};
    const char* outputNames[] = {"emotion_logits"};
    
    auto outputs = m_impl->session->Run(
        Ort::RunOptions{nullptr},
        inputNames, &inputTensor, 1,
        outputNames, 1
    );
    
    // Get output
    float* logits = outputs[0].GetTensorMutableData<float>();
    
    // Softmax
    float maxLogit = *std::max_element(logits, logits + 8);
    float sumExp = 0.0f;
    for (int i = 0; i < 8; ++i) {
        result.scores[i] = std::exp(logits[i] - maxLogit);
        sumExp += result.scores[i];
    }
    for (int i = 0; i < 8; ++i) {
        result.scores[i] /= sumExp;
    }
#else
    // Stub: return random emotion for testing
    result.scores[0] = 0.6f;  // Neutral
    for (int i = 1; i < 8; ++i) {
        result.scores[i] = 0.4f / 7.0f;
    }
#endif
    
    // Find max
    int maxIdx = 0;
    float maxScore = result.scores[0];
    for (int i = 1; i < 8; ++i) {
        if (result.scores[i] > maxScore) {
            maxScore = result.scores[i];
            maxIdx = i;
        }
    }
    
    result.emotion = static_cast<Emotion>(maxIdx);
    result.confidence = maxScore;
    
    // Apply threshold
    if (result.confidence < m_config.minConfidence) {
        result.emotion = Emotion::Unknown;
    }
    
    return result;
}

EmotionRecognizer::Result EmotionRecognizer::recognize(const std::vector<float>& audioData) {
    return recognize(audioData.data(), audioData.size());
}

std::string EmotionRecognizer::emotionToString(Emotion emotion) {
    static const char* names[] = {
        "neutral", "calm", "happy", "sad",
        "angry", "fearful", "disgust", "surprised", "unknown"
    };
    int idx = static_cast<int>(emotion);
    if (idx < 0 || idx > 8) idx = 8;
    return names[idx];
}

EmotionRecognizer::Emotion EmotionRecognizer::stringToEmotion(const std::string& name) {
    if (name == "neutral") return Emotion::Neutral;
    if (name == "calm") return Emotion::Calm;
    if (name == "happy") return Emotion::Happy;
    if (name == "sad") return Emotion::Sad;
    if (name == "angry") return Emotion::Angry;
    if (name == "fearful") return Emotion::Fearful;
    if (name == "disgust") return Emotion::Disgust;
    if (name == "surprised") return Emotion::Surprised;
    return Emotion::Unknown;
}

} // namespace AudioAI

