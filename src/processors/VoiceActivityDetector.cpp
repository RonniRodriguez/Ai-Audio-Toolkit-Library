#include "AudioAI/processors/VoiceActivityDetector.h"
#include <cmath>
#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <deque>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// ONNX Runtime (optional)
#ifdef USE_ONNX_RUNTIME
#include <onnxruntime_cxx_api.h>
#endif

namespace AudioAI {

struct VoiceActivityDetector::Impl {
#ifdef USE_ONNX_RUNTIME
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "VAD"};
    Ort::SessionOptions sessionOptions;
    std::unique_ptr<Ort::Session> session;
    Ort::MemoryInfo memoryInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
#endif
    bool modelLoaded = false;
    
    // Configuration
    float threshold = 0.5f;
    int smoothingWindow = 5;
    int minSpeechDurationMs = 250;
    int minSilenceDurationMs = 300;
    
    // Mel spectrogram parameters
    int sampleRate = 16000;
    int nMels = 40;
    int nFft = 400;
    int hopLength = 160;
    int contextFrames = 21;
    
    // Mel filterbank
    std::vector<std::vector<float>> melFilterbank;
    
    // Smoothing buffer
    std::deque<float> probabilityHistory;
};

VoiceActivityDetector::VoiceActivityDetector() : m_impl(std::make_unique<Impl>()) {
    // Initialize mel filterbank
    const int numBins = m_impl->nFft / 2 + 1;
    m_impl->melFilterbank.resize(m_impl->nMels, std::vector<float>(numBins, 0.0f));
    
    // Mel scale conversion
    auto hzToMel = [](float hz) { return 2595.0f * std::log10(1.0f + hz / 700.0f); };
    auto melToHz = [](float mel) { return 700.0f * (std::pow(10.0f, mel / 2595.0f) - 1.0f); };
    
    float melMin = hzToMel(0.0f);
    float melMax = hzToMel(m_impl->sampleRate / 2.0f);
    
    std::vector<float> melPoints(m_impl->nMels + 2);
    for (int i = 0; i < m_impl->nMels + 2; ++i) {
        float mel = melMin + (melMax - melMin) * i / (m_impl->nMels + 1);
        melPoints[i] = melToHz(mel);
    }
    
    // Create triangular filters
    for (int i = 0; i < m_impl->nMels; ++i) {
        float leftHz = melPoints[i];
        float centerHz = melPoints[i + 1];
        float rightHz = melPoints[i + 2];
        
        for (int j = 0; j < numBins; ++j) {
            float hz = j * m_impl->sampleRate / static_cast<float>(m_impl->nFft);
            
            if (hz >= leftHz && hz <= centerHz) {
                m_impl->melFilterbank[i][j] = (hz - leftHz) / (centerHz - leftHz);
            } else if (hz > centerHz && hz <= rightHz) {
                m_impl->melFilterbank[i][j] = (rightHz - hz) / (rightHz - centerHz);
            }
        }
    }
}

VoiceActivityDetector::~VoiceActivityDetector() = default;

VoiceActivityDetector::VoiceActivityDetector(VoiceActivityDetector&&) noexcept = default;
VoiceActivityDetector& VoiceActivityDetector::operator=(VoiceActivityDetector&&) noexcept = default;

bool VoiceActivityDetector::loadModel(const std::string& modelPath) {
#ifdef USE_ONNX_RUNTIME
    try {
        m_impl->sessionOptions.SetIntraOpNumThreads(1);
        m_impl->sessionOptions.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        
        m_impl->session = std::make_unique<Ort::Session>(
            m_impl->env, modelPath.c_str(), m_impl->sessionOptions
        );
        m_impl->modelLoaded = true;
        return true;
    } catch (const std::exception& e) {
        m_impl->modelLoaded = false;
        return false;
    }
#else
    // Stub implementation
    m_impl->modelLoaded = true;
    return true;
#endif
}

bool VoiceActivityDetector::isModelLoaded() const {
    return m_impl->modelLoaded;
}

std::vector<float> VoiceActivityDetector::computeMelSpectrogram(const float* audioData, size_t numSamples) {
    const int numBins = m_impl->nFft / 2 + 1;
    const int numFrames = (numSamples - m_impl->nFft) / m_impl->hopLength + 1;
    
    if (numFrames < m_impl->contextFrames) {
        return std::vector<float>(m_impl->nMels * m_impl->contextFrames, 0.0f);
    }
    
    // Compute STFT magnitudes
    std::vector<std::vector<float>> magnitudes(numFrames, std::vector<float>(numBins, 0.0f));
    
    // Hann window
    std::vector<float> window(m_impl->nFft);
    for (int i = 0; i < m_impl->nFft; ++i) {
        window[i] = 0.5f * (1.0f - std::cos(2.0f * M_PI * i / (m_impl->nFft - 1)));
    }
    
    for (int frame = 0; frame < numFrames; ++frame) {
        int start = frame * m_impl->hopLength;
        
        // Apply window and compute FFT (simplified DFT for real input)
        for (int k = 0; k < numBins; ++k) {
            float real = 0.0f, imag = 0.0f;
            for (int n = 0; n < m_impl->nFft; ++n) {
                float sample = audioData[start + n] * window[n];
                float angle = -2.0f * M_PI * k * n / m_impl->nFft;
                real += sample * std::cos(angle);
                imag += sample * std::sin(angle);
            }
            magnitudes[frame][k] = std::sqrt(real * real + imag * imag);
        }
    }
    
    // Apply mel filterbank
    std::vector<std::vector<float>> melSpec(numFrames, std::vector<float>(m_impl->nMels, 0.0f));
    for (int frame = 0; frame < numFrames; ++frame) {
        for (int mel = 0; mel < m_impl->nMels; ++mel) {
            float sum = 0.0f;
            for (int bin = 0; bin < numBins; ++bin) {
                sum += magnitudes[frame][bin] * m_impl->melFilterbank[mel][bin];
            }
            melSpec[frame][mel] = std::log(sum + 1e-9f);
        }
    }
    
    // Extract center frames with context
    int centerFrame = numFrames / 2;
    int halfCtx = m_impl->contextFrames / 2;
    
    std::vector<float> output(m_impl->nMels * m_impl->contextFrames);
    for (int i = 0; i < m_impl->contextFrames; ++i) {
        int frameIdx = std::max(0, std::min(numFrames - 1, centerFrame - halfCtx + i));
        for (int mel = 0; mel < m_impl->nMels; ++mel) {
            output[mel * m_impl->contextFrames + i] = melSpec[frameIdx][mel];
        }
    }
    
    return output;
}

float VoiceActivityDetector::runInference(const std::vector<float>& melFrames) {
#ifdef USE_ONNX_RUNTIME
    if (!m_impl->modelLoaded || !m_impl->session) {
        return 0.0f;
    }
    
    std::array<int64_t, 3> inputShape = {1, m_impl->nMels, m_impl->contextFrames};
    
    auto inputTensor = Ort::Value::CreateTensor<float>(
        m_impl->memoryInfo,
        const_cast<float*>(melFrames.data()),
        melFrames.size(),
        inputShape.data(),
        inputShape.size()
    );
    
    const char* inputNames[] = {"mel_frames"};
    const char* outputNames[] = {"speech_probability"};
    
    auto outputTensors = m_impl->session->Run(
        Ort::RunOptions{nullptr},
        inputNames, &inputTensor, 1,
        outputNames, 1
    );
    
    float* output = outputTensors[0].GetTensorMutableData<float>();
    return output[0];
#else
    // Stub: simple energy-based VAD
    float energy = 0.0f;
    for (float val : melFrames) {
        energy += std::exp(val);
    }
    energy /= melFrames.size();
    return energy > 0.1f ? 0.8f : 0.2f;
#endif
}

bool VoiceActivityDetector::detect(const float* audioData, size_t numSamples) {
    return getSpeechProbability(audioData, numSamples) >= m_impl->threshold;
}

float VoiceActivityDetector::getSpeechProbability(const float* audioData, size_t numSamples) {
    auto melFrames = computeMelSpectrogram(audioData, numSamples);
    float prob = runInference(melFrames);
    
    // Apply smoothing
    m_impl->probabilityHistory.push_back(prob);
    if (m_impl->probabilityHistory.size() > static_cast<size_t>(m_impl->smoothingWindow)) {
        m_impl->probabilityHistory.pop_front();
    }
    
    float smoothedProb = 0.0f;
    for (float p : m_impl->probabilityHistory) {
        smoothedProb += p;
    }
    smoothedProb /= m_impl->probabilityHistory.size();
    
    return smoothedProb;
}

std::vector<VoiceActivityDetector::SpeechSegment> VoiceActivityDetector::getSegments(
    const float* audioData, 
    size_t numSamples,
    int sampleRate
) {
    auto results = processFrames(audioData, numSamples, sampleRate);
    
    std::vector<SpeechSegment> segments;
    
    bool inSpeech = false;
    double segmentStart = 0.0;
    float probSum = 0.0f;
    int probCount = 0;
    
    double minSpeechDuration = m_impl->minSpeechDurationMs / 1000.0;
    double minSilenceDuration = m_impl->minSilenceDurationMs / 1000.0;
    double lastSpeechEnd = 0.0;
    
    for (const auto& result : results) {
        if (result.isSpeech) {
            if (!inSpeech) {
                // Check if we should merge with previous segment
                if (!segments.empty() && 
                    (result.startTime - lastSpeechEnd) < minSilenceDuration) {
                    // Merge: extend previous segment
                    inSpeech = true;
                    probSum = segments.back().avgProbability;
                    probCount = 1;
                    segments.pop_back();
                    segmentStart = segments.empty() ? result.startTime : segments.back().endTime;
                } else {
                    inSpeech = true;
                    segmentStart = result.startTime;
                    probSum = 0.0f;
                    probCount = 0;
                }
            }
            probSum += result.probability;
            probCount++;
        } else {
            if (inSpeech) {
                double duration = result.startTime - segmentStart;
                if (duration >= minSpeechDuration) {
                    segments.push_back({
                        segmentStart,
                        result.startTime,
                        probSum / probCount
                    });
                    lastSpeechEnd = result.startTime;
                }
                inSpeech = false;
            }
        }
    }
    
    // Handle last segment
    if (inSpeech && !results.empty()) {
        double duration = results.back().endTime - segmentStart;
        if (duration >= minSpeechDuration) {
            segments.push_back({
                segmentStart,
                results.back().endTime,
                probSum / probCount
            });
        }
    }
    
    return segments;
}

std::vector<VoiceActivityDetector::VADResult> VoiceActivityDetector::processFrames(
    const float* audioData,
    size_t numSamples,
    int sampleRate
) {
    std::vector<VADResult> results;
    
    // Process in frames
    const int frameSize = m_impl->nFft;
    const int hopSize = m_impl->hopLength;
    
    reset();  // Clear smoothing buffer
    
    for (size_t i = 0; i + frameSize <= numSamples; i += hopSize) {
        float prob = getSpeechProbability(audioData + i, frameSize);
        
        double startTime = static_cast<double>(i) / sampleRate;
        double endTime = static_cast<double>(i + frameSize) / sampleRate;
        
        results.push_back({
            prob >= m_impl->threshold,
            prob,
            startTime,
            endTime
        });
    }
    
    return results;
}

void VoiceActivityDetector::setThreshold(float threshold) {
    m_impl->threshold = std::max(0.0f, std::min(1.0f, threshold));
}

float VoiceActivityDetector::getThreshold() const {
    return m_impl->threshold;
}

void VoiceActivityDetector::setSmoothingWindow(int windowSize) {
    m_impl->smoothingWindow = std::max(1, windowSize);
}

void VoiceActivityDetector::setMinSpeechDuration(int durationMs) {
    m_impl->minSpeechDurationMs = std::max(0, durationMs);
}

void VoiceActivityDetector::setMinSilenceDuration(int durationMs) {
    m_impl->minSilenceDurationMs = std::max(0, durationMs);
}

void VoiceActivityDetector::reset() {
    m_impl->probabilityHistory.clear();
}

} // namespace AudioAI

