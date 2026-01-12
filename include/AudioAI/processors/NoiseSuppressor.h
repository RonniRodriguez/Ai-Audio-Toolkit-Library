/**
 * @file NoiseSuppressor.h
 * @brief AI-powered noise reduction
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#ifndef AUDIOAI_NOISESUPPRESSOR_H
#define AUDIOAI_NOISESUPPRESSOR_H

#include "AudioAI/Common.h"
#include "AudioAI/util/AudioBuffer.h"
#include <memory>
#include <string>

namespace AudioAI {

struct NoiseSuppressorParams {
    float suppressionStrength = 1.0f;    // 0-1, amount of noise reduction
    float noiseFloor = -60.0f;           // dB, noise floor threshold
    float attackTime = 5.0f;             // ms, attack time
    float releaseTime = 50.0f;           // ms, release time
    bool adaptiveMode = true;            // Enable adaptive noise estimation
};

class AUDIOAI_API NoiseSuppressor {
public:
    NoiseSuppressor(size_t sampleRate = 16000);
    ~NoiseSuppressor();
    NoiseSuppressor(NoiseSuppressor&&) noexcept;
    NoiseSuppressor& operator=(NoiseSuppressor&&) noexcept;
    
    Result loadModel(const std::string& modelPath);
    bool isReady() const;
    
    void setParams(const NoiseSuppressorParams& params);
    const NoiseSuppressorParams& getParams() const;
    
    void process(const AudioBuffer& input, AudioBuffer& output);
    void processBlock(const float* input, float* output, size_t numSamples);
    
    void reset();
    size_t getLatencySamples() const;
    
private:
    class Impl;
    std::unique_ptr<Impl> pImpl;
};

} // namespace AudioAI

#endif // AUDIOAI_NOISESUPPRESSOR_H
