/**
 * @file AutoEQ.h
 * @brief AI-powered automatic EQ
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#ifndef AUDIOAI_AUTOEQ_H
#define AUDIOAI_AUTOEQ_H

#include "AudioAI/Common.h"
#include "AudioAI/util/AudioBuffer.h"
#include <memory>
#include <string>

namespace AudioAI {

enum class AutoEQProfile {
    Flat, VoiceEnhance, Podcast, Music, Voiceover, Broadcast, Warm, Bright, Custom
};

class AUDIOAI_API AutoEQ {
public:
    AutoEQ(size_t sampleRate = 44100);
    ~AutoEQ();
    AutoEQ(AutoEQ&&) noexcept;
    AutoEQ& operator=(AutoEQ&&) noexcept;
    
    Result loadModel(const std::string& modelPath);
    
    void setProfile(AutoEQProfile profile);
    AutoEQProfile getProfile() const;
    
    void setBandGain(size_t band, float gainDb);
    float getBandGain(size_t band) const;
    void setStrength(float strength);
    float getStrength() const;
    
    void analyze(const AudioBuffer& input);
    void process(const AudioBuffer& input, AudioBuffer& output);
    void processBlock(const float* input, float* output, size_t numSamples);
    
    void reset();
    size_t getNumBands() const;
    float getBandFrequency(size_t band) const;
    
private:
    class Impl;
    std::unique_ptr<Impl> pImpl;
};

} // namespace AudioAI

#endif // AUDIOAI_AUTOEQ_H
