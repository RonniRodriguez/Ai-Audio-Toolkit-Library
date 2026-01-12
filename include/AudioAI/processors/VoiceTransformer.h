/**
 * @file VoiceTransformer.h
 * @brief AI-powered voice transformation
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#ifndef AUDIOAI_VOICETRANSFORMER_H
#define AUDIOAI_VOICETRANSFORMER_H

#include "AudioAI/Common.h"
#include "AudioAI/util/AudioBuffer.h"
#include <memory>
#include <string>

namespace AudioAI {

enum class VoicePreset {
    None,
    Robot,
    Whisper,
    DeepVoice,
    HighVoice,
    PhoneFilter,
    StudioMic,
    Chipmunk,
    Monster,
    Echo,
    Alien,
    // New vocal-focused presets
    Broadcast,      // brighter, present
    Podcast,        // warm with light presence
    Telephone,      // band-limited telephony vibe
    Airy,           // subtle high lift and breathiness
    Narrator,       // mild formant drop, warmth
    Custom
};

struct VoiceTransformParams {
    float pitchShiftSemitones = 0.0f;
    bool preserveFormants = true;
    float formantShiftSemitones = 0.0f;
    float brightness = 0.0f;
    float warmth = 0.0f;
    float breathiness = 0.0f;
};

class AUDIOAI_API VoiceTransformer {
public:
    VoiceTransformer(size_t sampleRate = 16000);
    ~VoiceTransformer();
    VoiceTransformer(VoiceTransformer&&) noexcept;
    VoiceTransformer& operator=(VoiceTransformer&&) noexcept;
    
    Result loadModel(const std::string& modelPath);
    
    void setPreset(VoicePreset preset);
    VoicePreset getPreset() const;
    void setParams(const VoiceTransformParams& params);
    const VoiceTransformParams& getParams() const;
    
    void process(const AudioBuffer& input, AudioBuffer& output);
    void processBlock(const float* input, float* output, size_t numSamples);
    
    void reset();
    size_t getLatencySamples() const;
    
private:
    class Impl;
    std::unique_ptr<Impl> pImpl;
};

} // namespace AudioAI

#endif // AUDIOAI_VOICETRANSFORMER_H
