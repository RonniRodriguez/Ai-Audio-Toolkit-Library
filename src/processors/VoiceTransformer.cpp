/**
 * @file VoiceTransformer.cpp
 * @brief AI-powered voice transformation implementation
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#include "AudioAI/processors/VoiceTransformer.h"
#include "AudioAI/ai/InferenceEngine.h"
#include "AudioAI/dsp/spectral/STFT.h"
#include "AudioAI/dsp/spectral/MelSpectrogram.h"
#include <cmath>
#include <algorithm>

namespace AudioAI {

// ============================================================================
// VoiceTransformer Implementation
// ============================================================================

class VoiceTransformer::Impl {
public:
    VoiceTransformParams params;
    VoicePreset currentPreset = VoicePreset::None;
    
    std::unique_ptr<InferenceEngine> model;
    std::unique_ptr<STFT> stft;
    std::unique_ptr<MelSpectrogram> melSpec;
    
    size_t sampleRate = 16000;
    size_t fftSize = 1024;
    size_t hopSize = 256;
    size_t numMels = 80;
    
    std::vector<float> inputBuffer;
    std::vector<float> outputBuffer;
    std::vector<Complex> spectrum;
    std::vector<float> melBuffer;
    
    bool modelLoaded = false;
    
    Impl(size_t sampleRate)
        : sampleRate(sampleRate)
        , stft(std::make_unique<STFT>(fftSize, hopSize))
        , melSpec(std::make_unique<MelSpectrogram>(sampleRate, fftSize, hopSize, numMels))
        , inputBuffer(fftSize, 0.0f)
        , outputBuffer(fftSize, 0.0f)
        , spectrum(fftSize / 2 + 1)
        , melBuffer(numMels)
    {
    }
    
    void applyPreset(VoicePreset preset) {
        currentPreset = preset;

        // Start from defaults so each preset is self-contained
        params = VoiceTransformParams();

        switch (preset) {
            case VoicePreset::Robot:
                params.pitchShiftSemitones = 0;
                params.preserveFormants = false;
                params.breathiness = 0.0f;
                break;
                
            case VoicePreset::Whisper:
                params.pitchShiftSemitones = 0;
                params.breathiness = 0.8f;
                params.brightness = -0.3f;
                break;
                
            case VoicePreset::DeepVoice:
                params.pitchShiftSemitones = -5;
                params.formantShiftSemitones = -2;
                params.warmth = 0.4f;
                break;
                
            case VoicePreset::HighVoice:
                params.pitchShiftSemitones = 5;
                params.formantShiftSemitones = 2;
                params.brightness = 0.3f;
                break;
                
            case VoicePreset::PhoneFilter:
                params.brightness = -0.5f;
                params.warmth = -0.5f;
                break;
                
            case VoicePreset::StudioMic:
                params.brightness = 0.2f;
                params.warmth = 0.1f;
                break;
                
            case VoicePreset::Chipmunk:
                params.pitchShiftSemitones = 12;
                params.preserveFormants = false;
                break;
                
            case VoicePreset::Monster:
                params.pitchShiftSemitones = -12;
                params.preserveFormants = false;
                params.warmth = 0.6f;
                break;

            case VoicePreset::Broadcast:
                params.brightness = 0.35f;
                params.warmth = 0.15f;
                params.formantShiftSemitones = -0.5f;
                break;

            case VoicePreset::Podcast:
                params.brightness = 0.1f;
                params.warmth = 0.25f;
                params.breathiness = 0.05f;
                break;

            case VoicePreset::Telephone:
                params.brightness = -0.6f;
                params.warmth = -0.5f;
                params.preserveFormants = false;
                break;

            case VoicePreset::Airy:
                params.breathiness = 0.5f;
                params.brightness = 0.3f;
                params.formantShiftSemitones = 0.5f;
                break;

            case VoicePreset::Narrator:
                params.pitchShiftSemitones = -2.0f;
                params.formantShiftSemitones = -1.0f;
                params.warmth = 0.3f;
                params.brightness = 0.1f;
                break;

            default:
                params = VoiceTransformParams();
                break;
        }
    }
};

VoiceTransformer::VoiceTransformer(size_t sampleRate)
    : pImpl(std::make_unique<Impl>(sampleRate))
{
}

VoiceTransformer::~VoiceTransformer() = default;
VoiceTransformer::VoiceTransformer(VoiceTransformer&&) noexcept = default;
VoiceTransformer& VoiceTransformer::operator=(VoiceTransformer&&) noexcept = default;

Result VoiceTransformer::loadModel(const std::string& modelPath) {
    try {
        pImpl->model = std::make_unique<InferenceEngine>();
        auto result = pImpl->model->loadModel(modelPath);
        if (result.isOk()) {
            pImpl->modelLoaded = true;
        }
        return result;
    } catch (const std::exception& e) {
        return Result::error(e.what());
    }
}

void VoiceTransformer::setPreset(VoicePreset preset) {
    pImpl->applyPreset(preset);
}

VoicePreset VoiceTransformer::getPreset() const {
    return pImpl->currentPreset;
}

void VoiceTransformer::setParams(const VoiceTransformParams& params) {
    pImpl->params = params;
    pImpl->currentPreset = VoicePreset::Custom;
}

const VoiceTransformParams& VoiceTransformer::getParams() const {
    return pImpl->params;
}

void VoiceTransformer::process(const AudioBuffer& input, AudioBuffer& output) {
    if (input.getNumSamples() == 0) return;
    
    const float* in = input.getReadPointer(0);
    float* out = output.getWritePointer(0);
    size_t numSamples = input.getNumSamples();
    
    // Simple DSP-based pitch shifting (without AI model)
    // For full quality, the AI model would be used
    
    float pitchRatio = std::pow(2.0f, pImpl->params.pitchShiftSemitones / 12.0f);
    
    // Simple time-domain pitch shifting using interpolation
    for (size_t i = 0; i < numSamples; ++i) {
        float readPos = i * pitchRatio;
        size_t idx0 = static_cast<size_t>(readPos);
        size_t idx1 = idx0 + 1;
        float frac = readPos - idx0;
        
        float sample = 0.0f;
        if (idx1 < numSamples) {
            sample = in[idx0] * (1.0f - frac) + in[idx1] * frac;
        } else if (idx0 < numSamples) {
            sample = in[idx0];
        }
        
        out[i] = sample;
    }
    
    // Apply brightness/warmth (simple EQ)
    // This is a simplified implementation
    if (std::abs(pImpl->params.brightness) > 0.01f || 
        std::abs(pImpl->params.warmth) > 0.01f) {
        // Simple high-shelf and low-shelf approximation
        float prevSample = 0.0f;
        for (size_t i = 0; i < numSamples; ++i) {
            float highPass = out[i] - prevSample;
            prevSample = out[i];
            
            out[i] = out[i] + highPass * pImpl->params.brightness * 0.5f;
            out[i] = out[i] * (1.0f + pImpl->params.warmth * 0.3f);
        }
    }
}

void VoiceTransformer::processBlock(const float* input, float* output, size_t numSamples) {
    AudioBuffer inBuf(const_cast<float*>(input), 1, numSamples);
    AudioBuffer outBuf(output, 1, numSamples);
    process(inBuf, outBuf);
}

void VoiceTransformer::reset() {
    pImpl->stft->reset();
    pImpl->melSpec->reset();
    std::fill(pImpl->inputBuffer.begin(), pImpl->inputBuffer.end(), 0.0f);
    std::fill(pImpl->outputBuffer.begin(), pImpl->outputBuffer.end(), 0.0f);
}

size_t VoiceTransformer::getLatencySamples() const {
    return pImpl->fftSize;
}

} // namespace AudioAI



