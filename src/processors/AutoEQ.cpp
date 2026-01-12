/**
 * @file AutoEQ.cpp
 * @brief AI-powered automatic EQ implementation
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#include "AudioAI/processors/AutoEQ.h"
#include "AudioAI/ai/InferenceEngine.h"
#include "AudioAI/dsp/spectral/MelSpectrogram.h"
#include "AudioAI/dsp/filters/Biquad.h"
#include <cmath>
#include <algorithm>
#include <numeric>

namespace AudioAI {

// ============================================================================
// Constants
// ============================================================================

// Standard 10-band EQ frequencies
static const float EQ_FREQUENCIES[] = {
    31.0f, 62.0f, 125.0f, 250.0f, 500.0f,
    1000.0f, 2000.0f, 4000.0f, 8000.0f, 16000.0f
};

static const size_t NUM_BANDS = 10;

// ============================================================================
// AutoEQ Implementation
// ============================================================================

class AutoEQ::Impl {
public:
    size_t sampleRate;
    AutoEQProfile currentProfile = AutoEQProfile::Flat;
    
    std::unique_ptr<InferenceEngine> model;
    std::unique_ptr<MelSpectrogram> melSpec;
    
    std::vector<Biquad> filters;
    std::vector<float> gains;  // dB values for each band
    
    // Analysis buffers
    std::vector<float> melBuffer;
    std::vector<float> spectralFeatures;
    
    bool modelLoaded = false;
    float strength = 1.0f;
    
    Impl(size_t sampleRate)
        : sampleRate(sampleRate)
        , melSpec(std::make_unique<MelSpectrogram>(sampleRate, 2048, 512, 80))
        , filters(NUM_BANDS)
        , gains(NUM_BANDS, 0.0f)
        , melBuffer(80)
        , spectralFeatures(160)  // mean + std of 80 mels
    {
        // Initialize filters at unity gain
        for (size_t i = 0; i < NUM_BANDS; ++i) {
            filters[i].setPeakEQ(EQ_FREQUENCIES[i], 1.0f, 0.0f, 
                                static_cast<float>(sampleRate));
        }
    }
    
    void updateFilters() {
        for (size_t i = 0; i < NUM_BANDS; ++i) {
            float gain = gains[i] * strength;
            filters[i].setPeakEQ(EQ_FREQUENCIES[i], 1.0f, gain,
                                static_cast<float>(sampleRate));
        }
    }
    
    void applyProfile(AutoEQProfile profile) {
        currentProfile = profile;
        
        // Preset EQ curves for different profiles
        switch (profile) {
            case AutoEQProfile::Flat:
                std::fill(gains.begin(), gains.end(), 0.0f);
                break;
                
            case AutoEQProfile::VoiceEnhance:
                // Boost presence and clarity for voice
                gains = {-2, -1, 0, 2, 3, 4, 3, 2, 0, -2};
                break;
                
            case AutoEQProfile::Podcast:
                // Warm, clear voice for podcasts
                gains = {-3, -1, 1, 2, 2, 3, 2, 1, 0, -2};
                break;
                
            case AutoEQProfile::Music:
                // Balanced for music
                gains = {2, 1, 0, 0, 0, 0, 0, 1, 2, 2};
                break;
                
            case AutoEQProfile::Voiceover:
                // Professional voiceover
                gains = {-4, -2, 0, 1, 2, 3, 2, 1, -1, -3};
                break;
                
            case AutoEQProfile::Broadcast:
                // Broadcast/radio style
                gains = {-2, 0, 1, 2, 2, 3, 2, 1, 0, -1};
                break;
                
            case AutoEQProfile::Warm:
                // Warm, bass-heavy
                gains = {3, 2, 1, 0, -1, -1, 0, 0, 0, 0};
                break;
                
            case AutoEQProfile::Bright:
                // Bright, treble-heavy
                gains = {-1, 0, 0, 0, 1, 2, 3, 3, 2, 1};
                break;
                
            default:
                std::fill(gains.begin(), gains.end(), 0.0f);
                break;
        }
        
        updateFilters();
    }
};

AutoEQ::AutoEQ(size_t sampleRate)
    : pImpl(std::make_unique<Impl>(sampleRate))
{
}

AutoEQ::~AutoEQ() = default;
AutoEQ::AutoEQ(AutoEQ&&) noexcept = default;
AutoEQ& AutoEQ::operator=(AutoEQ&&) noexcept = default;

Result AutoEQ::loadModel(const std::string& modelPath) {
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

void AutoEQ::setProfile(AutoEQProfile profile) {
    pImpl->applyProfile(profile);
}

AutoEQProfile AutoEQ::getProfile() const {
    return pImpl->currentProfile;
}

void AutoEQ::setBandGain(size_t band, float gainDb) {
    if (band < NUM_BANDS) {
        pImpl->gains[band] = std::clamp(gainDb, -12.0f, 12.0f);
        pImpl->updateFilters();
        pImpl->currentProfile = AutoEQProfile::Custom;
    }
}

float AutoEQ::getBandGain(size_t band) const {
    if (band < NUM_BANDS) {
        return pImpl->gains[band];
    }
    return 0.0f;
}

void AutoEQ::setStrength(float strength) {
    pImpl->strength = std::clamp(strength, 0.0f, 2.0f);
    pImpl->updateFilters();
}

float AutoEQ::getStrength() const {
    return pImpl->strength;
}

void AutoEQ::analyze(const AudioBuffer& input) {
    // Analyze input spectrum and predict optimal EQ
    // This would use the AI model if loaded
    
    if (!pImpl->modelLoaded) {
        // Without model, just analyze and suggest basic corrections
        return;
    }
    
    // Run AI inference to get predicted EQ curve
    // (Implementation depends on model architecture)
}

void AutoEQ::process(const AudioBuffer& input, AudioBuffer& output) {
    size_t numSamples = input.getNumSamples();
    size_t numChannels = std::min(input.getNumChannels(), output.getNumChannels());
    
    for (size_t ch = 0; ch < numChannels; ++ch) {
        const float* in = input.getReadPointer(ch);
        float* out = output.getWritePointer(ch);
        
        // Copy input to output first
        std::copy(in, in + numSamples, out);
        
        // Apply each EQ band
        for (auto& filter : pImpl->filters) {
            filter.process(out, out, numSamples);
        }
    }
}

void AutoEQ::processBlock(const float* input, float* output, size_t numSamples) {
    std::copy(input, input + numSamples, output);
    
    for (auto& filter : pImpl->filters) {
        filter.process(output, output, numSamples);
    }
}

void AutoEQ::reset() {
    for (auto& filter : pImpl->filters) {
        filter.reset();
    }
    pImpl->melSpec->reset();
}

size_t AutoEQ::getNumBands() const {
    return NUM_BANDS;
}

float AutoEQ::getBandFrequency(size_t band) const {
    if (band < NUM_BANDS) {
        return EQ_FREQUENCIES[band];
    }
    return 0.0f;
}

} // namespace AudioAI



