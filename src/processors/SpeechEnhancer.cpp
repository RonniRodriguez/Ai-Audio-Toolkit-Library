/**
 * @file SpeechEnhancer.cpp
 * @brief AI-powered speech enhancement (dereverberation) implementation
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#include "AudioAI/processors/SpeechEnhancer.h"
#include "AudioAI/ai/InferenceEngine.h"
#include "AudioAI/dsp/spectral/STFT.h"
#include "AudioAI/dsp/spectral/MelSpectrogram.h"
#include "AudioAI/util/Logger.h"
#include <cmath>
#include <algorithm>
#include <numeric>

namespace AudioAI {

// ============================================================================
// Implementation
// ============================================================================

class SpeechEnhancer::Impl {
public:
    SpeechEnhancerParams params;
    SpeechEnhancementMode mode = SpeechEnhancementMode::Normal;
    
    std::unique_ptr<InferenceEngine> model;
    std::unique_ptr<STFT> stft;
    std::unique_ptr<MelSpectrogram> melSpec;
    
    size_t sampleRate = 16000;
    size_t fftSize = 512;
    size_t hopSize = 160;
    size_t numMels = 80;
    
    // Buffers
    std::vector<float> inputBuffer;
    std::vector<float> outputBuffer;
    std::vector<float> overlapBuffer;
    std::vector<Complex> spectrum;
    std::vector<float> magnitudes;
    std::vector<float> phases;
    std::vector<float> melBuffer;
    std::vector<float> enhancedMel;
    std::vector<float> prevFrame;
    
    // Analysis
    float estimatedRT60 = 0.0f;
    float reverbLevel = -60.0f;
    std::vector<float> reverbHistory;
    
    size_t inputIndex = 0;
    size_t outputIndex = 0;
    bool modelLoaded = false;
    
    Impl(size_t sr)
        : sampleRate(sr)
        , inputBuffer(fftSize, 0.0f)
        , outputBuffer(fftSize * 2, 0.0f)
        , overlapBuffer(hopSize, 0.0f)
        , spectrum(fftSize / 2 + 1)
        , magnitudes(fftSize / 2 + 1)
        , phases(fftSize / 2 + 1)
        , melBuffer(numMels)
        , enhancedMel(numMels)
        , prevFrame(numMels, 0.0f)
        , reverbHistory(10, 0.0f)
    {
        stft = std::make_unique<STFT>(fftSize, hopSize);
        melSpec = std::make_unique<MelSpectrogram>(sr, fftSize, hopSize, numMels);
    }
    
    void applyMode(SpeechEnhancementMode newMode) {
        mode = newMode;
        
        switch (mode) {
            case SpeechEnhancementMode::Off:
                params.strength = 0.0f;
                break;
            case SpeechEnhancementMode::Light:
                params.strength = 0.3f;
                params.preserveTone = 0.9f;
                break;
            case SpeechEnhancementMode::Normal:
                params.strength = 0.6f;
                params.preserveTone = 0.8f;
                break;
            case SpeechEnhancementMode::Aggressive:
                params.strength = 0.85f;
                params.preserveTone = 0.6f;
                break;
            case SpeechEnhancementMode::Maximum:
                params.strength = 1.0f;
                params.preserveTone = 0.4f;
                break;
        }
    }
    
    void estimateReverb(const float* magnitudes, size_t numBins) {
        // Simple reverb estimation based on spectral decay
        float energy = 0.0f;
        float highFreqEnergy = 0.0f;
        
        for (size_t i = 0; i < numBins; ++i) {
            energy += magnitudes[i] * magnitudes[i];
            if (i > numBins / 2) {
                highFreqEnergy += magnitudes[i] * magnitudes[i];
            }
        }
        
        // High frequency ratio indicates reverb (reverb has more HF decay)
        float hfRatio = (energy > 1e-10f) ? highFreqEnergy / energy : 0.0f;
        
        // Update history
        reverbHistory.erase(reverbHistory.begin());
        reverbHistory.push_back(hfRatio);
        
        // Average for stability
        float avgRatio = std::accumulate(reverbHistory.begin(), 
                                          reverbHistory.end(), 0.0f) / reverbHistory.size();
        
        // Convert to dB estimate
        reverbLevel = 20.0f * std::log10(avgRatio + 1e-10f);
        
        // Rough RT60 estimate (very approximate)
        estimatedRT60 = std::max(0.1f, std::min(2.0f, 0.5f + avgRatio * 2.0f));
    }
};

// ============================================================================
// Public Interface
// ============================================================================

SpeechEnhancer::SpeechEnhancer(size_t sampleRate)
    : pImpl(std::make_unique<Impl>(sampleRate))
{
}

SpeechEnhancer::~SpeechEnhancer() = default;
SpeechEnhancer::SpeechEnhancer(SpeechEnhancer&&) noexcept = default;
SpeechEnhancer& SpeechEnhancer::operator=(SpeechEnhancer&&) noexcept = default;

Result SpeechEnhancer::loadModel(const std::string& modelPath) {
    try {
        pImpl->model = std::make_unique<InferenceEngine>();
        auto result = pImpl->model->loadModel(modelPath);
        if (result.isOk()) {
            pImpl->modelLoaded = true;
            AUDIOAI_INFO("SpeechEnhancer model loaded: " + modelPath);
        }
        return result;
    } catch (const std::exception& e) {
        AUDIOAI_ERROR("Failed to load SpeechEnhancer model: " + std::string(e.what()));
        return Result::error(e.what());
    }
}

bool SpeechEnhancer::isReady() const {
    return pImpl->modelLoaded;
}

void SpeechEnhancer::setMode(SpeechEnhancementMode mode) {
    pImpl->applyMode(mode);
}

SpeechEnhancementMode SpeechEnhancer::getMode() const {
    return pImpl->mode;
}

void SpeechEnhancer::setParams(const SpeechEnhancerParams& params) {
    pImpl->params = params;
    pImpl->mode = SpeechEnhancementMode::Normal; // Custom params = normal mode
}

const SpeechEnhancerParams& SpeechEnhancer::getParams() const {
    return pImpl->params;
}

void SpeechEnhancer::setStrength(float strength) {
    pImpl->params.strength = std::clamp(strength, 0.0f, 1.0f);
}

float SpeechEnhancer::getStrength() const {
    return pImpl->params.strength;
}

void SpeechEnhancer::setMix(float mix) {
    pImpl->params.dryWetMix = std::clamp(mix, 0.0f, 1.0f);
}

float SpeechEnhancer::getMix() const {
    return pImpl->params.dryWetMix;
}

void SpeechEnhancer::process(const AudioBuffer& input, AudioBuffer& output) {
    if (input.getNumSamples() == 0) return;
    
    const float* in = input.getReadPointer(0);
    float* out = output.getWritePointer(0);
    size_t numSamples = input.getNumSamples();
    
    processBlock(in, out, numSamples);
}

void SpeechEnhancer::processBlock(const float* input, float* output, size_t numSamples) {
    // Bypass if off
    if (pImpl->mode == SpeechEnhancementMode::Off || pImpl->params.strength < 0.01f) {
        if (input != output) {
            std::copy(input, input + numSamples, output);
        }
        return;
    }
    
    const float mix = pImpl->params.dryWetMix;
    const float strength = pImpl->params.strength;
    
    // Process frame by frame
    for (size_t i = 0; i < numSamples; ++i) {
        // Add to input buffer
        pImpl->inputBuffer[pImpl->inputIndex++] = input[i];
        
        // Process when we have a full frame
        if (pImpl->inputIndex >= pImpl->fftSize) {
            // Forward FFT
            pImpl->stft->forward(pImpl->inputBuffer.data(), pImpl->spectrum.data());
            
            // Get magnitudes and phases
            size_t numBins = pImpl->fftSize / 2 + 1;
            for (size_t j = 0; j < numBins; ++j) {
                pImpl->magnitudes[j] = std::abs(pImpl->spectrum[j]);
                pImpl->phases[j] = std::arg(pImpl->spectrum[j]);
            }
            
            // Estimate reverb characteristics
            pImpl->estimateReverb(pImpl->magnitudes.data(), numBins);
            
            // Compute mel spectrogram
            pImpl->melSpec->computeFrame(pImpl->magnitudes.data(), 
                                          pImpl->melBuffer.data(), true);
            
            // AI enhancement or DSP fallback
            if (pImpl->modelLoaded) {
                // Run neural network
                Tensor<float> inputTensor({1, 80, 1}, pImpl->melBuffer.data());
                Tensor<float> outputTensor = pImpl->model->run(inputTensor);
                
                // Copy enhanced mel
                std::copy(outputTensor.data(), 
                         outputTensor.data() + pImpl->numMels,
                         pImpl->enhancedMel.data());
            } else {
                // DSP fallback: simple spectral subtraction for reverb
                for (size_t j = 0; j < pImpl->numMels; ++j) {
                    // Estimate reverb component from temporal smoothing
                    float reverbEst = pImpl->prevFrame[j] * 0.3f;
                    float enhanced = pImpl->melBuffer[j] - reverbEst * strength;
                    pImpl->enhancedMel[j] = std::max(enhanced, pImpl->melBuffer[j] * 0.1f);
                }
            }
            
            // Blend with original based on strength and preserveTone
            float blendFactor = strength * (1.0f - pImpl->params.preserveTone * 0.5f);
            for (size_t j = 0; j < pImpl->numMels; ++j) {
                pImpl->enhancedMel[j] = pImpl->melBuffer[j] * (1.0f - blendFactor) +
                                        pImpl->enhancedMel[j] * blendFactor;
            }
            
            // Update previous frame
            std::copy(pImpl->melBuffer.begin(), pImpl->melBuffer.end(), 
                     pImpl->prevFrame.begin());
            
            // Convert back to linear spectrum (simplified - proper would use Griffin-Lim or vocoder)
            // For now, apply mel-domain gain to original spectrum
            for (size_t j = 0; j < numBins; ++j) {
                size_t melIdx = (j * pImpl->numMels) / numBins;
                float gain = (pImpl->melBuffer[melIdx] > -60.0f) ?
                    std::exp(pImpl->enhancedMel[melIdx]) / 
                    (std::exp(pImpl->melBuffer[melIdx]) + 1e-8f) : 1.0f;
                gain = std::clamp(gain, 0.1f, 2.0f);
                
                float newMag = pImpl->magnitudes[j] * gain;
                pImpl->spectrum[j] = std::polar(newMag, pImpl->phases[j]);
            }
            
            // Inverse FFT
            pImpl->stft->inverse(pImpl->spectrum.data(), 
                                 pImpl->outputBuffer.data() + pImpl->outputIndex);
            
            // Shift input buffer
            std::copy(pImpl->inputBuffer.begin() + pImpl->hopSize,
                     pImpl->inputBuffer.end(),
                     pImpl->inputBuffer.begin());
            pImpl->inputIndex = pImpl->fftSize - pImpl->hopSize;
            
            pImpl->outputIndex = (pImpl->outputIndex + pImpl->hopSize) % 
                                 (pImpl->fftSize * 2);
        }
        
        // Output with overlap-add and dry/wet mix
        size_t outIdx = (pImpl->outputIndex + i) % (pImpl->fftSize * 2);
        float wet = pImpl->outputBuffer[outIdx];
        output[i] = input[i] * (1.0f - mix) + wet * mix;
    }
}

void SpeechEnhancer::reset() {
    std::fill(pImpl->inputBuffer.begin(), pImpl->inputBuffer.end(), 0.0f);
    std::fill(pImpl->outputBuffer.begin(), pImpl->outputBuffer.end(), 0.0f);
    std::fill(pImpl->prevFrame.begin(), pImpl->prevFrame.end(), 0.0f);
    std::fill(pImpl->reverbHistory.begin(), pImpl->reverbHistory.end(), 0.0f);
    pImpl->inputIndex = 0;
    pImpl->outputIndex = 0;
    pImpl->estimatedRT60 = 0.0f;
    pImpl->reverbLevel = -60.0f;
    
    if (pImpl->stft) pImpl->stft->reset();
    if (pImpl->melSpec) pImpl->melSpec->reset();
}

size_t SpeechEnhancer::getLatencySamples() const {
    return pImpl->fftSize;
}

float SpeechEnhancer::getEstimatedRT60() const {
    return pImpl->estimatedRT60;
}

float SpeechEnhancer::getReverbLevel() const {
    return pImpl->reverbLevel;
}

} // namespace AudioAI

