/**
 * @file BeatDetector.cpp
 * @brief Beat and BPM detection implementation
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#include "AudioAI/processors/BeatDetector.h"
#include "AudioAI/ai/InferenceEngine.h"
#include "AudioAI/dsp/spectral/STFT.h"
#include "AudioAI/dsp/spectral/MelSpectrogram.h"
#include <cmath>
#include <algorithm>
#include <numeric>

namespace AudioAI {

// ============================================================================
// BeatDetector Implementation
// ============================================================================

class BeatDetector::Impl {
public:
    size_t sampleRate;
    BeatDetectionMode mode = BeatDetectionMode::Hybrid;
    
    std::unique_ptr<InferenceEngine> model;
    std::unique_ptr<STFT> stft;
    std::unique_ptr<MelSpectrogram> melSpec;
    
    // Detection state
    std::vector<float> onsetFunction;
    std::vector<float> previousSpectrum;
    std::vector<float> currentSpectrum;
    std::vector<Beat> detectedBeats;
    TempoEstimate currentTempo;
    
    // Parameters
    float onsetThreshold = 0.5f;
    float minBpm = 60.0f;
    float maxBpm = 200.0f;
    
    bool modelLoaded = false;
    
    Impl(size_t sampleRate)
        : sampleRate(sampleRate)
        , stft(std::make_unique<STFT>(2048, 512))
        , melSpec(std::make_unique<MelSpectrogram>(sampleRate, 2048, 512, 80))
        , previousSpectrum(1025, 0.0f)
        , currentSpectrum(1025, 0.0f)
    {
        currentTempo.bpm = 120.0f;
        currentTempo.confidence = 0.0f;
    }
    
    // Compute spectral flux (onset detection function)
    float computeSpectralFlux(const Complex* spectrum, size_t numBins) {
        float flux = 0.0f;
        
        for (size_t i = 0; i < numBins; ++i) {
            float mag = std::sqrt(spectrum[i].real() * spectrum[i].real() +
                                  spectrum[i].imag() * spectrum[i].imag());
            currentSpectrum[i] = mag;
            
            // Half-wave rectified difference
            float diff = mag - previousSpectrum[i];
            if (diff > 0) {
                flux += diff;
            }
        }
        
        // Update previous spectrum
        std::copy(currentSpectrum.begin(), currentSpectrum.end(),
                  previousSpectrum.begin());
        
        return flux;
    }
    
    // Autocorrelation-based tempo estimation
    float estimateTempo(const std::vector<float>& onset) {
        if (onset.size() < 100) return 120.0f;
        
        size_t minLag = static_cast<size_t>(60.0 * sampleRate / (maxBpm * 512));
        size_t maxLag = static_cast<size_t>(60.0 * sampleRate / (minBpm * 512));
        maxLag = std::min(maxLag, onset.size() / 2);
        
        float maxCorr = 0.0f;
        size_t bestLag = minLag;
        
        for (size_t lag = minLag; lag <= maxLag; ++lag) {
            float corr = 0.0f;
            size_t count = 0;
            
            for (size_t i = 0; i < onset.size() - lag; ++i) {
                corr += onset[i] * onset[i + lag];
                count++;
            }
            
            if (count > 0) corr /= count;
            
            if (corr > maxCorr) {
                maxCorr = corr;
                bestLag = lag;
            }
        }
        
        // Convert lag to BPM
        float bpm = 60.0f * sampleRate / (bestLag * 512.0f);
        return bpm;
    }
};

BeatDetector::BeatDetector(size_t sampleRate)
    : pImpl(std::make_unique<Impl>(sampleRate))
{
}

BeatDetector::~BeatDetector() = default;
BeatDetector::BeatDetector(BeatDetector&&) noexcept = default;
BeatDetector& BeatDetector::operator=(BeatDetector&&) noexcept = default;

Result BeatDetector::loadModel(const std::string& modelPath) {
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

void BeatDetector::setMode(BeatDetectionMode mode) {
    pImpl->mode = mode;
}

BeatDetectionMode BeatDetector::getMode() const {
    return pImpl->mode;
}

void BeatDetector::analyze(const AudioBuffer& input) {
    pImpl->onsetFunction.clear();
    pImpl->detectedBeats.clear();
    
    const float* data = input.getReadPointer(0);
    size_t numSamples = input.getNumSamples();
    
    // Compute onset function using STFT
    pImpl->stft->analyze(data, numSamples, 
        [this](const Complex* spectrum, size_t frame) {
            float flux = pImpl->computeSpectralFlux(spectrum, 1025);
            pImpl->onsetFunction.push_back(flux);
        });
    
    // Normalize onset function
    if (!pImpl->onsetFunction.empty()) {
        float maxVal = *std::max_element(pImpl->onsetFunction.begin(),
                                          pImpl->onsetFunction.end());
        if (maxVal > 0) {
            for (float& v : pImpl->onsetFunction) {
                v /= maxVal;
            }
        }
    }
    
    // Estimate tempo
    pImpl->currentTempo.bpm = pImpl->estimateTempo(pImpl->onsetFunction);
    pImpl->currentTempo.confidence = 0.7f;  // Placeholder confidence
    
    // Detect beats (peak picking on onset function)
    float threshold = pImpl->onsetThreshold;
    for (size_t i = 1; i < pImpl->onsetFunction.size() - 1; ++i) {
        if (pImpl->onsetFunction[i] > threshold &&
            pImpl->onsetFunction[i] > pImpl->onsetFunction[i-1] &&
            pImpl->onsetFunction[i] > pImpl->onsetFunction[i+1]) {
            
            Beat beat;
            beat.samplePosition = i * 512;  // hop size
            beat.timeSeconds = static_cast<double>(beat.samplePosition) / pImpl->sampleRate;
            beat.strength = pImpl->onsetFunction[i];
            beat.isDownbeat = false;  // Would need more analysis
            beat.beatInMeasure = 0;
            
            pImpl->detectedBeats.push_back(beat);
        }
    }
}

TempoEstimate BeatDetector::getTempo() const {
    return pImpl->currentTempo;
}

const std::vector<Beat>& BeatDetector::getBeats() const {
    return pImpl->detectedBeats;
}

float BeatDetector::processRealtime(const float* input, size_t numSamples) {
    // Real-time onset detection
    float maxOnset = 0.0f;
    
    AudioBuffer buf(const_cast<float*>(input), 1, numSamples);
    pImpl->stft->analyze(input, numSamples,
        [this, &maxOnset](const Complex* spectrum, size_t frame) {
            float flux = pImpl->computeSpectralFlux(spectrum, 1025);
            maxOnset = std::max(maxOnset, flux);
        });
    
    return maxOnset;
}

void BeatDetector::reset() {
    pImpl->stft->reset();
    pImpl->melSpec->reset();
    pImpl->onsetFunction.clear();
    pImpl->detectedBeats.clear();
    std::fill(pImpl->previousSpectrum.begin(), pImpl->previousSpectrum.end(), 0.0f);
    std::fill(pImpl->currentSpectrum.begin(), pImpl->currentSpectrum.end(), 0.0f);
}

void BeatDetector::setTempoRange(float minBpm, float maxBpm) {
    pImpl->minBpm = std::clamp(minBpm, 30.0f, 300.0f);
    pImpl->maxBpm = std::clamp(maxBpm, 30.0f, 300.0f);
}

void BeatDetector::setSensitivity(float sensitivity) {
    pImpl->onsetThreshold = 1.0f - std::clamp(sensitivity, 0.0f, 1.0f);
}

} // namespace AudioAI



