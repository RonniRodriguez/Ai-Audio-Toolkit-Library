/**
 * @file Resampler.cpp
 * @brief Sample rate conversion implementation
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#include "AudioAI/dsp/resampler/Resampler.h"
#include <cmath>
#include <algorithm>

namespace AudioAI {

// ============================================================================
// Helper Functions
// ============================================================================

namespace {

// Sinc function
float sinc(float x) {
    if (std::abs(x) < 1e-6f) return 1.0f;
    float pi_x = static_cast<float>(M_PI) * x;
    return std::sin(pi_x) / pi_x;
}

// Kaiser window
float kaiser(float n, float N, float beta) {
    if (n < 0 || n > N) return 0.0f;
    float x = 2.0f * n / N - 1.0f;
    float arg = beta * std::sqrt(1.0f - x * x);
    // Approximation of I0 (modified Bessel function)
    float sum = 1.0f;
    float term = 1.0f;
    for (int k = 1; k <= 20; ++k) {
        term *= (arg / (2.0f * k)) * (arg / (2.0f * k));
        sum += term;
    }
    float i0_arg = sum;
    
    // I0(beta)
    sum = 1.0f;
    term = 1.0f;
    for (int k = 1; k <= 20; ++k) {
        term *= (beta / (2.0f * k)) * (beta / (2.0f * k));
        sum += term;
    }
    float i0_beta = sum;
    
    return i0_arg / i0_beta;
}

} // anonymous namespace

// ============================================================================
// Resampler Implementation
// ============================================================================

class Resampler::Impl {
public:
    size_t sourceRate;
    size_t targetRate;
    Quality quality;
    
    // Polyphase filter
    size_t filterLength;
    size_t numPhases;
    std::vector<std::vector<float>> polyphaseFilter;
    
    // State
    std::vector<float> inputHistory;
    size_t historyLength;
    double phase;
    double phaseIncrement;
    
    Impl(size_t sourceRate, size_t targetRate, Quality quality)
        : sourceRate(sourceRate)
        , targetRate(targetRate)
        , quality(quality)
        , phase(0.0)
    {
        // Determine filter parameters based on quality
        switch (quality) {
            case Quality::Fast:
                filterLength = 16;
                numPhases = 32;
                break;
            case Quality::Good:
                filterLength = 32;
                numPhases = 64;
                break;
            case Quality::Best:
            default:
                filterLength = 64;
                numPhases = 128;
                break;
        }
        
        historyLength = filterLength;
        inputHistory.resize(historyLength, 0.0f);
        
        // Compute resampling ratio
        phaseIncrement = static_cast<double>(sourceRate) / targetRate;
        
        // Create polyphase filter
        createPolyphaseFilter();
    }
    
    void createPolyphaseFilter() {
        float cutoff = 0.45f * std::min(1.0f, static_cast<float>(targetRate) / sourceRate);
        float beta = 5.0f; // Kaiser window parameter
        
        polyphaseFilter.resize(numPhases);
        
        for (size_t p = 0; p < numPhases; ++p) {
            polyphaseFilter[p].resize(filterLength);
            float phaseOffset = static_cast<float>(p) / numPhases;
            
            for (size_t i = 0; i < filterLength; ++i) {
                float n = static_cast<float>(i) - filterLength / 2.0f + phaseOffset;
                float h = sinc(2.0f * cutoff * n) * 2.0f * cutoff;
                float w = kaiser(static_cast<float>(i), static_cast<float>(filterLength - 1), beta);
                polyphaseFilter[p][i] = h * w;
            }
        }
    }
};

Resampler::Resampler(size_t sourceRate, size_t targetRate, Quality quality)
    : pImpl(std::make_unique<Impl>(sourceRate, targetRate, quality))
{
}

Resampler::~Resampler() = default;
Resampler::Resampler(Resampler&&) noexcept = default;
Resampler& Resampler::operator=(Resampler&&) noexcept = default;

void Resampler::reset() {
    std::fill(pImpl->inputHistory.begin(), pImpl->inputHistory.end(), 0.0f);
    pImpl->phase = 0.0;
}

size_t Resampler::process(const float* input, size_t inputSamples,
                          float* output, size_t maxOutputSamples) {
    size_t outputWritten = 0;
    size_t inputRead = 0;
    
    while (outputWritten < maxOutputSamples) {
        // Read input samples as needed
        while (pImpl->phase >= 1.0 && inputRead < inputSamples) {
            // Shift history
            std::copy(pImpl->inputHistory.begin() + 1,
                     pImpl->inputHistory.end(),
                     pImpl->inputHistory.begin());
            pImpl->inputHistory.back() = input[inputRead++];
            pImpl->phase -= 1.0;
        }
        
        if (inputRead >= inputSamples && pImpl->phase >= 1.0) {
            break; // Need more input
        }
        
        // Select polyphase filter
        size_t phaseIndex = static_cast<size_t>(pImpl->phase * pImpl->numPhases) % pImpl->numPhases;
        const auto& filter = pImpl->polyphaseFilter[phaseIndex];
        
        // Apply filter
        float sample = 0.0f;
        for (size_t i = 0; i < pImpl->filterLength && i < pImpl->historyLength; ++i) {
            sample += pImpl->inputHistory[pImpl->historyLength - pImpl->filterLength + i] * filter[i];
        }
        
        output[outputWritten++] = sample;
        pImpl->phase += pImpl->phaseIncrement;
    }
    
    return outputWritten;
}

size_t Resampler::estimateOutputSamples(size_t inputSamples) const {
    return static_cast<size_t>(
        std::ceil(inputSamples * static_cast<double>(pImpl->targetRate) / pImpl->sourceRate)
    );
}

size_t Resampler::latencySamples() const {
    return pImpl->filterLength / 2;
}

} // namespace AudioAI



