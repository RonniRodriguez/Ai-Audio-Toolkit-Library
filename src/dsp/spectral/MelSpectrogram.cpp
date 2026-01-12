/**
 * @file MelSpectrogram.cpp
 * @brief Mel spectrogram computation implementation
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#include "AudioAI/dsp/spectral/MelSpectrogram.h"
#include "AudioAI/dsp/spectral/STFT.h"
#include <cmath>
#include <algorithm>

namespace AudioAI {

// ============================================================================
// Helper Functions
// ============================================================================

namespace {

// Convert frequency to mel scale
float hzToMel(float hz) {
    return 2595.0f * std::log10(1.0f + hz / 700.0f);
}

// Convert mel to frequency
float melToHz(float mel) {
    return 700.0f * (std::pow(10.0f, mel / 2595.0f) - 1.0f);
}

} // anonymous namespace

// ============================================================================
// MelSpectrogram Implementation
// ============================================================================

class MelSpectrogram::Impl {
public:
    size_t sampleRate;
    size_t fftSize;
    size_t hopSize;
    size_t numMels;
    float fMin;
    float fMax;
    
    std::unique_ptr<STFT> stft;
    std::vector<std::vector<float>> filterBank;
    std::vector<float> melSpectrum;
    
    Impl(size_t sampleRate, size_t fftSize, size_t hopSize, size_t numMels,
         float fMin, float fMax)
        : sampleRate(sampleRate)
        , fftSize(fftSize)
        , hopSize(hopSize)
        , numMels(numMels)
        , fMin(fMin)
        , fMax(fMax > 0 ? fMax : sampleRate / 2.0f)
        , stft(std::make_unique<STFT>(fftSize, hopSize))
        , melSpectrum(numMels)
    {
        createFilterBank();
    }
    
    void createFilterBank() {
        size_t numBins = fftSize / 2 + 1;
        
        // Compute mel points
        float melMin = hzToMel(fMin);
        float melMax = hzToMel(fMax);
        
        std::vector<float> melPoints(numMels + 2);
        for (size_t i = 0; i < numMels + 2; ++i) {
            float mel = melMin + (melMax - melMin) * i / (numMels + 1);
            melPoints[i] = melToHz(mel);
        }
        
        // Convert to FFT bin indices
        std::vector<size_t> binPoints(numMels + 2);
        for (size_t i = 0; i < numMels + 2; ++i) {
            binPoints[i] = static_cast<size_t>(
                std::floor((fftSize + 1) * melPoints[i] / sampleRate)
            );
        }
        
        // Create triangular filters
        filterBank.resize(numMels);
        for (size_t m = 0; m < numMels; ++m) {
            filterBank[m].resize(numBins, 0.0f);
            
            size_t left = binPoints[m];
            size_t center = binPoints[m + 1];
            size_t right = binPoints[m + 2];
            
            // Rising edge
            for (size_t k = left; k < center && k < numBins; ++k) {
                filterBank[m][k] = static_cast<float>(k - left) / (center - left);
            }
            
            // Falling edge
            for (size_t k = center; k < right && k < numBins; ++k) {
                filterBank[m][k] = static_cast<float>(right - k) / (right - center);
            }
        }
    }
};

MelSpectrogram::MelSpectrogram(size_t sampleRate, size_t fftSize, size_t hopSize,
                               size_t numMels, float fMin, float fMax)
    : pImpl(std::make_unique<Impl>(sampleRate, fftSize, hopSize, numMels, fMin, fMax))
{
}

MelSpectrogram::~MelSpectrogram() = default;
MelSpectrogram::MelSpectrogram(MelSpectrogram&&) noexcept = default;
MelSpectrogram& MelSpectrogram::operator=(MelSpectrogram&&) noexcept = default;

size_t MelSpectrogram::numMels() const { return pImpl->numMels; }
size_t MelSpectrogram::numBins() const { return pImpl->fftSize / 2 + 1; }

void MelSpectrogram::reset() {
    pImpl->stft->reset();
}

void MelSpectrogram::process(const float* input, size_t numSamples,
                             MelCallback callback) {
    pImpl->stft->analyze(input, numSamples, [this, callback](const Complex* spectrum, size_t frame) {
        // Compute power spectrum
        size_t numBins = pImpl->fftSize / 2 + 1;
        
        // Apply mel filterbank
        for (size_t m = 0; m < pImpl->numMels; ++m) {
            float sum = 0.0f;
            for (size_t k = 0; k < numBins; ++k) {
                float power = spectrum[k].real() * spectrum[k].real() +
                              spectrum[k].imag() * spectrum[k].imag();
                sum += power * pImpl->filterBank[m][k];
            }
            pImpl->melSpectrum[m] = sum;
        }
        
        // Call user callback
        if (callback) {
            callback(pImpl->melSpectrum.data(), frame);
        }
    });
}

void MelSpectrogram::spectrumToMel(const Complex* spectrum, float* melOutput) {
    size_t numBins = pImpl->fftSize / 2 + 1;
    
    for (size_t m = 0; m < pImpl->numMels; ++m) {
        float sum = 0.0f;
        for (size_t k = 0; k < numBins; ++k) {
            float power = spectrum[k].real() * spectrum[k].real() +
                          spectrum[k].imag() * spectrum[k].imag();
            sum += power * pImpl->filterBank[m][k];
        }
        melOutput[m] = sum;
    }
}

void MelSpectrogram::toLogScale(float* mel, size_t numFrames, float floor) {
    for (size_t i = 0; i < numFrames * pImpl->numMels; ++i) {
        mel[i] = std::log(std::max(mel[i], floor));
    }
}

const std::vector<std::vector<float>>& MelSpectrogram::getFilterBank() const {
    return pImpl->filterBank;
}

} // namespace AudioAI



