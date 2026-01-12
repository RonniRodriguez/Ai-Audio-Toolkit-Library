/**
 * @file STFT.cpp
 * @brief Short-Time Fourier Transform implementation
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#include "AudioAI/dsp/spectral/STFT.h"
#include <cmath>
#include <algorithm>

namespace AudioAI {

// ============================================================================
// STFT Implementation
// ============================================================================

class STFT::Impl {
public:
    size_t fftSize;
    size_t hopSize;
    WindowType windowType;
    
    std::unique_ptr<RFFT> rfft;
    std::vector<float> window;
    std::vector<float> inputBuffer;
    std::vector<float> outputBuffer;
    std::vector<float> overlapBuffer;
    std::vector<Complex> spectrum;
    
    size_t inputWritePos = 0;
    size_t framesProcessed = 0;
    
    Impl(size_t fftSize, size_t hopSize, WindowType windowType)
        : fftSize(fftSize)
        , hopSize(hopSize)
        , windowType(windowType)
        , rfft(std::make_unique<RFFT>(fftSize))
        , window(fftSize)
        , inputBuffer(fftSize, 0.0f)
        , outputBuffer(fftSize, 0.0f)
        , overlapBuffer(fftSize, 0.0f)
        , spectrum(fftSize / 2 + 1)
    {
        // Initialize window
        switch (windowType) {
            case WindowType::Hann:
                WindowFunctions::hann(window.data(), fftSize);
                break;
            case WindowType::Hamming:
                WindowFunctions::hamming(window.data(), fftSize);
                break;
            case WindowType::Blackman:
                WindowFunctions::blackman(window.data(), fftSize);
                break;
            default:
                WindowFunctions::hann(window.data(), fftSize);
        }
    }
};

STFT::STFT(size_t fftSize, size_t hopSize, WindowType windowType)
    : pImpl(std::make_unique<Impl>(fftSize, hopSize, windowType))
{
}

STFT::~STFT() = default;
STFT::STFT(STFT&&) noexcept = default;
STFT& STFT::operator=(STFT&&) noexcept = default;

size_t STFT::fftSize() const { return pImpl->fftSize; }
size_t STFT::hopSize() const { return pImpl->hopSize; }
size_t STFT::numBins() const { return pImpl->fftSize / 2 + 1; }

void STFT::reset() {
    std::fill(pImpl->inputBuffer.begin(), pImpl->inputBuffer.end(), 0.0f);
    std::fill(pImpl->outputBuffer.begin(), pImpl->outputBuffer.end(), 0.0f);
    std::fill(pImpl->overlapBuffer.begin(), pImpl->overlapBuffer.end(), 0.0f);
    pImpl->inputWritePos = 0;
    pImpl->framesProcessed = 0;
}

void STFT::analyze(const float* input, size_t numSamples, AnalysisCallback callback) {
    for (size_t i = 0; i < numSamples; ++i) {
        // Add sample to input buffer
        pImpl->inputBuffer[pImpl->inputWritePos++] = input[i];
        
        // When we have a full frame
        if (pImpl->inputWritePos >= pImpl->fftSize) {
            // Apply window
            for (size_t j = 0; j < pImpl->fftSize; ++j) {
                pImpl->outputBuffer[j] = pImpl->inputBuffer[j] * pImpl->window[j];
            }
            
            // Forward FFT
            pImpl->rfft->forward(pImpl->outputBuffer.data(), pImpl->spectrum.data());
            
            // Call user callback
            if (callback) {
                callback(pImpl->spectrum.data(), pImpl->framesProcessed);
            }
            
            pImpl->framesProcessed++;
            
            // Shift input buffer by hop size
            std::copy(pImpl->inputBuffer.begin() + pImpl->hopSize,
                     pImpl->inputBuffer.end(),
                     pImpl->inputBuffer.begin());
            pImpl->inputWritePos = pImpl->fftSize - pImpl->hopSize;
        }
    }
}

void STFT::synthesize(SynthesisCallback callback, float* output, size_t numSamples) {
    size_t samplesWritten = 0;
    
    while (samplesWritten < numSamples) {
        // Get spectrum from callback
        if (callback) {
            callback(pImpl->spectrum.data(), pImpl->framesProcessed);
        }
        
        // Inverse FFT
        pImpl->rfft->inverse(pImpl->spectrum.data(), pImpl->outputBuffer.data());
        
        // Apply window and overlap-add
        for (size_t j = 0; j < pImpl->fftSize && samplesWritten < numSamples; ++j) {
            float sample = pImpl->outputBuffer[j] * pImpl->window[j];
            pImpl->overlapBuffer[j] += sample;
            
            if (j < pImpl->hopSize) {
                output[samplesWritten++] = pImpl->overlapBuffer[j];
            }
        }
        
        // Shift overlap buffer
        std::copy(pImpl->overlapBuffer.begin() + pImpl->hopSize,
                 pImpl->overlapBuffer.end(),
                 pImpl->overlapBuffer.begin());
        std::fill(pImpl->overlapBuffer.end() - pImpl->hopSize,
                 pImpl->overlapBuffer.end(),
                 0.0f);
        
        pImpl->framesProcessed++;
    }
}

void STFT::processFrame(const float* input, Complex* output) {
    // Copy input and apply window
    for (size_t i = 0; i < pImpl->fftSize; ++i) {
        pImpl->outputBuffer[i] = input[i] * pImpl->window[i];
    }
    
    // Forward FFT
    pImpl->rfft->forward(pImpl->outputBuffer.data(), output);
}

void STFT::synthesizeFrame(const Complex* input, float* output) {
    // Inverse FFT
    pImpl->rfft->inverse(input, pImpl->outputBuffer.data());
    
    // Apply window
    for (size_t i = 0; i < pImpl->fftSize; ++i) {
        output[i] = pImpl->outputBuffer[i] * pImpl->window[i];
    }
}

} // namespace AudioAI



