/**
 * @file STFT.h
 * @brief Short-Time Fourier Transform
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#ifndef AUDIOAI_STFT_H
#define AUDIOAI_STFT_H

#include "AudioAI/Common.h"
#include <memory>
#include <functional>

namespace AudioAI {

class AUDIOAI_API STFT {
public:
    using AnalysisCallback = std::function<void(const Complex* spectrum, size_t frameIndex)>;
    using SynthesisCallback = std::function<void(Complex* spectrum, size_t frameIndex)>;
    
    STFT(size_t fftSize = 2048, size_t hopSize = 512, WindowType windowType = WindowType::Hann);
    ~STFT();
    STFT(STFT&&) noexcept;
    STFT& operator=(STFT&&) noexcept;
    
    size_t fftSize() const;
    size_t hopSize() const;
    size_t numBins() const;
    
    void reset();
    
    void analyze(const float* input, size_t numSamples, AnalysisCallback callback);
    void synthesize(SynthesisCallback callback, float* output, size_t numSamples);
    
    void processFrame(const float* input, Complex* output);
    void synthesizeFrame(const Complex* input, float* output);
    
private:
    class Impl;
    std::unique_ptr<Impl> pImpl;
};

} // namespace AudioAI

#endif // AUDIOAI_STFT_H
