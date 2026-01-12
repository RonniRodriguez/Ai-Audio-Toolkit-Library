/**
 * @file MelSpectrogram.h
 * @brief Mel spectrogram computation
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#ifndef AUDIOAI_MELSPECTROGRAM_H
#define AUDIOAI_MELSPECTROGRAM_H

#include "AudioAI/Common.h"
#include <memory>
#include <functional>
#include <vector>

namespace AudioAI {

class AUDIOAI_API MelSpectrogram {
public:
    using MelCallback = std::function<void(const float* melSpectrum, size_t frameIndex)>;
    
    MelSpectrogram(size_t sampleRate = 16000, size_t fftSize = 512, size_t hopSize = 160,
                   size_t numMels = 80, float fMin = 0.0f, float fMax = -1.0f);
    ~MelSpectrogram();
    MelSpectrogram(MelSpectrogram&&) noexcept;
    MelSpectrogram& operator=(MelSpectrogram&&) noexcept;
    
    size_t numMels() const;
    size_t numBins() const;
    
    void reset();
    
    void process(const float* input, size_t numSamples, MelCallback callback);
    void spectrumToMel(const Complex* spectrum, float* melOutput);
    void toLogScale(float* mel, size_t numFrames, float floor = 1e-10f);
    
    const std::vector<std::vector<float>>& getFilterBank() const;
    
private:
    class Impl;
    std::unique_ptr<Impl> pImpl;
};

} // namespace AudioAI

#endif // AUDIOAI_MELSPECTROGRAM_H
