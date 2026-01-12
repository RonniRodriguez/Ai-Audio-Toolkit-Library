/**
 * @file ChromaFeatures.h
 * @brief Chroma feature extraction
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#ifndef AUDIOAI_CHROMAFEATURES_H
#define AUDIOAI_CHROMAFEATURES_H

#include "AudioAI/Common.h"
#include <memory>
#include <functional>

namespace AudioAI {

class AUDIOAI_API ChromaFeatures {
public:
    using ChromaCallback = std::function<void(const float* chroma, size_t frameIndex)>;
    
    ChromaFeatures(size_t sampleRate = 44100, size_t fftSize = 4096, 
                   size_t hopSize = 512, float tuningFreq = 440.0f);
    ~ChromaFeatures();
    ChromaFeatures(ChromaFeatures&&) noexcept;
    ChromaFeatures& operator=(ChromaFeatures&&) noexcept;
    
    void reset();
    
    void process(const float* input, size_t numSamples, ChromaCallback callback);
    void spectrumToChroma(const Complex* spectrum, float* chromaOutput);
    
    static const char* pitchClassName(int pitchClass);
    static int dominantPitchClass(const float* chroma);
    
private:
    class Impl;
    std::unique_ptr<Impl> pImpl;
};

} // namespace AudioAI

#endif // AUDIOAI_CHROMAFEATURES_H
