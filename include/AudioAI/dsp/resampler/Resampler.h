/**
 * @file Resampler.h
 * @brief Sample rate conversion
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#ifndef AUDIOAI_RESAMPLER_H
#define AUDIOAI_RESAMPLER_H

#include "AudioAI/Common.h"
#include <memory>

namespace AudioAI {

class AUDIOAI_API Resampler {
public:
    enum class Quality { Fast, Good, Best };
    
    Resampler(size_t sourceRate, size_t targetRate, Quality quality = Quality::Good);
    ~Resampler();
    Resampler(Resampler&&) noexcept;
    Resampler& operator=(Resampler&&) noexcept;
    
    void reset();
    
    size_t process(const float* input, size_t inputSamples,
                   float* output, size_t maxOutputSamples);
    
    size_t estimateOutputSamples(size_t inputSamples) const;
    size_t latencySamples() const;
    
private:
    class Impl;
    std::unique_ptr<Impl> pImpl;
};

} // namespace AudioAI

#endif // AUDIOAI_RESAMPLER_H
