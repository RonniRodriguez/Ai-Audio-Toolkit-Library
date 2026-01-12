/**
 * @file FIRFilter.h
 * @brief FIR filter implementation
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#ifndef AUDIOAI_FIRFILTER_H
#define AUDIOAI_FIRFILTER_H

#include "AudioAI/Common.h"
#include <vector>
#include <memory>

namespace AudioAI {

class AUDIOAI_API FIRFilter {
public:
    FIRFilter();
    explicit FIRFilter(const std::vector<float>& coefficients);
    ~FIRFilter();
    FIRFilter(FIRFilter&&) noexcept;
    FIRFilter& operator=(FIRFilter&&) noexcept;
    
    void setCoefficients(const std::vector<float>& coefficients);
    const std::vector<float>& getCoefficients() const;
    size_t getOrder() const;
    
    static std::vector<float> designLowpass(size_t order, float cutoff, float sampleRate);
    static std::vector<float> designHighpass(size_t order, float cutoff, float sampleRate);
    static std::vector<float> designBandpass(size_t order, float lowCutoff, float highCutoff, float sampleRate);
    
    float process(float input);
    void process(const float* input, float* output, size_t numSamples);
    
    void reset();
    
private:
    class Impl;
    std::unique_ptr<Impl> pImpl;
};

} // namespace AudioAI

#endif // AUDIOAI_FIRFILTER_H
