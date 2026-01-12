/**
 * @file IIRFilter.h
 * @brief IIR filter (cascaded biquads)
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#ifndef AUDIOAI_IIRFILTER_H
#define AUDIOAI_IIRFILTER_H

#include "AudioAI/Common.h"
#include "AudioAI/dsp/filters/Biquad.h"
#include <vector>
#include <memory>

namespace AudioAI {

class AUDIOAI_API IIRFilter {
public:
    IIRFilter();
    ~IIRFilter();
    IIRFilter(IIRFilter&&) noexcept;
    IIRFilter& operator=(IIRFilter&&) noexcept;
    
    void designButterworth(int order, float cutoff, float sampleRate, bool highpass = false);
    void designChebyshev(int order, float cutoff, float rippleDb, float sampleRate, bool highpass = false);
    
    void addSection(const Biquad& biquad);
    void clearSections();
    size_t getNumSections() const;
    
    float process(float input);
    void process(const float* input, float* output, size_t numSamples);
    
    void reset();
    
private:
    class Impl;
    std::unique_ptr<Impl> pImpl;
};

} // namespace AudioAI

#endif // AUDIOAI_IIRFILTER_H



