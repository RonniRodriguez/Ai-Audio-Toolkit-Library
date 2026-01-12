/**
 * @file Biquad.h
 * @brief Biquad filter implementation
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#ifndef AUDIOAI_BIQUAD_H
#define AUDIOAI_BIQUAD_H

#include "AudioAI/Common.h"

namespace AudioAI {

class AUDIOAI_API Biquad {
public:
    Biquad();
    
    void setLowpass(float frequency, float q, float sampleRate);
    void setHighpass(float frequency, float q, float sampleRate);
    void setBandpass(float frequency, float q, float sampleRate);
    void setNotch(float frequency, float q, float sampleRate);
    void setPeakEQ(float frequency, float q, float gainDb, float sampleRate);
    void setLowShelf(float frequency, float q, float gainDb, float sampleRate);
    void setHighShelf(float frequency, float q, float gainDb, float sampleRate);
    
    void setCoefficients(float b0, float b1, float b2, float a1, float a2);
    
    float process(float input);
    void process(const float* input, float* output, size_t numSamples);
    
    void reset();
    
private:
    float b0_, b1_, b2_, a1_, a2_;
    float z1_, z2_;
};

} // namespace AudioAI

#endif // AUDIOAI_BIQUAD_H
