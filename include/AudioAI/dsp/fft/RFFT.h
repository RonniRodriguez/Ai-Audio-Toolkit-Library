/**
 * @file RFFT.h
 * @brief Real-to-Complex FFT for audio signals
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#ifndef AUDIOAI_RFFT_H
#define AUDIOAI_RFFT_H

#include "AudioAI/Common.h"
#include <vector>
#include <memory>

namespace AudioAI {

class AUDIOAI_API RFFT {
public:
    explicit RFFT(size_t size);
    ~RFFT();
    RFFT(RFFT&&) noexcept;
    RFFT& operator=(RFFT&&) noexcept;
    
    size_t size() const;
    size_t numBins() const;
    
    void forward(const float* input, Complex* output);
    void inverse(const Complex* input, float* output);
    
    void getMagnitude(const Complex* spectrum, float* magnitude);
    void getPhase(const Complex* spectrum, float* phase);
    void getPower(const Complex* spectrum, float* power);
    
private:
    class Impl;
    std::unique_ptr<Impl> pImpl;
};

} // namespace AudioAI

#endif // AUDIOAI_RFFT_H
