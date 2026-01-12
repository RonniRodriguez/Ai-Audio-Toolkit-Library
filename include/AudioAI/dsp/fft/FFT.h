/**
 * @file FFT.h
 * @brief Fast Fourier Transform implementation
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#ifndef AUDIOAI_FFT_H
#define AUDIOAI_FFT_H

#include "AudioAI/Common.h"
#include <vector>
#include <memory>

namespace AudioAI {

class AUDIOAI_API FFT {
public:
    explicit FFT(size_t size);
    ~FFT();
    FFT(FFT&&) noexcept;
    FFT& operator=(FFT&&) noexcept;
    
    size_t size() const;
    
    void forward(const Complex* input, Complex* output);
    void inverse(const Complex* input, Complex* output);
    
    void forward(Complex* inout);
    void inverse(Complex* inout);
    
private:
    class Impl;
    std::unique_ptr<Impl> pImpl;
};

} // namespace AudioAI

#endif // AUDIOAI_FFT_H
