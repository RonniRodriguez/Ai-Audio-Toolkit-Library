/**
 * @file WindowFunctions.h
 * @brief Window functions for spectral analysis
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#ifndef AUDIOAI_WINDOWFUNCTIONS_H
#define AUDIOAI_WINDOWFUNCTIONS_H

#include "AudioAI/Common.h"
#include <vector>
#include <cmath>

namespace AudioAI {

class AUDIOAI_API WindowFunctions {
public:
    static void hann(float* buffer, size_t size) {
        for (size_t i = 0; i < size; ++i) {
            buffer[i] = 0.5f * (1.0f - std::cos(TWO_PI * i / (size - 1)));
        }
    }
    
    static void hamming(float* buffer, size_t size) {
        for (size_t i = 0; i < size; ++i) {
            buffer[i] = 0.54f - 0.46f * std::cos(TWO_PI * i / (size - 1));
        }
    }
    
    static void blackman(float* buffer, size_t size) {
        for (size_t i = 0; i < size; ++i) {
            float n = static_cast<float>(i) / (size - 1);
            buffer[i] = 0.42f - 0.5f * std::cos(TWO_PI * n) + 0.08f * std::cos(2 * TWO_PI * n);
        }
    }
    
    static void blackmanHarris(float* buffer, size_t size) {
        for (size_t i = 0; i < size; ++i) {
            float n = static_cast<float>(i) / (size - 1);
            buffer[i] = 0.35875f - 0.48829f * std::cos(TWO_PI * n) 
                      + 0.14128f * std::cos(2 * TWO_PI * n) 
                      - 0.01168f * std::cos(3 * TWO_PI * n);
        }
    }
    
    static void kaiser(float* buffer, size_t size, float beta = 5.0f) {
        float denom = bessel_i0(beta);
        for (size_t i = 0; i < size; ++i) {
            float x = 2.0f * i / (size - 1) - 1.0f;
            buffer[i] = bessel_i0(beta * std::sqrt(1.0f - x * x)) / denom;
        }
    }
    
    static void flatTop(float* buffer, size_t size) {
        for (size_t i = 0; i < size; ++i) {
            float n = static_cast<float>(i) / (size - 1);
            buffer[i] = 0.21557895f - 0.41663158f * std::cos(TWO_PI * n)
                      + 0.277263158f * std::cos(2 * TWO_PI * n)
                      - 0.083578947f * std::cos(3 * TWO_PI * n)
                      + 0.006947368f * std::cos(4 * TWO_PI * n);
        }
    }
    
    static std::vector<float> create(WindowType type, size_t size, float param = 5.0f) {
        std::vector<float> window(size);
        switch (type) {
            case WindowType::Hann: hann(window.data(), size); break;
            case WindowType::Hamming: hamming(window.data(), size); break;
            case WindowType::Blackman: blackman(window.data(), size); break;
            case WindowType::BlackmanHarris: blackmanHarris(window.data(), size); break;
            case WindowType::Kaiser: kaiser(window.data(), size, param); break;
            case WindowType::FlatTop: flatTop(window.data(), size); break;
            default: std::fill(window.begin(), window.end(), 1.0f); break;
        }
        return window;
    }
    
private:
    static float bessel_i0(float x) {
        float sum = 1.0f, term = 1.0f;
        for (int k = 1; k <= 20; ++k) {
            term *= (x / (2.0f * k)) * (x / (2.0f * k));
            sum += term;
        }
        return sum;
    }
};

} // namespace AudioAI

#endif // AUDIOAI_WINDOWFUNCTIONS_H
