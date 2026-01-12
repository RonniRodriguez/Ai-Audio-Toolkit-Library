/**
 * @file FIRFilter.cpp
 * @brief FIR filter implementation
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#include "AudioAI/dsp/filters/FIRFilter.h"
#include "AudioAI/util/WindowFunctions.h"
#include <cmath>
#include <algorithm>

namespace AudioAI {

FIRFilter::FIRFilter() {
    // Default to pass-through (single coefficient of 1)
    m_coefficients = {1.0f};
    m_delayLine.resize(1, 0.0f);
}

FIRFilter::FIRFilter(const std::vector<float>& coefficients) {
    setCoefficients(coefficients);
}

FIRFilter::FIRFilter(const float* coefficients, size_t numTaps) {
    setCoefficients(coefficients, numTaps);
}

void FIRFilter::setCoefficients(const std::vector<float>& coefficients) {
    m_coefficients = coefficients;
    m_delayLine.resize(coefficients.size(), 0.0f);
    m_delayIndex = 0;
}

void FIRFilter::setCoefficients(const float* coefficients, size_t numTaps) {
    m_coefficients.assign(coefficients, coefficients + numTaps);
    m_delayLine.resize(numTaps, 0.0f);
    m_delayIndex = 0;
}

void FIRFilter::reset() {
    std::fill(m_delayLine.begin(), m_delayLine.end(), 0.0f);
    m_delayIndex = 0;
}

float FIRFilter::process(float input) {
    // Store input in delay line
    m_delayLine[m_delayIndex] = input;
    
    // Compute output (convolution)
    float output = 0.0f;
    size_t index = m_delayIndex;
    
    for (size_t i = 0; i < m_coefficients.size(); ++i) {
        output += m_coefficients[i] * m_delayLine[index];
        if (index == 0) {
            index = m_delayLine.size() - 1;
        } else {
            --index;
        }
    }
    
    // Advance delay index
    ++m_delayIndex;
    if (m_delayIndex >= m_delayLine.size()) {
        m_delayIndex = 0;
    }
    
    return output;
}

void FIRFilter::processBlock(float* buffer, size_t numSamples) {
    for (size_t i = 0; i < numSamples; ++i) {
        buffer[i] = process(buffer[i]);
    }
}

void FIRFilter::processBlock(const float* input, float* output, size_t numSamples) {
    for (size_t i = 0; i < numSamples; ++i) {
        output[i] = process(input[i]);
    }
}

std::vector<float> FIRFilter::designLowPass(float sampleRate, float cutoffFreq,
                                             size_t numTaps, WindowType windowType) {
    std::vector<float> coeffs(numTaps);
    
    float fc = cutoffFreq / sampleRate;  // Normalized cutoff
    int M = static_cast<int>(numTaps - 1);
    float center = M / 2.0f;
    
    // Generate sinc function
    for (size_t i = 0; i < numTaps; ++i) {
        float n = static_cast<float>(i) - center;
        if (std::abs(n) < 1e-6f) {
            coeffs[i] = 2.0f * fc;
        } else {
            coeffs[i] = std::sin(Constants::TWO_PI * fc * n) / (Constants::PI * n);
        }
    }
    
    // Apply window
    std::vector<float> window = WindowFunctions::create(windowType, numTaps);
    for (size_t i = 0; i < numTaps; ++i) {
        coeffs[i] *= window[i];
    }
    
    // Normalize
    float sum = 0.0f;
    for (float c : coeffs) sum += c;
    for (float& c : coeffs) c /= sum;
    
    return coeffs;
}

std::vector<float> FIRFilter::designHighPass(float sampleRate, float cutoffFreq,
                                              size_t numTaps, WindowType windowType) {
    // Start with lowpass
    std::vector<float> coeffs = designLowPass(sampleRate, cutoffFreq, numTaps, windowType);
    
    // Apply spectral inversion
    size_t center = numTaps / 2;
    for (size_t i = 0; i < numTaps; ++i) {
        coeffs[i] = -coeffs[i];
    }
    coeffs[center] += 1.0f;
    
    return coeffs;
}

std::vector<float> FIRFilter::designBandPass(float sampleRate,
                                              float lowFreq, float highFreq,
                                              size_t numTaps, WindowType windowType) {
    std::vector<float> coeffs(numTaps);
    
    float fc1 = lowFreq / sampleRate;
    float fc2 = highFreq / sampleRate;
    int M = static_cast<int>(numTaps - 1);
    float center = M / 2.0f;
    
    // Bandpass = highpass - lowpass
    for (size_t i = 0; i < numTaps; ++i) {
        float n = static_cast<float>(i) - center;
        if (std::abs(n) < 1e-6f) {
            coeffs[i] = 2.0f * (fc2 - fc1);
        } else {
            coeffs[i] = (std::sin(Constants::TWO_PI * fc2 * n) - 
                         std::sin(Constants::TWO_PI * fc1 * n)) / (Constants::PI * n);
        }
    }
    
    // Apply window
    std::vector<float> window = WindowFunctions::create(windowType, numTaps);
    for (size_t i = 0; i < numTaps; ++i) {
        coeffs[i] *= window[i];
    }
    
    return coeffs;
}

std::vector<float> FIRFilter::designBandStop(float sampleRate,
                                              float lowFreq, float highFreq,
                                              size_t numTaps, WindowType windowType) {
    // Bandstop = 1 - bandpass
    std::vector<float> coeffs = designBandPass(sampleRate, lowFreq, highFreq, 
                                                numTaps, windowType);
    
    size_t center = numTaps / 2;
    for (size_t i = 0; i < numTaps; ++i) {
        coeffs[i] = -coeffs[i];
    }
    coeffs[center] += 1.0f;
    
    return coeffs;
}

std::vector<float> FIRFilter::designHilbert(size_t numTaps) {
    if (numTaps % 2 == 0) {
        ++numTaps;  // Must be odd
    }
    
    std::vector<float> coeffs(numTaps, 0.0f);
    int center = static_cast<int>(numTaps / 2);
    
    for (int i = 0; i < static_cast<int>(numTaps); ++i) {
        int n = i - center;
        if (n % 2 != 0) {  // Only odd indices
            coeffs[i] = 2.0f / (Constants::PI * static_cast<float>(n));
        }
    }
    
    // Apply Hamming window
    std::vector<float> window = WindowFunctions::create(WindowType::Hamming, numTaps);
    for (size_t i = 0; i < numTaps; ++i) {
        coeffs[i] *= window[i];
    }
    
    return coeffs;
}

std::vector<float> FIRFilter::designDifferentiator(size_t numTaps) {
    if (numTaps % 2 == 0) {
        ++numTaps;
    }
    
    std::vector<float> coeffs(numTaps, 0.0f);
    int center = static_cast<int>(numTaps / 2);
    
    for (int i = 0; i < static_cast<int>(numTaps); ++i) {
        int n = i - center;
        if (n != 0) {
            coeffs[i] = std::cos(Constants::PI * n) / static_cast<float>(n);
        }
    }
    
    // Apply window
    std::vector<float> window = WindowFunctions::create(WindowType::Hamming, numTaps);
    for (size_t i = 0; i < numTaps; ++i) {
        coeffs[i] *= window[i];
    }
    
    return coeffs;
}

float FIRFilter::getMagnitudeResponse(float frequency, float sampleRate) const {
    float w = Constants::TWO_PI * frequency / sampleRate;
    
    float realSum = 0.0f;
    float imagSum = 0.0f;
    
    for (size_t i = 0; i < m_coefficients.size(); ++i) {
        realSum += m_coefficients[i] * std::cos(w * i);
        imagSum -= m_coefficients[i] * std::sin(w * i);
    }
    
    return std::sqrt(realSum * realSum + imagSum * imagSum);
}

float FIRFilter::getPhaseResponse(float frequency, float sampleRate) const {
    float w = Constants::TWO_PI * frequency / sampleRate;
    
    float realSum = 0.0f;
    float imagSum = 0.0f;
    
    for (size_t i = 0; i < m_coefficients.size(); ++i) {
        realSum += m_coefficients[i] * std::cos(w * i);
        imagSum -= m_coefficients[i] * std::sin(w * i);
    }
    
    return std::atan2(imagSum, realSum);
}

float FIRFilter::getGroupDelay(float /*frequency*/, float /*sampleRate*/) const {
    // For linear-phase FIR, group delay is constant
    return static_cast<float>(m_coefficients.size() - 1) / 2.0f;
}

} // namespace AudioAI



