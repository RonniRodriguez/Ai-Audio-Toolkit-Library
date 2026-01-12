/**
 * @file Biquad.cpp
 * @brief Biquad filter implementation
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#include "AudioAI/dsp/filters/Biquad.h"
#include <cmath>

namespace AudioAI {

Biquad::Biquad() {
    m_coeffs.reset();
    m_state.reset();
}

void Biquad::reset() {
    m_state.reset();
}

void Biquad::setCoefficients(const DSP::BiquadCoefficients& coeffs) {
    m_coeffs = coeffs;
}

void Biquad::setLowPass(float sampleRate, float frequency, float Q) {
    float w0 = Constants::TWO_PI * frequency / sampleRate;
    float cosW0 = std::cos(w0);
    float sinW0 = std::sin(w0);
    float alpha = sinW0 / (2.0f * Q);
    
    float a0 = 1.0f + alpha;
    m_coeffs.b0 = (1.0f - cosW0) / 2.0f / a0;
    m_coeffs.b1 = (1.0f - cosW0) / a0;
    m_coeffs.b2 = (1.0f - cosW0) / 2.0f / a0;
    m_coeffs.a1 = -2.0f * cosW0 / a0;
    m_coeffs.a2 = (1.0f - alpha) / a0;
}

void Biquad::setHighPass(float sampleRate, float frequency, float Q) {
    float w0 = Constants::TWO_PI * frequency / sampleRate;
    float cosW0 = std::cos(w0);
    float sinW0 = std::sin(w0);
    float alpha = sinW0 / (2.0f * Q);
    
    float a0 = 1.0f + alpha;
    m_coeffs.b0 = (1.0f + cosW0) / 2.0f / a0;
    m_coeffs.b1 = -(1.0f + cosW0) / a0;
    m_coeffs.b2 = (1.0f + cosW0) / 2.0f / a0;
    m_coeffs.a1 = -2.0f * cosW0 / a0;
    m_coeffs.a2 = (1.0f - alpha) / a0;
}

void Biquad::setBandPass(float sampleRate, float frequency, float Q) {
    float w0 = Constants::TWO_PI * frequency / sampleRate;
    float cosW0 = std::cos(w0);
    float sinW0 = std::sin(w0);
    float alpha = sinW0 / (2.0f * Q);
    
    float a0 = 1.0f + alpha;
    m_coeffs.b0 = alpha / a0;
    m_coeffs.b1 = 0.0f;
    m_coeffs.b2 = -alpha / a0;
    m_coeffs.a1 = -2.0f * cosW0 / a0;
    m_coeffs.a2 = (1.0f - alpha) / a0;
}

void Biquad::setNotch(float sampleRate, float frequency, float Q) {
    float w0 = Constants::TWO_PI * frequency / sampleRate;
    float cosW0 = std::cos(w0);
    float sinW0 = std::sin(w0);
    float alpha = sinW0 / (2.0f * Q);
    
    float a0 = 1.0f + alpha;
    m_coeffs.b0 = 1.0f / a0;
    m_coeffs.b1 = -2.0f * cosW0 / a0;
    m_coeffs.b2 = 1.0f / a0;
    m_coeffs.a1 = -2.0f * cosW0 / a0;
    m_coeffs.a2 = (1.0f - alpha) / a0;
}

void Biquad::setPeak(float sampleRate, float frequency, float Q, float gainDb) {
    float A = std::pow(10.0f, gainDb / 40.0f);
    float w0 = Constants::TWO_PI * frequency / sampleRate;
    float cosW0 = std::cos(w0);
    float sinW0 = std::sin(w0);
    float alpha = sinW0 / (2.0f * Q);
    
    float a0 = 1.0f + alpha / A;
    m_coeffs.b0 = (1.0f + alpha * A) / a0;
    m_coeffs.b1 = -2.0f * cosW0 / a0;
    m_coeffs.b2 = (1.0f - alpha * A) / a0;
    m_coeffs.a1 = -2.0f * cosW0 / a0;
    m_coeffs.a2 = (1.0f - alpha / A) / a0;
}

void Biquad::setLowShelf(float sampleRate, float frequency, float Q, float gainDb) {
    float A = std::pow(10.0f, gainDb / 40.0f);
    float w0 = Constants::TWO_PI * frequency / sampleRate;
    float cosW0 = std::cos(w0);
    float sinW0 = std::sin(w0);
    float alpha = sinW0 / (2.0f * Q);
    float sqrtA = std::sqrt(A);
    
    float a0 = (A + 1.0f) + (A - 1.0f) * cosW0 + 2.0f * sqrtA * alpha;
    m_coeffs.b0 = A * ((A + 1.0f) - (A - 1.0f) * cosW0 + 2.0f * sqrtA * alpha) / a0;
    m_coeffs.b1 = 2.0f * A * ((A - 1.0f) - (A + 1.0f) * cosW0) / a0;
    m_coeffs.b2 = A * ((A + 1.0f) - (A - 1.0f) * cosW0 - 2.0f * sqrtA * alpha) / a0;
    m_coeffs.a1 = -2.0f * ((A - 1.0f) + (A + 1.0f) * cosW0) / a0;
    m_coeffs.a2 = ((A + 1.0f) + (A - 1.0f) * cosW0 - 2.0f * sqrtA * alpha) / a0;
}

void Biquad::setHighShelf(float sampleRate, float frequency, float Q, float gainDb) {
    float A = std::pow(10.0f, gainDb / 40.0f);
    float w0 = Constants::TWO_PI * frequency / sampleRate;
    float cosW0 = std::cos(w0);
    float sinW0 = std::sin(w0);
    float alpha = sinW0 / (2.0f * Q);
    float sqrtA = std::sqrt(A);
    
    float a0 = (A + 1.0f) - (A - 1.0f) * cosW0 + 2.0f * sqrtA * alpha;
    m_coeffs.b0 = A * ((A + 1.0f) + (A - 1.0f) * cosW0 + 2.0f * sqrtA * alpha) / a0;
    m_coeffs.b1 = -2.0f * A * ((A - 1.0f) + (A + 1.0f) * cosW0) / a0;
    m_coeffs.b2 = A * ((A + 1.0f) + (A - 1.0f) * cosW0 - 2.0f * sqrtA * alpha) / a0;
    m_coeffs.a1 = 2.0f * ((A - 1.0f) - (A + 1.0f) * cosW0) / a0;
    m_coeffs.a2 = ((A + 1.0f) - (A - 1.0f) * cosW0 - 2.0f * sqrtA * alpha) / a0;
}

void Biquad::setAllPass(float sampleRate, float frequency, float Q) {
    float w0 = Constants::TWO_PI * frequency / sampleRate;
    float cosW0 = std::cos(w0);
    float sinW0 = std::sin(w0);
    float alpha = sinW0 / (2.0f * Q);
    
    float a0 = 1.0f + alpha;
    m_coeffs.b0 = (1.0f - alpha) / a0;
    m_coeffs.b1 = -2.0f * cosW0 / a0;
    m_coeffs.b2 = (1.0f + alpha) / a0;
    m_coeffs.a1 = -2.0f * cosW0 / a0;
    m_coeffs.a2 = (1.0f - alpha) / a0;
}

void Biquad::processBlock(float* buffer, size_t numSamples) {
    for (size_t i = 0; i < numSamples; ++i) {
        buffer[i] = process(buffer[i]);
    }
}

void Biquad::processBlock(const float* input, float* output, size_t numSamples) {
    for (size_t i = 0; i < numSamples; ++i) {
        output[i] = process(input[i]);
    }
}

float Biquad::getMagnitudeResponse(float frequency, float sampleRate) const {
    float w = Constants::TWO_PI * frequency / sampleRate;
    float cosW = std::cos(w);
    float cos2W = std::cos(2.0f * w);
    float sinW = std::sin(w);
    float sin2W = std::sin(2.0f * w);
    
    // Numerator: b0 + b1*z^-1 + b2*z^-2
    float numReal = m_coeffs.b0 + m_coeffs.b1 * cosW + m_coeffs.b2 * cos2W;
    float numImag = -m_coeffs.b1 * sinW - m_coeffs.b2 * sin2W;
    
    // Denominator: 1 + a1*z^-1 + a2*z^-2
    float denReal = 1.0f + m_coeffs.a1 * cosW + m_coeffs.a2 * cos2W;
    float denImag = -m_coeffs.a1 * sinW - m_coeffs.a2 * sin2W;
    
    float numMag = std::sqrt(numReal * numReal + numImag * numImag);
    float denMag = std::sqrt(denReal * denReal + denImag * denImag);
    
    return numMag / denMag;
}

float Biquad::getPhaseResponse(float frequency, float sampleRate) const {
    float w = Constants::TWO_PI * frequency / sampleRate;
    float cosW = std::cos(w);
    float cos2W = std::cos(2.0f * w);
    float sinW = std::sin(w);
    float sin2W = std::sin(2.0f * w);
    
    float numReal = m_coeffs.b0 + m_coeffs.b1 * cosW + m_coeffs.b2 * cos2W;
    float numImag = -m_coeffs.b1 * sinW - m_coeffs.b2 * sin2W;
    
    float denReal = 1.0f + m_coeffs.a1 * cosW + m_coeffs.a2 * cos2W;
    float denImag = -m_coeffs.a1 * sinW - m_coeffs.a2 * sin2W;
    
    return std::atan2(numImag, numReal) - std::atan2(denImag, denReal);
}

void Biquad::getFrequencyResponse(const float* frequencies,
                                   float* magnitudes,
                                   float* phases,
                                   size_t numPoints,
                                   float sampleRate) const {
    for (size_t i = 0; i < numPoints; ++i) {
        magnitudes[i] = getMagnitudeResponse(frequencies[i], sampleRate);
        if (phases) {
            phases[i] = getPhaseResponse(frequencies[i], sampleRate);
        }
    }
}

// BiquadCascade implementation
BiquadCascade::BiquadCascade(size_t numStages) : m_filters(numStages) {}

void BiquadCascade::reset() {
    for (auto& filter : m_filters) {
        filter.reset();
    }
}

void BiquadCascade::setButterworthLowPass(float sampleRate, float frequency, int order) {
    int numStages = (order + 1) / 2;
    m_filters.resize(numStages);
    
    for (int i = 0; i < numStages; ++i) {
        float Q;
        if (order % 2 == 1 && i == numStages - 1) {
            // First-order stage (Q is not used, but we need a biquad structure)
            Q = 0.5f;
        } else {
            // Second-order stages
            int k = order % 2 == 1 ? i : i;
            Q = 1.0f / (2.0f * std::cos((2.0f * k + 1.0f) * Constants::PI / (2.0f * order)));
        }
        m_filters[i].setLowPass(sampleRate, frequency, Q);
    }
}

void BiquadCascade::setButterworthHighPass(float sampleRate, float frequency, int order) {
    int numStages = (order + 1) / 2;
    m_filters.resize(numStages);
    
    for (int i = 0; i < numStages; ++i) {
        float Q;
        if (order % 2 == 1 && i == numStages - 1) {
            Q = 0.5f;
        } else {
            int k = order % 2 == 1 ? i : i;
            Q = 1.0f / (2.0f * std::cos((2.0f * k + 1.0f) * Constants::PI / (2.0f * order)));
        }
        m_filters[i].setHighPass(sampleRate, frequency, Q);
    }
}

void BiquadCascade::setLinkwitzRileyLowPass(float sampleRate, float frequency, int order) {
    // Linkwitz-Riley is two cascaded Butterworth filters of half order
    int halfOrder = order / 2;
    int numStages = halfOrder;
    m_filters.resize(numStages * 2);
    
    for (int i = 0; i < numStages; ++i) {
        float Q = 1.0f / (2.0f * std::cos((2.0f * i + 1.0f) * Constants::PI / (2.0f * halfOrder)));
        m_filters[i].setLowPass(sampleRate, frequency, Q);
        m_filters[i + numStages].setLowPass(sampleRate, frequency, Q);
    }
}

void BiquadCascade::setLinkwitzRileyHighPass(float sampleRate, float frequency, int order) {
    int halfOrder = order / 2;
    int numStages = halfOrder;
    m_filters.resize(numStages * 2);
    
    for (int i = 0; i < numStages; ++i) {
        float Q = 1.0f / (2.0f * std::cos((2.0f * i + 1.0f) * Constants::PI / (2.0f * halfOrder)));
        m_filters[i].setHighPass(sampleRate, frequency, Q);
        m_filters[i + numStages].setHighPass(sampleRate, frequency, Q);
    }
}

float BiquadCascade::process(float input) {
    float output = input;
    for (auto& filter : m_filters) {
        output = filter.process(output);
    }
    return output;
}

void BiquadCascade::processBlock(float* buffer, size_t numSamples) {
    for (auto& filter : m_filters) {
        filter.processBlock(buffer, numSamples);
    }
}

void BiquadCascade::processBlock(const float* input, float* output, size_t numSamples) {
    std::copy(input, input + numSamples, output);
    processBlock(output, numSamples);
}

} // namespace AudioAI



