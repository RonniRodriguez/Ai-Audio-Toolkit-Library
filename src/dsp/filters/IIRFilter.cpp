/**
 * @file IIRFilter.cpp
 * @brief IIR filter implementation
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#include "AudioAI/dsp/filters/IIRFilter.h"
#include <cmath>
#include <algorithm>

namespace AudioAI {

IIRFilter::IIRFilter() = default;

void IIRFilter::reset() {
    for (auto& state : m_states) {
        state.reset();
    }
}

void IIRFilter::designButterworth(Type type, float sampleRate, float frequency, int order) {
    m_order = order;
    int numSections = (order + 1) / 2;
    m_sections.resize(numSections);
    m_states.resize(numSections);
    
    // Get Butterworth poles in analog domain
    auto poles = butterworthPoles(order);
    
    // Prewarp frequency
    float wc = 2.0f * sampleRate * std::tan(Constants::PI * frequency / sampleRate);
    
    // Design each second-order section
    for (int i = 0; i < numSections; ++i) {
        DSP::BiquadCoefficients& coeffs = m_sections[i];
        
        if (order % 2 == 1 && i == numSections - 1) {
            // First-order section for odd-order filters
            float alpha = wc / (2.0f * sampleRate);
            
            if (type == Type::LowPass) {
                float a0 = 1.0f + alpha;
                coeffs.b0 = alpha / a0;
                coeffs.b1 = alpha / a0;
                coeffs.b2 = 0.0f;
                coeffs.a1 = (alpha - 1.0f) / a0;
                coeffs.a2 = 0.0f;
            } else { // HighPass
                float a0 = 1.0f + alpha;
                coeffs.b0 = 1.0f / a0;
                coeffs.b1 = -1.0f / a0;
                coeffs.b2 = 0.0f;
                coeffs.a1 = (alpha - 1.0f) / a0;
                coeffs.a2 = 0.0f;
            }
        } else {
            // Second-order section
            int k = order % 2 == 1 ? i : i;
            float theta = Constants::PI * (2.0f * k + 1.0f) / (2.0f * order);
            float Q = 1.0f / (2.0f * std::cos(theta));
            
            float w0 = Constants::TWO_PI * frequency / sampleRate;
            float alpha = std::sin(w0) / (2.0f * Q);
            float cosW0 = std::cos(w0);
            
            if (type == Type::LowPass) {
                float a0 = 1.0f + alpha;
                coeffs.b0 = (1.0f - cosW0) / 2.0f / a0;
                coeffs.b1 = (1.0f - cosW0) / a0;
                coeffs.b2 = (1.0f - cosW0) / 2.0f / a0;
                coeffs.a1 = -2.0f * cosW0 / a0;
                coeffs.a2 = (1.0f - alpha) / a0;
            } else { // HighPass
                float a0 = 1.0f + alpha;
                coeffs.b0 = (1.0f + cosW0) / 2.0f / a0;
                coeffs.b1 = -(1.0f + cosW0) / a0;
                coeffs.b2 = (1.0f + cosW0) / 2.0f / a0;
                coeffs.a1 = -2.0f * cosW0 / a0;
                coeffs.a2 = (1.0f - alpha) / a0;
            }
        }
    }
    
    m_gain = 1.0f;
}

void IIRFilter::designButterworth(Type type, float sampleRate,
                                  float lowFreq, float highFreq, int order) {
    // For bandpass/bandstop, we need twice as many sections
    m_order = order * 2;
    int numSections = order;
    m_sections.resize(numSections);
    m_states.resize(numSections);
    
    float w1 = Constants::TWO_PI * lowFreq / sampleRate;
    float w2 = Constants::TWO_PI * highFreq / sampleRate;
    float w0 = std::sqrt(w1 * w2);
    float bw = w2 - w1;
    
    for (int i = 0; i < numSections; ++i) {
        DSP::BiquadCoefficients& coeffs = m_sections[i];
        
        float theta = Constants::PI * (2.0f * i + 1.0f) / (2.0f * order);
        float Q = 1.0f / (2.0f * std::cos(theta));
        
        float alpha = std::sin(w0) / (2.0f * Q * bw / w0);
        float cosW0 = std::cos(w0);
        
        if (type == Type::BandPass) {
            float a0 = 1.0f + alpha;
            coeffs.b0 = alpha / a0;
            coeffs.b1 = 0.0f;
            coeffs.b2 = -alpha / a0;
            coeffs.a1 = -2.0f * cosW0 / a0;
            coeffs.a2 = (1.0f - alpha) / a0;
        } else { // BandStop
            float a0 = 1.0f + alpha;
            coeffs.b0 = 1.0f / a0;
            coeffs.b1 = -2.0f * cosW0 / a0;
            coeffs.b2 = 1.0f / a0;
            coeffs.a1 = -2.0f * cosW0 / a0;
            coeffs.a2 = (1.0f - alpha) / a0;
        }
    }
    
    m_gain = 1.0f;
}

void IIRFilter::designChebyshev1(Type type, float sampleRate, float frequency,
                                  int order, float rippleDb) {
    m_order = order;
    int numSections = (order + 1) / 2;
    m_sections.resize(numSections);
    m_states.resize(numSections);
    
    float epsilon = std::sqrt(std::pow(10.0f, rippleDb / 10.0f) - 1.0f);
    float gamma = std::asinh(1.0f / epsilon) / order;
    
    for (int i = 0; i < numSections; ++i) {
        DSP::BiquadCoefficients& coeffs = m_sections[i];
        
        if (order % 2 == 1 && i == numSections - 1) {
            // First-order section
            float sigma = -std::sinh(gamma);
            float wc = 2.0f * sampleRate * std::tan(Constants::PI * frequency / sampleRate);
            float alpha = wc * sigma / (2.0f * sampleRate);
            
            float a0 = 1.0f - alpha;
            if (type == Type::LowPass) {
                coeffs.b0 = -alpha / a0;
                coeffs.b1 = -alpha / a0;
                coeffs.a1 = (1.0f + alpha) / a0;
            } else {
                coeffs.b0 = 1.0f / a0;
                coeffs.b1 = -1.0f / a0;
                coeffs.a1 = (1.0f + alpha) / a0;
            }
            coeffs.b2 = 0.0f;
            coeffs.a2 = 0.0f;
        } else {
            // Second-order section
            int k = order % 2 == 1 ? i : i;
            float theta = Constants::PI * (2.0f * k + 1.0f) / (2.0f * order);
            
            float sigma = -std::sinh(gamma) * std::sin(theta);
            float omega = std::cosh(gamma) * std::cos(theta);
            
            float w0 = Constants::TWO_PI * frequency / sampleRate;
            float Q = std::sqrt(sigma * sigma + omega * omega) / (2.0f * std::abs(sigma));
            float alpha = std::sin(w0) / (2.0f * Q);
            float cosW0 = std::cos(w0);
            
            if (type == Type::LowPass) {
                float a0 = 1.0f + alpha;
                coeffs.b0 = (1.0f - cosW0) / 2.0f / a0;
                coeffs.b1 = (1.0f - cosW0) / a0;
                coeffs.b2 = (1.0f - cosW0) / 2.0f / a0;
                coeffs.a1 = -2.0f * cosW0 / a0;
                coeffs.a2 = (1.0f - alpha) / a0;
            } else {
                float a0 = 1.0f + alpha;
                coeffs.b0 = (1.0f + cosW0) / 2.0f / a0;
                coeffs.b1 = -(1.0f + cosW0) / a0;
                coeffs.b2 = (1.0f + cosW0) / 2.0f / a0;
                coeffs.a1 = -2.0f * cosW0 / a0;
                coeffs.a2 = (1.0f - alpha) / a0;
            }
        }
    }
    
    m_gain = 1.0f;
}

void IIRFilter::designChebyshev2(Type type, float sampleRate, float frequency,
                                  int order, float attenuationDb) {
    // Chebyshev Type II has ripple in stopband
    designButterworth(type, sampleRate, frequency, order);
    // Full implementation would require more complex pole-zero placement
}

void IIRFilter::designBessel(Type type, float sampleRate, float frequency, int order) {
    // Simplified Bessel - use Butterworth with adjusted cutoff
    designButterworth(type, sampleRate, frequency * 1.36f, order);
}

void IIRFilter::setSections(const DSP::BiquadCoefficients* sections,
                            size_t numSections, float gain) {
    m_sections.assign(sections, sections + numSections);
    m_states.resize(numSections);
    m_gain = gain;
    m_order = static_cast<int>(numSections * 2);
}

float IIRFilter::process(float input) {
    return processSOS(input * m_gain);
}

float IIRFilter::processSOS(float input) {
    float output = input;
    for (size_t i = 0; i < m_sections.size(); ++i) {
        const auto& c = m_sections[i];
        auto& s = m_states[i];
        
        float y = c.b0 * output + s.z1;
        s.z1 = c.b1 * output - c.a1 * y + s.z2;
        s.z2 = c.b2 * output - c.a2 * y;
        output = y;
    }
    return output;
}

void IIRFilter::processBlock(float* buffer, size_t numSamples) {
    for (size_t i = 0; i < numSamples; ++i) {
        buffer[i] = process(buffer[i]);
    }
}

void IIRFilter::processBlock(const float* input, float* output, size_t numSamples) {
    for (size_t i = 0; i < numSamples; ++i) {
        output[i] = process(input[i]);
    }
}

float IIRFilter::getMagnitudeResponse(float frequency, float sampleRate) const {
    float magnitude = m_gain;
    
    for (const auto& c : m_sections) {
        float w = Constants::TWO_PI * frequency / sampleRate;
        float cosW = std::cos(w);
        float cos2W = std::cos(2.0f * w);
        float sinW = std::sin(w);
        float sin2W = std::sin(2.0f * w);
        
        float numReal = c.b0 + c.b1 * cosW + c.b2 * cos2W;
        float numImag = -c.b1 * sinW - c.b2 * sin2W;
        float denReal = 1.0f + c.a1 * cosW + c.a2 * cos2W;
        float denImag = -c.a1 * sinW - c.a2 * sin2W;
        
        float numMag = std::sqrt(numReal * numReal + numImag * numImag);
        float denMag = std::sqrt(denReal * denReal + denImag * denImag);
        
        magnitude *= numMag / denMag;
    }
    
    return magnitude;
}

float IIRFilter::getPhaseResponse(float frequency, float sampleRate) const {
    float phase = 0.0f;
    
    for (const auto& c : m_sections) {
        float w = Constants::TWO_PI * frequency / sampleRate;
        float cosW = std::cos(w);
        float cos2W = std::cos(2.0f * w);
        float sinW = std::sin(w);
        float sin2W = std::sin(2.0f * w);
        
        float numReal = c.b0 + c.b1 * cosW + c.b2 * cos2W;
        float numImag = -c.b1 * sinW - c.b2 * sin2W;
        float denReal = 1.0f + c.a1 * cosW + c.a2 * cos2W;
        float denImag = -c.a1 * sinW - c.a2 * sin2W;
        
        phase += std::atan2(numImag, numReal) - std::atan2(denImag, denReal);
    }
    
    return phase;
}

float IIRFilter::getGroupDelay(float frequency, float sampleRate) const {
    // Numerical derivative of phase
    float df = 1.0f;  // 1 Hz difference
    float phase1 = getPhaseResponse(frequency - df/2, sampleRate);
    float phase2 = getPhaseResponse(frequency + df/2, sampleRate);
    
    // Unwrap phase difference
    float dPhase = phase2 - phase1;
    while (dPhase > Constants::PI) dPhase -= Constants::TWO_PI;
    while (dPhase < -Constants::PI) dPhase += Constants::TWO_PI;
    
    return -dPhase / (Constants::TWO_PI * df);
}

bool IIRFilter::isStable() const {
    for (const auto& c : m_sections) {
        // Check if poles are inside unit circle
        // For biquad: poles from a1, a2
        // Stability conditions: |a2| < 1 and |a1| < 1 + a2
        if (std::abs(c.a2) >= 1.0f) return false;
        if (std::abs(c.a1) >= 1.0f + c.a2) return false;
    }
    return true;
}

std::vector<Complex> IIRFilter::butterworthPoles(int order) {
    std::vector<Complex> poles(order);
    
    for (int k = 0; k < order; ++k) {
        float theta = Constants::PI * (2.0f * k + 1.0f) / (2.0f * order) + Constants::HALF_PI;
        poles[k] = Complex(std::cos(theta), std::sin(theta));
    }
    
    return poles;
}

void IIRFilter::bilinearTransform(const std::vector<Complex>& poles,
                                   const std::vector<Complex>& /*zeros*/,
                                   float frequency, float sampleRate) {
    // Prewarp
    float wc = 2.0f * sampleRate * std::tan(Constants::PI * frequency / sampleRate);
    
    // Transform poles from s-domain to z-domain
    m_sections.clear();
    m_states.clear();
    
    for (size_t i = 0; i < poles.size(); i += 2) {
        DSP::BiquadCoefficients coeffs;
        
        if (i + 1 < poles.size()) {
            // Complex conjugate pair
            Complex p1 = poles[i] * wc;
            Complex p2 = poles[i + 1] * wc;
            
            // Bilinear transform: s = 2*fs * (z-1)/(z+1)
            Complex z1 = (1.0f + p1 / (2.0f * sampleRate)) / 
                         (1.0f - p1 / (2.0f * sampleRate));
            Complex z2 = (1.0f + p2 / (2.0f * sampleRate)) / 
                         (1.0f - p2 / (2.0f * sampleRate));
            
            coeffs.a1 = -(z1.real() + z2.real());
            coeffs.a2 = z1.real() * z2.real() - z1.imag() * z2.imag();
        } else {
            // Real pole (odd order)
            Complex p = poles[i] * wc;
            Complex z = (1.0f + p / (2.0f * sampleRate)) / 
                        (1.0f - p / (2.0f * sampleRate));
            
            coeffs.a1 = -z.real();
            coeffs.a2 = 0.0f;
        }
        
        m_sections.push_back(coeffs);
        m_states.emplace_back();
    }
}

} // namespace AudioAI



