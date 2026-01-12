/**
 * @file RFFT.cpp
 * @brief Real FFT implementation
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#include "AudioAI/dsp/fft/RFFT.h"
#include <cmath>
#include <stdexcept>

namespace AudioAI {

RFFT::RFFT(size_t size) : m_size(size) {
    if (!isPowerOfTwo(size)) {
        throw std::invalid_argument("RFFT size must be a power of 2");
    }
    initialize();
}

RFFT::~RFFT() = default;

void RFFT::initialize() {
    // Twiddle factors for packing/unpacking
    m_twiddleFactors.resize(m_size / 2);
    for (size_t i = 0; i < m_size / 2; ++i) {
        float angle = -Constants::TWO_PI * static_cast<float>(i) / static_cast<float>(m_size);
        m_twiddleFactors[i] = Complex(std::cos(angle), std::sin(angle));
    }
    
    // Work buffer
    m_workBuffer.resize(m_size);
    
    // Bit-reversal table (for N/2 complex FFT)
    size_t halfSize = m_size / 2;
    m_bitReversed.resize(halfSize);
    
    size_t bits = 0;
    for (size_t temp = halfSize; temp > 1; temp >>= 1) {
        ++bits;
    }
    
    for (size_t i = 0; i < halfSize; ++i) {
        size_t reversed = 0;
        size_t n = i;
        for (size_t j = 0; j < bits; ++j) {
            reversed = (reversed << 1) | (n & 1);
            n >>= 1;
        }
        m_bitReversed[i] = reversed;
    }
}

void RFFT::forward(const float* timeData, Complex* freqData) {
    size_t halfSize = m_size / 2;
    
    // Pack real data as complex: x[n] + j*x[n+1]
    for (size_t i = 0; i < halfSize; ++i) {
        m_workBuffer[i] = Complex(timeData[2*i], timeData[2*i + 1]);
    }
    
    // Bit-reversal
    for (size_t i = 0; i < halfSize; ++i) {
        size_t j = m_bitReversed[i];
        if (i < j) {
            std::swap(m_workBuffer[i], m_workBuffer[j]);
        }
    }
    
    // N/2-point complex FFT
    for (size_t len = 2; len <= halfSize; len <<= 1) {
        float angle = -Constants::TWO_PI / static_cast<float>(len);
        Complex wLen(std::cos(angle), std::sin(angle));
        
        for (size_t i = 0; i < halfSize; i += len) {
            Complex w(1.0f, 0.0f);
            for (size_t j = 0; j < len / 2; ++j) {
                Complex u = m_workBuffer[i + j];
                Complex v = m_workBuffer[i + j + len / 2] * w;
                m_workBuffer[i + j] = u + v;
                m_workBuffer[i + j + len / 2] = u - v;
                w *= wLen;
            }
        }
    }
    
    // Unpack to N/2+1 real FFT bins
    freqData[0] = Complex(m_workBuffer[0].real() + m_workBuffer[0].imag(), 0.0f);
    freqData[halfSize] = Complex(m_workBuffer[0].real() - m_workBuffer[0].imag(), 0.0f);
    
    for (size_t k = 1; k < halfSize; ++k) {
        Complex Xk = m_workBuffer[k];
        Complex Xnk = std::conj(m_workBuffer[halfSize - k]);
        
        Complex Zk = Xk + Xnk;
        Complex Dk = (Xk - Xnk) * Complex(0.0f, -1.0f);
        
        float angle = -Constants::PI * static_cast<float>(k) / static_cast<float>(halfSize);
        Complex W(std::cos(angle), std::sin(angle));
        
        freqData[k] = (Zk + Dk * W) * 0.5f;
    }
}

void RFFT::inverse(const Complex* freqData, float* timeData) {
    size_t halfSize = m_size / 2;
    
    // Prepare N/2 complex FFT input
    m_workBuffer[0] = Complex(
        (freqData[0].real() + freqData[halfSize].real()) * 0.5f,
        (freqData[0].real() - freqData[halfSize].real()) * 0.5f
    );
    
    for (size_t k = 1; k < halfSize; ++k) {
        Complex Xk = freqData[k];
        Complex Xnk = std::conj(freqData[halfSize - k]);
        
        float angle = Constants::PI * static_cast<float>(k) / static_cast<float>(halfSize);
        Complex W(std::cos(angle), std::sin(angle));
        
        Complex Zk = Xk + std::conj(Xnk);
        Complex Dk = (Xk - std::conj(Xnk)) * W * Complex(0.0f, 1.0f);
        
        m_workBuffer[k] = (Zk + Dk) * 0.5f;
    }
    
    // Bit-reversal
    for (size_t i = 0; i < halfSize; ++i) {
        size_t j = m_bitReversed[i];
        if (i < j) {
            std::swap(m_workBuffer[i], m_workBuffer[j]);
        }
    }
    
    // N/2-point inverse complex FFT
    for (size_t len = 2; len <= halfSize; len <<= 1) {
        float angle = Constants::TWO_PI / static_cast<float>(len);
        Complex wLen(std::cos(angle), std::sin(angle));
        
        for (size_t i = 0; i < halfSize; i += len) {
            Complex w(1.0f, 0.0f);
            for (size_t j = 0; j < len / 2; ++j) {
                Complex u = m_workBuffer[i + j];
                Complex v = m_workBuffer[i + j + len / 2] * w;
                m_workBuffer[i + j] = u + v;
                m_workBuffer[i + j + len / 2] = u - v;
                w *= wLen;
            }
        }
    }
    
    // Unpack to real output
    float scale = 1.0f / static_cast<float>(halfSize);
    for (size_t i = 0; i < halfSize; ++i) {
        timeData[2*i] = m_workBuffer[i].real() * scale;
        timeData[2*i + 1] = m_workBuffer[i].imag() * scale;
    }
}

void RFFT::getMagnitudes(const Complex* freqData, float* magnitudes) {
    for (size_t i = 0; i < numBins(); ++i) {
        magnitudes[i] = std::abs(freqData[i]);
    }
}

void RFFT::getPhases(const Complex* freqData, float* phases) {
    for (size_t i = 0; i < numBins(); ++i) {
        phases[i] = std::arg(freqData[i]);
    }
}

void RFFT::getPower(const Complex* freqData, float* powers) {
    for (size_t i = 0; i < numBins(); ++i) {
        powers[i] = std::norm(freqData[i]);
    }
}

void RFFT::fromMagnitudePhase(const float* magnitudes, const float* phases,
                               Complex* freqData) {
    for (size_t i = 0; i < numBins(); ++i) {
        freqData[i] = std::polar(magnitudes[i], phases[i]);
    }
}

float RFFT::frequencyResolution(float sampleRate) const {
    return sampleRate / static_cast<float>(m_size);
}

float RFFT::binToFrequency(size_t bin, float sampleRate) const {
    return static_cast<float>(bin) * sampleRate / static_cast<float>(m_size);
}

size_t RFFT::frequencyToBin(float frequency, float sampleRate) const {
    return static_cast<size_t>(frequency * static_cast<float>(m_size) / sampleRate + 0.5f);
}

} // namespace AudioAI



