/**
 * @file FFT.cpp
 * @brief FFT implementation using Cooley-Tukey algorithm
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#include "AudioAI/dsp/fft/FFT.h"
#include <cmath>
#include <stdexcept>

namespace AudioAI {

FFT::FFT(size_t size) : m_size(size) {
    if (!isPowerOfTwo(size)) {
        throw std::invalid_argument("FFT size must be a power of 2");
    }
    initialize();
}

FFT::~FFT() = default;

void FFT::initialize() {
    // Precompute twiddle factors
    m_twiddleFactors.resize(m_size);
    for (size_t i = 0; i < m_size; ++i) {
        float angle = -Constants::TWO_PI * static_cast<float>(i) / static_cast<float>(m_size);
        m_twiddleFactors[i] = Complex(std::cos(angle), std::sin(angle));
    }
    
    // Precompute bit-reversal table
    m_bitReversed.resize(m_size);
    size_t bits = 0;
    for (size_t temp = m_size; temp > 1; temp >>= 1) {
        ++bits;
    }
    
    for (size_t i = 0; i < m_size; ++i) {
        size_t reversed = 0;
        size_t n = i;
        for (size_t j = 0; j < bits; ++j) {
            reversed = (reversed << 1) | (n & 1);
            n >>= 1;
        }
        m_bitReversed[i] = reversed;
    }
}

void FFT::bitReverse(Complex* data) {
    for (size_t i = 0; i < m_size; ++i) {
        size_t j = m_bitReversed[i];
        if (i < j) {
            std::swap(data[i], data[j]);
        }
    }
}

void FFT::transform(Complex* data, bool inverse) {
    // Bit-reversal permutation
    bitReverse(data);
    
    // Cooley-Tukey iterative FFT
    for (size_t len = 2; len <= m_size; len <<= 1) {
        float angle = (inverse ? Constants::TWO_PI : -Constants::TWO_PI) / static_cast<float>(len);
        Complex wLen(std::cos(angle), std::sin(angle));
        
        for (size_t i = 0; i < m_size; i += len) {
            Complex w(1.0f, 0.0f);
            for (size_t j = 0; j < len / 2; ++j) {
                Complex u = data[i + j];
                Complex v = data[i + j + len / 2] * w;
                data[i + j] = u + v;
                data[i + j + len / 2] = u - v;
                w *= wLen;
            }
        }
    }
    
    // Normalize inverse FFT
    if (inverse) {
        float scale = 1.0f / static_cast<float>(m_size);
        for (size_t i = 0; i < m_size; ++i) {
            data[i] *= scale;
        }
    }
}

void FFT::forward(Complex* data) {
    transform(data, false);
}

void FFT::inverse(Complex* data) {
    transform(data, true);
}

void FFT::forward(const Complex* input, Complex* output) {
    std::copy(input, input + m_size, output);
    forward(output);
}

void FFT::inverse(const Complex* input, Complex* output) {
    std::copy(input, input + m_size, output);
    inverse(output);
}

float FFT::binToFrequency(size_t bin, float sampleRate) const {
    return static_cast<float>(bin) * sampleRate / static_cast<float>(m_size);
}

float FFT::frequencyToBin(float frequency, float sampleRate) const {
    return frequency * static_cast<float>(m_size) / sampleRate;
}

// FFTConvolver implementation
struct FFTConvolver::Impl {
    size_t blockSize;
    size_t fftSize;
    std::unique_ptr<FFT> fft;
    
    std::vector<Complex> irSpectrum;
    std::vector<Complex> inputSpectrum;
    std::vector<Complex> outputSpectrum;
    std::vector<float> inputBuffer;
    std::vector<float> outputBuffer;
    std::vector<float> overlapBuffer;
    size_t inputIndex = 0;
};

FFTConvolver::FFTConvolver(size_t blockSize, size_t maxIRSize) 
    : m_impl(std::make_unique<Impl>())
{
    m_impl->blockSize = blockSize;
    m_impl->fftSize = nextPowerOfTwo(blockSize + maxIRSize - 1);
    m_impl->fft = std::make_unique<FFT>(m_impl->fftSize);
    
    m_impl->irSpectrum.resize(m_impl->fftSize);
    m_impl->inputSpectrum.resize(m_impl->fftSize);
    m_impl->outputSpectrum.resize(m_impl->fftSize);
    m_impl->inputBuffer.resize(m_impl->fftSize, 0.0f);
    m_impl->outputBuffer.resize(m_impl->fftSize, 0.0f);
    m_impl->overlapBuffer.resize(m_impl->fftSize, 0.0f);
}

FFTConvolver::~FFTConvolver() = default;

void FFTConvolver::setImpulseResponse(const float* ir, size_t irSize) {
    // Zero-pad IR and compute FFT
    std::fill(m_impl->irSpectrum.begin(), m_impl->irSpectrum.end(), Complex(0.0f, 0.0f));
    for (size_t i = 0; i < irSize && i < m_impl->fftSize; ++i) {
        m_impl->irSpectrum[i] = Complex(ir[i], 0.0f);
    }
    m_impl->fft->forward(m_impl->irSpectrum.data());
}

void FFTConvolver::process(const float* input, float* output, size_t numSamples) {
    for (size_t i = 0; i < numSamples; ++i) {
        m_impl->inputBuffer[m_impl->inputIndex++] = input[i];
        
        if (m_impl->inputIndex >= m_impl->blockSize) {
            // Prepare input spectrum
            for (size_t j = 0; j < m_impl->fftSize; ++j) {
                m_impl->inputSpectrum[j] = (j < m_impl->blockSize) 
                    ? Complex(m_impl->inputBuffer[j], 0.0f) 
                    : Complex(0.0f, 0.0f);
            }
            
            // Forward FFT
            m_impl->fft->forward(m_impl->inputSpectrum.data());
            
            // Complex multiplication
            for (size_t j = 0; j < m_impl->fftSize; ++j) {
                m_impl->outputSpectrum[j] = m_impl->inputSpectrum[j] * m_impl->irSpectrum[j];
            }
            
            // Inverse FFT
            m_impl->fft->inverse(m_impl->outputSpectrum.data());
            
            // Overlap-add
            for (size_t j = 0; j < m_impl->fftSize; ++j) {
                m_impl->outputBuffer[j] = m_impl->outputSpectrum[j].real() + m_impl->overlapBuffer[j];
            }
            
            // Save overlap for next block
            std::copy(m_impl->outputBuffer.begin() + m_impl->blockSize,
                      m_impl->outputBuffer.end(),
                      m_impl->overlapBuffer.begin());
            std::fill(m_impl->overlapBuffer.begin() + m_impl->fftSize - m_impl->blockSize,
                      m_impl->overlapBuffer.end(), 0.0f);
            
            m_impl->inputIndex = 0;
        }
        
        // Output (with latency)
        output[i] = m_impl->outputBuffer[i % m_impl->blockSize];
    }
}

void FFTConvolver::reset() {
    std::fill(m_impl->inputBuffer.begin(), m_impl->inputBuffer.end(), 0.0f);
    std::fill(m_impl->outputBuffer.begin(), m_impl->outputBuffer.end(), 0.0f);
    std::fill(m_impl->overlapBuffer.begin(), m_impl->overlapBuffer.end(), 0.0f);
    m_impl->inputIndex = 0;
}

} // namespace AudioAI



