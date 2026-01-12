/**
 * @file NoiseSuppressor.cpp
 * @brief AI-powered noise suppression implementation
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#include "AudioAI/processors/NoiseSuppressor.h"
#include "AudioAI/dsp/spectral/STFT.h"
#include "AudioAI/dsp/spectral/MelSpectrogram.h"
#include "AudioAI/ai/InferenceEngine.h"
#include "AudioAI/util/Logger.h"
#include <cmath>
#include <algorithm>

namespace AudioAI {

struct NoiseSuppressor::Impl {
    float sampleRate = 48000.0f;
    size_t blockSize = 512;
    size_t fftSize = 2048;
    size_t hopSize = 512;
    
    NoiseSuppressionMode mode = NoiseSuppressionMode::Normal;
    float strength = 0.8f;
    float mix = 1.0f;
    bool vadEnabled = true;
    
    std::unique_ptr<STFT> stft;
    std::unique_ptr<InferenceSession> session;
    std::unique_ptr<MelSpectrogram> melSpec;
    
    // Buffers
    std::vector<float> inputBuffer;
    std::vector<float> outputBuffer;
    std::vector<Complex> spectrum;
    std::vector<float> magnitudes;
    std::vector<float> phases;
    std::vector<float> melFeatures;
    std::vector<float> spectralMask;
    
    size_t inputIndex = 0;
    size_t outputIndex = 0;
    
    // Analysis
    float noiseLevel = -60.0f;
    float signalLevel = -60.0f;
    float vadProbability = 0.0f;
    
    bool initialized = false;
};

NoiseSuppressor::NoiseSuppressor() : m_impl(std::make_unique<Impl>()) {}
NoiseSuppressor::~NoiseSuppressor() = default;

NoiseSuppressor::NoiseSuppressor(NoiseSuppressor&&) noexcept = default;
NoiseSuppressor& NoiseSuppressor::operator=(NoiseSuppressor&&) noexcept = default;

Result<void> NoiseSuppressor::initialize(float sampleRate, size_t blockSize,
                                          const std::string& modelPath) {
    m_impl->sampleRate = sampleRate;
    m_impl->blockSize = blockSize;
    m_impl->hopSize = blockSize;
    m_impl->fftSize = std::max(size_t(2048), nextPowerOfTwo(blockSize * 4));
    
    // Initialize STFT
    m_impl->stft = std::make_unique<STFT>(m_impl->fftSize, m_impl->hopSize);
    
    // Initialize mel spectrogram (80 mel bins, typical for audio AI)
    m_impl->melSpec = std::make_unique<MelSpectrogram>(
        sampleRate, m_impl->fftSize, m_impl->hopSize, 80);
    
    // Allocate buffers
    m_impl->inputBuffer.resize(m_impl->fftSize, 0.0f);
    m_impl->outputBuffer.resize(m_impl->fftSize * 2, 0.0f);
    m_impl->spectrum.resize(m_impl->stft->numBins());
    m_impl->magnitudes.resize(m_impl->stft->numBins());
    m_impl->phases.resize(m_impl->stft->numBins());
    m_impl->melFeatures.resize(80);
    m_impl->spectralMask.resize(m_impl->stft->numBins(), 1.0f);
    
    // Load AI model if available
    if (!modelPath.empty()) {
        m_impl->session = std::make_unique<InferenceSession>();
        auto result = m_impl->session->loadModel(modelPath);
        if (!result) {
            AUDIOAI_WARN("Failed to load noise suppression model, using DSP fallback");
            m_impl->session.reset();
        }
    }
    
    m_impl->initialized = true;
    AUDIOAI_INFO("NoiseSuppressor initialized: " + std::to_string(sampleRate) + 
                 " Hz, block size " + std::to_string(blockSize));
    
    return Result<void>();
}

bool NoiseSuppressor::isInitialized() const {
    return m_impl->initialized;
}

void NoiseSuppressor::reset() {
    std::fill(m_impl->inputBuffer.begin(), m_impl->inputBuffer.end(), 0.0f);
    std::fill(m_impl->outputBuffer.begin(), m_impl->outputBuffer.end(), 0.0f);
    m_impl->inputIndex = 0;
    m_impl->outputIndex = 0;
}

void NoiseSuppressor::release() {
    m_impl->stft.reset();
    m_impl->session.reset();
    m_impl->melSpec.reset();
    m_impl->initialized = false;
}

float NoiseSuppressor::getSampleRate() const {
    return m_impl->sampleRate;
}

size_t NoiseSuppressor::getBlockSize() const {
    return m_impl->blockSize;
}

size_t NoiseSuppressor::getLatency() const {
    return m_impl->fftSize - m_impl->hopSize;
}

void NoiseSuppressor::setMode(NoiseSuppressionMode mode) {
    m_impl->mode = mode;
    
    // Adjust strength based on mode
    switch (mode) {
        case NoiseSuppressionMode::Off:
            m_impl->strength = 0.0f;
            break;
        case NoiseSuppressionMode::Light:
            m_impl->strength = 0.4f;
            break;
        case NoiseSuppressionMode::Normal:
            m_impl->strength = 0.7f;
            break;
        case NoiseSuppressionMode::Aggressive:
            m_impl->strength = 0.9f;
            break;
        case NoiseSuppressionMode::Maximum:
            m_impl->strength = 1.0f;
            break;
    }
}

NoiseSuppressionMode NoiseSuppressor::getMode() const {
    return m_impl->mode;
}

void NoiseSuppressor::setStrength(float strength) {
    m_impl->strength = clamp(strength, 0.0f, 1.0f);
}

float NoiseSuppressor::getStrength() const {
    return m_impl->strength;
}

void NoiseSuppressor::setMix(float mix) {
    m_impl->mix = clamp(mix, 0.0f, 1.0f);
}

float NoiseSuppressor::getMix() const {
    return m_impl->mix;
}

void NoiseSuppressor::setVADEnabled(bool enabled) {
    m_impl->vadEnabled = enabled;
}

bool NoiseSuppressor::isVADEnabled() const {
    return m_impl->vadEnabled;
}

void NoiseSuppressor::processBuffer(float* buffer, size_t numSamples) {
    processBuffer(buffer, buffer, numSamples);
}

void NoiseSuppressor::processBuffer(const float* input, float* output, size_t numSamples) {
    if (!m_impl->initialized || m_impl->mode == NoiseSuppressionMode::Off) {
        if (input != output) {
            std::copy(input, input + numSamples, output);
        }
        return;
    }
    
    for (size_t i = 0; i < numSamples; ++i) {
        // Add input to buffer
        m_impl->inputBuffer[m_impl->inputIndex] = input[i];
        
        // Get output from buffer (with latency)
        size_t outIdx = (m_impl->outputIndex + m_impl->fftSize) % (m_impl->fftSize * 2);
        float wetSample = m_impl->outputBuffer[outIdx];
        float drySample = m_impl->inputBuffer[(m_impl->inputIndex + m_impl->fftSize - getLatency()) % m_impl->fftSize];
        
        output[i] = lerp(drySample, wetSample, m_impl->mix);
        
        m_impl->inputIndex++;
        m_impl->outputIndex++;
        
        // Process frame when we have enough samples
        if (m_impl->inputIndex >= m_impl->hopSize) {
            processFrame();
            m_impl->inputIndex = 0;
        }
    }
}

void NoiseSuppressor::processBlock(const float* input, float* output) {
    processBuffer(input, output, m_impl->blockSize);
}

void NoiseSuppressor::process(AudioBuffer& buffer) {
    for (size_t ch = 0; ch < buffer.getNumChannels(); ++ch) {
        processBuffer(buffer.getWritePointer(ch), buffer.getNumSamples());
    }
}

void NoiseSuppressor::process(const AudioBuffer& input, AudioBuffer& output) {
    size_t numChannels = std::min(input.getNumChannels(), output.getNumChannels());
    size_t numSamples = std::min(input.getNumSamples(), output.getNumSamples());
    
    for (size_t ch = 0; ch < numChannels; ++ch) {
        processBuffer(input.getReadPointer(ch), output.getWritePointer(ch), numSamples);
    }
}

void NoiseSuppressor::processFrame() {
    // Forward FFT using STFT callback
    m_impl->stft->processBlock(m_impl->inputBuffer.data(), 
                                m_impl->outputBuffer.data() + m_impl->outputIndex,
                                [this](Complex* spectrum) {
        // Store spectrum for processing
        size_t numBins = m_impl->stft->numBins();
        
        // Get magnitudes and phases
        for (size_t i = 0; i < numBins; ++i) {
            m_impl->magnitudes[i] = std::abs(spectrum[i]);
            m_impl->phases[i] = std::arg(spectrum[i]);
        }
        
        // Compute spectral mask
        computeSpectralMask();
        
        // Apply mask
        for (size_t i = 0; i < numBins; ++i) {
            float maskedMag = m_impl->magnitudes[i] * m_impl->spectralMask[i];
            spectrum[i] = std::polar(maskedMag, m_impl->phases[i]);
        }
    });
}

void NoiseSuppressor::computeSpectralMask() {
    size_t numBins = m_impl->stft->numBins();
    
    if (m_impl->session) {
        // AI-based mask prediction
        // Convert magnitudes to mel features
        m_impl->melSpec->computeFrame(m_impl->magnitudes.data(), 
                                       m_impl->melFeatures.data(), true);
        
        // Create input tensor
        Tensor<float> input({1, 1, 80}, m_impl->melFeatures.data());
        
        // Run inference
        Tensor<float> output = m_impl->session->run(input);
        
        // Output is mask values (might need interpolation to full spectrum)
        if (output.size() == numBins) {
            std::copy(output.data(), output.data() + numBins, m_impl->spectralMask.data());
        } else {
            // Interpolate mel-scale mask to full spectrum
            // Simplified: just expand
            for (size_t i = 0; i < numBins; ++i) {
                size_t melIdx = (i * 80) / numBins;
                m_impl->spectralMask[i] = output[melIdx];
            }
        }
    } else {
        // DSP fallback: simple spectral subtraction
        float noiseFloor = 0.0f;
        for (size_t i = 0; i < numBins; ++i) {
            noiseFloor += m_impl->magnitudes[i];
        }
        noiseFloor /= static_cast<float>(numBins);
        noiseFloor *= 0.1f;  // Estimate 10% as noise floor
        
        for (size_t i = 0; i < numBins; ++i) {
            float snr = m_impl->magnitudes[i] / (noiseFloor + Constants::EPSILON);
            float gain = 1.0f - m_impl->strength / (1.0f + snr * snr);
            m_impl->spectralMask[i] = clamp(gain, 0.0f, 1.0f);
        }
    }
    
    // Apply strength scaling
    for (size_t i = 0; i < numBins; ++i) {
        m_impl->spectralMask[i] = lerp(1.0f, m_impl->spectralMask[i], m_impl->strength);
    }
}

float NoiseSuppressor::getNoiseLevel() const {
    return m_impl->noiseLevel;
}

float NoiseSuppressor::getSignalLevel() const {
    return m_impl->signalLevel;
}

float NoiseSuppressor::getSNRImprovement() const {
    return m_impl->signalLevel - m_impl->noiseLevel;
}

float NoiseSuppressor::getVoiceActivityProbability() const {
    return m_impl->vadProbability;
}

std::vector<float> NoiseSuppressor::getSpectralMask() const {
    return m_impl->spectralMask;
}

} // namespace AudioAI



