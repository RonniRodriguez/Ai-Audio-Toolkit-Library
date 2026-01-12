#include "AudioAI/processors/AudioSuperResolution.h"
#include <cmath>
#include <algorithm>
#include <stdexcept>

namespace AudioAI {

class AudioSuperResolution::Impl {
public:
    std::unique_ptr<ONNXInference> inference;
    std::vector<float> inputBuffer;
    std::vector<float> outputBuffer;
    std::vector<float> spectrogramBuffer;
};

AudioSuperResolution::AudioSuperResolution()
    : m_impl(std::make_unique<Impl>())
    , m_inputSampleRate(16000)
    , m_outputSampleRate(48000)
    , m_modelLoaded(false)
{
}

AudioSuperResolution::~AudioSuperResolution() = default;

bool AudioSuperResolution::loadModel(const std::string& modelPath) {
    try {
        m_impl->inference = std::make_unique<ONNXInference>();
        if (!m_impl->inference->loadModel(modelPath)) {
            m_modelLoaded = false;
            return false;
        }
        m_modelLoaded = true;
        return true;
    } catch (const std::exception& e) {
        m_modelLoaded = false;
        return false;
    }
}

bool AudioSuperResolution::isReady() const {
    return m_modelLoaded && m_impl->inference != nullptr;
}

void AudioSuperResolution::setInputSampleRate(int sampleRate) {
    m_inputSampleRate = sampleRate;
}

void AudioSuperResolution::setOutputSampleRate(int sampleRate) {
    m_outputSampleRate = sampleRate;
}

float AudioSuperResolution::getUpsampleFactor() const {
    return static_cast<float>(m_outputSampleRate) / static_cast<float>(m_inputSampleRate);
}

size_t AudioSuperResolution::getOutputSize(size_t inputSamples) const {
    return static_cast<size_t>(inputSamples * getUpsampleFactor());
}

AudioBuffer AudioSuperResolution::process(const AudioBuffer& input) {
    if (!isReady()) {
        throw std::runtime_error("AudioSuperResolution: Model not loaded");
    }
    
    size_t outputSamples = getOutputSize(input.getNumSamples());
    AudioBuffer output(input.getNumChannels(), outputSamples, m_outputSampleRate);
    
    for (size_t ch = 0; ch < input.getNumChannels(); ++ch) {
        processChannel(
            input.getReadPointer(ch),
            input.getNumSamples(),
            output.getWritePointer(ch),
            outputSamples
        );
    }
    
    return output;
}

size_t AudioSuperResolution::processChannel(const float* input, size_t numSamples,
                                            float* output, size_t outputSize) {
    if (!isReady()) {
        return 0;
    }
    
    // Compute STFT of input
    std::vector<float> magnitude, phase;
    computeSTFT(input, numSamples, magnitude, phase);
    
    // Prepare input tensor for neural network
    // Shape: (1, 1, freq_bins, time_frames)
    size_t freqBins = N_FFT / 2 + 1;
    size_t timeFrames = magnitude.size() / freqBins;
    
    // Normalize input
    float mean = 0.0f, std = 0.0f;
    for (float v : magnitude) mean += v;
    mean /= magnitude.size();
    for (float v : magnitude) std += (v - mean) * (v - mean);
    std = std::sqrt(std / magnitude.size()) + 1e-8f;
    
    std::vector<float> normalizedInput(magnitude.size());
    for (size_t i = 0; i < magnitude.size(); ++i) {
        normalizedInput[i] = (magnitude[i] - mean) / std;
    }
    
    // Run inference
    std::vector<int64_t> inputShape = {1, 1, static_cast<int64_t>(freqBins), static_cast<int64_t>(timeFrames)};
    std::vector<float> modelOutput;
    
    if (!m_impl->inference->run(normalizedInput, inputShape, modelOutput)) {
        // Fallback: simple linear interpolation
        float factor = getUpsampleFactor();
        for (size_t i = 0; i < outputSize; ++i) {
            float srcIdx = i / factor;
            size_t idx0 = static_cast<size_t>(srcIdx);
            size_t idx1 = std::min(idx0 + 1, numSamples - 1);
            float frac = srcIdx - idx0;
            output[i] = input[idx0] * (1.0f - frac) + input[idx1] * frac;
        }
        return outputSize;
    }
    
    // Denormalize output
    for (float& v : modelOutput) {
        v = v * std + mean;
    }
    
    // Enhanced magnitude spectrogram
    // Compute ISTFT to get time-domain output
    size_t outputFreqBins = modelOutput.size() / timeFrames;
    
    // Interpolate phase for higher resolution
    std::vector<float> enhancedPhase(modelOutput.size());
    for (size_t t = 0; t < timeFrames; ++t) {
        for (size_t f = 0; f < outputFreqBins; ++f) {
            // Simple phase interpolation
            size_t srcF = f * freqBins / outputFreqBins;
            srcF = std::min(srcF, freqBins - 1);
            enhancedPhase[t * outputFreqBins + f] = phase[t * freqBins + srcF];
        }
    }
    
    computeISTFT(modelOutput, enhancedPhase, output, outputSize);
    
    return outputSize;
}

void AudioSuperResolution::computeSTFT(const float* input, size_t numSamples,
                                        std::vector<float>& magnitude, std::vector<float>& phase) {
    size_t freqBins = N_FFT / 2 + 1;
    size_t numFrames = (numSamples - N_FFT) / HOP_LENGTH + 1;
    
    magnitude.resize(numFrames * freqBins);
    phase.resize(numFrames * freqBins);
    
    // Hann window
    std::vector<float> window(N_FFT);
    for (int i = 0; i < N_FFT; ++i) {
        window[i] = 0.5f * (1.0f - std::cos(2.0f * M_PI * i / (N_FFT - 1)));
    }
    
    // Simple DFT (in production, use FFT library)
    for (size_t frame = 0; frame < numFrames; ++frame) {
        size_t start = frame * HOP_LENGTH;
        
        for (size_t k = 0; k < freqBins; ++k) {
            float real = 0.0f, imag = 0.0f;
            
            for (int n = 0; n < N_FFT && (start + n) < numSamples; ++n) {
                float sample = input[start + n] * window[n];
                float angle = -2.0f * M_PI * k * n / N_FFT;
                real += sample * std::cos(angle);
                imag += sample * std::sin(angle);
            }
            
            size_t idx = frame * freqBins + k;
            magnitude[idx] = std::sqrt(real * real + imag * imag);
            phase[idx] = std::atan2(imag, real);
        }
    }
}

void AudioSuperResolution::computeISTFT(const std::vector<float>& magnitude, const std::vector<float>& phase,
                                         float* output, size_t outputSize) {
    // Initialize output to zero
    std::fill(output, output + outputSize, 0.0f);
    
    size_t freqBins = N_FFT / 2 + 1;
    size_t numFrames = magnitude.size() / freqBins;
    
    // Hann window
    std::vector<float> window(N_FFT);
    for (int i = 0; i < N_FFT; ++i) {
        window[i] = 0.5f * (1.0f - std::cos(2.0f * M_PI * i / (N_FFT - 1)));
    }
    
    // Window normalization buffer
    std::vector<float> windowSum(outputSize, 0.0f);
    
    // Scale hop length for output
    size_t outputHopLength = static_cast<size_t>(HOP_LENGTH * getUpsampleFactor());
    
    // Overlap-add synthesis
    for (size_t frame = 0; frame < numFrames; ++frame) {
        size_t start = frame * outputHopLength;
        
        // Inverse DFT for this frame
        for (int n = 0; n < N_FFT && (start + n) < outputSize; ++n) {
            float sample = 0.0f;
            
            for (size_t k = 0; k < freqBins; ++k) {
                size_t idx = frame * freqBins + k;
                float mag = magnitude[idx];
                float ph = phase[idx];
                float angle = 2.0f * M_PI * k * n / N_FFT;
                
                // Reconstruct complex value and take real part
                sample += mag * std::cos(ph + angle);
                
                // Add conjugate for negative frequencies (except DC and Nyquist)
                if (k > 0 && k < freqBins - 1) {
                    sample += mag * std::cos(-ph + angle);
                }
            }
            
            sample = sample / N_FFT * window[n];
            output[start + n] += sample;
            windowSum[start + n] += window[n] * window[n];
        }
    }
    
    // Normalize by window sum
    for (size_t i = 0; i < outputSize; ++i) {
        if (windowSum[i] > 1e-8f) {
            output[i] /= windowSum[i];
        }
    }
}

void AudioSuperResolution::reset() {
    m_impl->inputBuffer.clear();
    m_impl->outputBuffer.clear();
    m_impl->spectrogramBuffer.clear();
}

} // namespace AudioAI

