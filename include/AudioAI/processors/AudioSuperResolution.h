#pragma once

#include "AudioAI/core/AudioBuffer.h"
#include "AudioAI/core/ONNXInference.h"
#include <memory>
#include <string>

namespace AudioAI {

/**
 * @brief Audio Super-Resolution processor
 * 
 * Upsamples low-resolution audio (8kHz/16kHz) to high-resolution (48kHz).
 * Uses a U-Net style neural network operating in the spectral domain.
 * 
 * Example usage:
 * @code
 * AudioSuperResolution superRes;
 * superRes.loadModel("models/audio_super_resolution.onnx");
 * superRes.setInputSampleRate(16000);  // Input is 16kHz
 * superRes.setOutputSampleRate(48000); // Output will be 48kHz
 * 
 * AudioBuffer lowRes = loadAudio("low_quality.wav");
 * AudioBuffer highRes = superRes.process(lowRes);
 * @endcode
 */
class AudioSuperResolution {
public:
    AudioSuperResolution();
    ~AudioSuperResolution();
    
    /**
     * @brief Load the ONNX model
     * @param modelPath Path to the audio_super_resolution.onnx file
     * @return true if model loaded successfully
     */
    bool loadModel(const std::string& modelPath);
    
    /**
     * @brief Check if model is loaded and ready
     */
    bool isReady() const;
    
    /**
     * @brief Set the input sample rate
     * @param sampleRate Input sample rate (typically 8000 or 16000)
     */
    void setInputSampleRate(int sampleRate);
    
    /**
     * @brief Set the target output sample rate
     * @param sampleRate Output sample rate (typically 44100 or 48000)
     */
    void setOutputSampleRate(int sampleRate);
    
    /**
     * @brief Get the current input sample rate
     */
    int getInputSampleRate() const { return m_inputSampleRate; }
    
    /**
     * @brief Get the current output sample rate
     */
    int getOutputSampleRate() const { return m_outputSampleRate; }
    
    /**
     * @brief Process audio and upsample to higher resolution
     * @param input Low-resolution input audio
     * @return High-resolution output audio
     */
    AudioBuffer process(const AudioBuffer& input);
    
    /**
     * @brief Process a single channel of audio
     * @param input Input samples
     * @param numSamples Number of input samples
     * @param output Output buffer (must be pre-allocated with correct size)
     * @param outputSize Size of output buffer
     * @return Number of output samples written
     */
    size_t processChannel(const float* input, size_t numSamples,
                          float* output, size_t outputSize);
    
    /**
     * @brief Get the upsampling factor
     * @return Ratio of output to input sample rate
     */
    float getUpsampleFactor() const;
    
    /**
     * @brief Calculate required output buffer size
     * @param inputSamples Number of input samples
     * @return Required output buffer size
     */
    size_t getOutputSize(size_t inputSamples) const;
    
    /**
     * @brief Reset internal state
     */
    void reset();

private:
    class Impl;
    std::unique_ptr<Impl> m_impl;
    
    int m_inputSampleRate;
    int m_outputSampleRate;
    bool m_modelLoaded;
    
    // STFT parameters
    static constexpr int N_FFT = 512;
    static constexpr int HOP_LENGTH = 128;
    
    // Internal processing
    void computeSTFT(const float* input, size_t numSamples,
                     std::vector<float>& magnitude, std::vector<float>& phase);
    void computeISTFT(const std::vector<float>& magnitude, const std::vector<float>& phase,
                      float* output, size_t outputSize);
};

} // namespace AudioAI

