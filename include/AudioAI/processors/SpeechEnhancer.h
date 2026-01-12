/**
 * @file SpeechEnhancer.h
 * @brief AI-powered speech enhancement (dereverberation)
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#ifndef AUDIOAI_SPEECHENHANCER_H
#define AUDIOAI_SPEECHENHANCER_H

#include "AudioAI/Common.h"
#include "AudioAI/util/AudioBuffer.h"
#include <memory>
#include <string>

namespace AudioAI {

/**
 * @brief Enhancement mode presets
 */
enum class SpeechEnhancementMode {
    Off,            ///< Bypass processing
    Light,          ///< Subtle reverb reduction
    Normal,         ///< Balanced enhancement
    Aggressive,     ///< Strong dereverberation
    Maximum         ///< Maximum reverb removal (may affect naturalness)
};

/**
 * @brief Parameters for speech enhancement
 */
struct SpeechEnhancerParams {
    float strength = 0.7f;          ///< Enhancement strength (0-1)
    float dryWetMix = 1.0f;         ///< Dry/wet mix (0=dry, 1=fully processed)
    float preserveTone = 0.8f;      ///< Amount of original tone to preserve (0-1)
    bool adaptiveMode = true;       ///< Enable adaptive reverb estimation
};

/**
 * @brief AI-powered speech enhancement for dereverberation
 * 
 * Removes room reverb and echo from speech recordings using a neural network.
 * The model predicts enhanced mel spectrograms from reverberant input.
 * 
 * Features:
 * - Real-time dereverberation
 * - Preserves speech naturalness
 * - Adaptive to different room characteristics
 * - Low latency suitable for live applications
 * 
 * Usage:
 * @code
 * SpeechEnhancer enhancer(16000);
 * enhancer.loadModel("models/speech_enhancer.onnx");
 * enhancer.setMode(SpeechEnhancementMode::Normal);
 * enhancer.process(inputBuffer, outputBuffer);
 * @endcode
 */
class AUDIOAI_API SpeechEnhancer {
public:
    /**
     * @brief Construct speech enhancer
     * @param sampleRate Audio sample rate (default 16000 Hz)
     */
    explicit SpeechEnhancer(size_t sampleRate = 16000);
    
    ~SpeechEnhancer();
    
    // Move semantics
    SpeechEnhancer(SpeechEnhancer&&) noexcept;
    SpeechEnhancer& operator=(SpeechEnhancer&&) noexcept;
    
    // Non-copyable
    SpeechEnhancer(const SpeechEnhancer&) = delete;
    SpeechEnhancer& operator=(const SpeechEnhancer&) = delete;
    
    /**
     * @brief Load the ONNX model
     * @param modelPath Path to speech_enhancer.onnx
     * @return Result indicating success or failure
     */
    Result loadModel(const std::string& modelPath);
    
    /**
     * @brief Check if model is loaded and ready
     */
    bool isReady() const;
    
    /**
     * @brief Set enhancement mode preset
     * @param mode Enhancement mode
     */
    void setMode(SpeechEnhancementMode mode);
    
    /**
     * @brief Get current enhancement mode
     */
    SpeechEnhancementMode getMode() const;
    
    /**
     * @brief Set enhancement parameters
     * @param params Parameters struct
     */
    void setParams(const SpeechEnhancerParams& params);
    
    /**
     * @brief Get current parameters
     */
    const SpeechEnhancerParams& getParams() const;
    
    /**
     * @brief Set enhancement strength
     * @param strength Value between 0 (off) and 1 (maximum)
     */
    void setStrength(float strength);
    
    /**
     * @brief Get current enhancement strength
     */
    float getStrength() const;
    
    /**
     * @brief Set dry/wet mix
     * @param mix 0 = fully dry, 1 = fully processed
     */
    void setMix(float mix);
    
    /**
     * @brief Get current dry/wet mix
     */
    float getMix() const;
    
    /**
     * @brief Process audio buffer
     * @param input Input audio buffer (reverberant)
     * @param output Output audio buffer (enhanced)
     */
    void process(const AudioBuffer& input, AudioBuffer& output);
    
    /**
     * @brief Process audio block (in-place capable)
     * @param input Input samples
     * @param output Output samples (can be same as input)
     * @param numSamples Number of samples to process
     */
    void processBlock(const float* input, float* output, size_t numSamples);
    
    /**
     * @brief Reset internal state
     */
    void reset();
    
    /**
     * @brief Get processing latency in samples
     */
    size_t getLatencySamples() const;
    
    /**
     * @brief Get estimated reverb time (RT60) of input
     * @return Estimated RT60 in seconds, or 0 if not available
     */
    float getEstimatedRT60() const;
    
    /**
     * @brief Get current reverb level estimate
     * @return Reverb level in dB
     */
    float getReverbLevel() const;

private:
    class Impl;
    std::unique_ptr<Impl> pImpl;
};

} // namespace AudioAI

#endif // AUDIOAI_SPEECHENHANCER_H

