#pragma once

#include <memory>
#include <vector>
#include <string>

namespace AudioAI {

/**
 * @brief AI-powered Voice Activity Detection (VAD) processor
 * 
 * Detects speech vs non-speech in audio using a lightweight CNN.
 * Optimized for real-time inference.
 * 
 * Features:
 * - Frame-level speech detection
 * - Configurable threshold
 * - Smoothing for stable output
 * - GPU acceleration when available
 * 
 * Usage:
 * @code
 * VoiceActivityDetector vad;
 * vad.loadModel("models/vad.onnx");
 * 
 * bool isSpeech = vad.detect(audioFrame);
 * // or get probability
 * float prob = vad.getSpeechProbability(audioFrame);
 * @endcode
 */
class VoiceActivityDetector {
public:
    /**
     * @brief VAD result with timing information
     */
    struct VADResult {
        bool isSpeech;           ///< True if speech detected
        float probability;       ///< Speech probability [0, 1]
        double startTime;        ///< Start time in seconds
        double endTime;          ///< End time in seconds
    };
    
    /**
     * @brief Speech segment with start/end times
     */
    struct SpeechSegment {
        double startTime;        ///< Segment start time in seconds
        double endTime;          ///< Segment end time in seconds
        float avgProbability;    ///< Average speech probability
    };

public:
    VoiceActivityDetector();
    ~VoiceActivityDetector();
    
    // Non-copyable
    VoiceActivityDetector(const VoiceActivityDetector&) = delete;
    VoiceActivityDetector& operator=(const VoiceActivityDetector&) = delete;
    
    // Movable
    VoiceActivityDetector(VoiceActivityDetector&&) noexcept;
    VoiceActivityDetector& operator=(VoiceActivityDetector&&) noexcept;
    
    /**
     * @brief Load ONNX model
     * @param modelPath Path to .onnx file
     * @return true if loaded successfully
     */
    bool loadModel(const std::string& modelPath);
    
    /**
     * @brief Check if model is loaded
     */
    bool isModelLoaded() const;
    
    /**
     * @brief Detect speech in audio frame
     * @param audioData Audio samples (mono, 16kHz)
     * @param numSamples Number of samples
     * @return true if speech detected
     */
    bool detect(const float* audioData, size_t numSamples);
    
    /**
     * @brief Get speech probability for audio frame
     * @param audioData Audio samples (mono, 16kHz)
     * @param numSamples Number of samples
     * @return Speech probability [0, 1]
     */
    float getSpeechProbability(const float* audioData, size_t numSamples);
    
    /**
     * @brief Process entire audio buffer and get speech segments
     * @param audioData Audio samples (mono, 16kHz)
     * @param numSamples Number of samples
     * @param sampleRate Sample rate
     * @return Vector of speech segments
     */
    std::vector<SpeechSegment> getSegments(
        const float* audioData, 
        size_t numSamples,
        int sampleRate = 16000
    );
    
    /**
     * @brief Process audio and return frame-by-frame results
     * @param audioData Audio samples
     * @param numSamples Number of samples
     * @param sampleRate Sample rate
     * @return Vector of VAD results per frame
     */
    std::vector<VADResult> processFrames(
        const float* audioData,
        size_t numSamples,
        int sampleRate = 16000
    );
    
    // Configuration
    
    /**
     * @brief Set detection threshold
     * @param threshold Probability threshold [0, 1], default 0.5
     */
    void setThreshold(float threshold);
    
    /**
     * @brief Get current threshold
     */
    float getThreshold() const;
    
    /**
     * @brief Set smoothing window size
     * @param windowSize Number of frames for smoothing, default 5
     */
    void setSmoothingWindow(int windowSize);
    
    /**
     * @brief Set minimum speech segment duration
     * @param durationMs Minimum duration in milliseconds
     */
    void setMinSpeechDuration(int durationMs);
    
    /**
     * @brief Set minimum silence duration to split segments
     * @param durationMs Minimum silence duration in milliseconds
     */
    void setMinSilenceDuration(int durationMs);
    
    /**
     * @brief Reset internal state (for streaming)
     */
    void reset();

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
    
    // Internal processing
    std::vector<float> computeMelSpectrogram(const float* audioData, size_t numSamples);
    float runInference(const std::vector<float>& melFrames);
};

} // namespace AudioAI

