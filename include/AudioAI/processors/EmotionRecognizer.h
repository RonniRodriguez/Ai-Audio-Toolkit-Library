#pragma once

#include <memory>
#include <vector>
#include <string>
#include <array>

namespace AudioAI {

/**
 * @brief AI-powered speech emotion recognition processor
 * 
 * Detects emotions from speech audio using a CNN-based neural network.
 * 
 * Supported emotions:
 * - Neutral, Calm, Happy, Sad, Angry, Fearful, Disgust, Surprised
 * 
 * Features:
 * - Real-time capable
 * - Confidence scores for each emotion
 * - GPU acceleration when available
 * 
 * Usage:
 * @code
 * EmotionRecognizer recognizer;
 * recognizer.loadModel("models/emotion_recognizer.onnx");
 * 
 * auto result = recognizer.recognize(audioBuffer);
 * std::cout << "Emotion: " << result.emotion << " (" << result.confidence << ")" << std::endl;
 * @endcode
 */
class EmotionRecognizer {
public:
    /**
     * @brief Emotion categories
     */
    enum class Emotion {
        Neutral = 0,
        Calm,
        Happy,
        Sad,
        Angry,
        Fearful,
        Disgust,
        Surprised,
        Unknown
    };
    
    /**
     * @brief Recognition result
     */
    struct Result {
        Emotion emotion;              ///< Detected emotion
        float confidence;             ///< Confidence score (0-1)
        std::array<float, 8> scores;  ///< Scores for all emotions
        
        /**
         * @brief Get emotion as string
         */
        std::string emotionString() const {
            static const char* names[] = {
                "neutral", "calm", "happy", "sad",
                "angry", "fearful", "disgust", "surprised", "unknown"
            };
            return names[static_cast<int>(emotion)];
        }
    };
    
    /**
     * @brief Configuration parameters
     */
    struct Config {
        int sampleRate = 16000;       ///< Expected sample rate
        float minConfidence = 0.3f;   ///< Minimum confidence threshold
        float analysisDuration = 3.0f; ///< Analysis window duration in seconds
    };

public:
    EmotionRecognizer();
    ~EmotionRecognizer();
    
    // Prevent copying
    EmotionRecognizer(const EmotionRecognizer&) = delete;
    EmotionRecognizer& operator=(const EmotionRecognizer&) = delete;
    
    // Allow moving
    EmotionRecognizer(EmotionRecognizer&&) noexcept;
    EmotionRecognizer& operator=(EmotionRecognizer&&) noexcept;
    
    /**
     * @brief Load ONNX model
     * @param modelPath Path to the ONNX model file
     * @return true if successful
     */
    bool loadModel(const std::string& modelPath);
    
    /**
     * @brief Check if model is loaded
     */
    bool isModelLoaded() const;
    
    /**
     * @brief Recognize emotion from audio buffer
     * @param audioData Mono audio samples
     * @param numSamples Number of samples
     * @return Recognition result
     */
    Result recognize(const float* audioData, size_t numSamples);
    
    /**
     * @brief Recognize emotion from audio buffer (vector version)
     */
    Result recognize(const std::vector<float>& audioData);
    
    /**
     * @brief Get configuration
     */
    Config& config() { return m_config; }
    const Config& config() const { return m_config; }
    
    /**
     * @brief Get emotion name from enum
     */
    static std::string emotionToString(Emotion emotion);
    
    /**
     * @brief Get emotion enum from name
     */
    static Emotion stringToEmotion(const std::string& name);

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
    Config m_config;
    
    /**
     * @brief Compute mel spectrogram from audio
     */
    std::vector<float> computeMelSpectrogram(const float* audioData, size_t numSamples);
};

} // namespace AudioAI

