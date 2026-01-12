#pragma once

#include "AudioAI/core/AudioBuffer.h"
#include "AudioAI/core/ONNXInference.h"
#include <memory>
#include <string>
#include <vector>
#include <array>

namespace AudioAI {

/**
 * @brief Music genre classification result
 */
struct GenreResult {
    std::string genre;      ///< Predicted genre name
    float confidence;       ///< Confidence score (0-1)
    int genreIndex;         ///< Genre index (0-9)
};

/**
 * @brief Music Genre Classifier
 * 
 * Classifies music audio into 10 genres using a CNN model.
 * 
 * Supported genres:
 * - blues, classical, country, disco, hiphop
 * - jazz, metal, pop, reggae, rock
 * 
 * Example usage:
 * @code
 * GenreClassifier classifier;
 * classifier.loadModel("models/genre_classifier.onnx");
 * 
 * AudioBuffer music = loadAudio("song.wav");
 * GenreResult result = classifier.classify(music);
 * 
 * std::cout << "Genre: " << result.genre 
 *           << " (" << result.confidence * 100 << "%)" << std::endl;
 * @endcode
 */
class GenreClassifier {
public:
    /// Number of supported genres
    static constexpr int NUM_GENRES = 10;
    
    /// Genre names
    static constexpr std::array<const char*, NUM_GENRES> GENRE_NAMES = {
        "blues", "classical", "country", "disco", "hiphop",
        "jazz", "metal", "pop", "reggae", "rock"
    };
    
    GenreClassifier();
    ~GenreClassifier();
    
    /**
     * @brief Load the ONNX model
     * @param modelPath Path to the genre_classifier.onnx file
     * @return true if model loaded successfully
     */
    bool loadModel(const std::string& modelPath);
    
    /**
     * @brief Check if model is loaded and ready
     */
    bool isReady() const;
    
    /**
     * @brief Classify the genre of an audio buffer
     * @param audio Input audio (any length, will be segmented internally)
     * @return GenreResult with predicted genre and confidence
     */
    GenreResult classify(const AudioBuffer& audio);
    
    /**
     * @brief Get probabilities for all genres
     * @param audio Input audio
     * @return Vector of probabilities for each genre (same order as GENRE_NAMES)
     */
    std::vector<float> getGenreProbabilities(const AudioBuffer& audio);
    
    /**
     * @brief Get top N genre predictions
     * @param audio Input audio
     * @param topN Number of top predictions to return
     * @return Vector of GenreResults sorted by confidence (highest first)
     */
    std::vector<GenreResult> getTopGenres(const AudioBuffer& audio, int topN = 3);
    
    /**
     * @brief Get genre name by index
     * @param index Genre index (0-9)
     * @return Genre name or empty string if invalid index
     */
    static std::string getGenreName(int index);
    
    /**
     * @brief Get genre index by name
     * @param name Genre name (case-insensitive)
     * @return Genre index or -1 if not found
     */
    static int getGenreIndex(const std::string& name);
    
    /**
     * @brief Set the sample rate for processing
     * @param sampleRate Sample rate in Hz (default: 22050)
     */
    void setSampleRate(int sampleRate);
    
    /**
     * @brief Set the analysis duration
     * @param seconds Duration in seconds (default: 3.0)
     */
    void setAnalysisDuration(float seconds);

private:
    class Impl;
    std::unique_ptr<Impl> m_impl;
    
    bool m_modelLoaded;
    int m_sampleRate;
    float m_analysisDuration;
    
    // Mel spectrogram parameters
    static constexpr int N_FFT = 2048;
    static constexpr int HOP_LENGTH = 512;
    static constexpr int N_MELS = 128;
    
    // Internal methods
    std::vector<float> computeMelSpectrogram(const float* audio, size_t numSamples);
    std::vector<float> runInference(const std::vector<float>& melSpec);
    void softmax(std::vector<float>& logits);
};

} // namespace AudioAI

