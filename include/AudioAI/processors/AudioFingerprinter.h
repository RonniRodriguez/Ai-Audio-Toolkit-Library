/**
 * @file AudioFingerprinter.h
 * @brief AI-powered audio fingerprinting for identification and matching
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#ifndef AUDIOAI_AUDIOFINGERPRINTER_H
#define AUDIOAI_AUDIOFINGERPRINTER_H

#include "AudioAI/Common.h"
#include "AudioAI/util/AudioBuffer.h"
#include <memory>
#include <string>
#include <vector>
#include <functional>

namespace AudioAI {

/**
 * @brief Audio fingerprint - compact representation of audio content
 */
struct AudioFingerprint {
    std::vector<float> embedding;    ///< 128-dim embedding vector
    float duration;                   ///< Duration of analyzed audio in seconds
    uint64_t hash;                    ///< Quick hash for fast comparison
    
    /**
     * @brief Compute similarity with another fingerprint
     * @param other The fingerprint to compare with
     * @return Cosine similarity in range [-1, 1], higher is more similar
     */
    float similarity(const AudioFingerprint& other) const;
    
    /**
     * @brief Check if fingerprints match within threshold
     * @param other The fingerprint to compare with
     * @param threshold Similarity threshold (default 0.8)
     * @return true if fingerprints are similar enough
     */
    bool matches(const AudioFingerprint& other, float threshold = 0.8f) const;
};

/**
 * @brief Match result from database query
 */
struct FingerprintMatch {
    std::string id;           ///< Identifier of matched item
    float similarity;         ///< Similarity score [0, 1]
    float timeOffset;         ///< Estimated time offset in seconds
    void* userData;           ///< User-provided data pointer
};

/**
 * @brief AI-powered audio fingerprinting for identification and matching
 * 
 * Generates compact embeddings from audio that can be used for:
 * - Audio identification (like Shazam)
 * - Duplicate detection
 * - Content-based audio retrieval
 * - Audio similarity search
 * 
 * Features:
 * - Robust to noise, compression, and time shifts
 * - Fast 128-dimensional embeddings
 * - Built-in database for matching
 * - Real-time capable
 * 
 * Usage:
 * @code
 * AudioFingerprinter fp(16000);
 * fp.loadModel("models/audio_fingerprint.onnx");
 * 
 * // Generate fingerprint
 * auto fingerprint = fp.fingerprint(audioBuffer);
 * 
 * // Add to database
 * fp.addToDatabase("song_id_123", fingerprint);
 * 
 * // Query database
 * auto matches = fp.query(unknownAudio, 5);
 * @endcode
 */
class AUDIOAI_API AudioFingerprinter {
public:
    /**
     * @brief Construct audio fingerprinter
     * @param sampleRate Audio sample rate (default 16000 Hz)
     */
    explicit AudioFingerprinter(size_t sampleRate = 16000);
    
    ~AudioFingerprinter();
    
    // Move semantics
    AudioFingerprinter(AudioFingerprinter&&) noexcept;
    AudioFingerprinter& operator=(AudioFingerprinter&&) noexcept;
    
    // Non-copyable
    AudioFingerprinter(const AudioFingerprinter&) = delete;
    AudioFingerprinter& operator=(const AudioFingerprinter&) = delete;
    
    /**
     * @brief Load the ONNX model
     * @param modelPath Path to audio_fingerprint.onnx
     * @return Result indicating success or failure
     */
    Result loadModel(const std::string& modelPath);
    
    /**
     * @brief Check if model is loaded and ready
     */
    bool isReady() const;
    
    // =========================================================================
    // Fingerprint Generation
    // =========================================================================
    
    /**
     * @brief Generate fingerprint from audio buffer
     * @param input Audio buffer to fingerprint
     * @return Generated fingerprint
     */
    AudioFingerprint fingerprint(const AudioBuffer& input);
    
    /**
     * @brief Generate fingerprint from raw samples
     * @param samples Audio samples
     * @param numSamples Number of samples
     * @return Generated fingerprint
     */
    AudioFingerprint fingerprint(const float* samples, size_t numSamples);
    
    /**
     * @brief Generate multiple fingerprints from long audio (sliding window)
     * @param input Audio buffer
     * @param windowSeconds Window size in seconds
     * @param hopSeconds Hop size in seconds
     * @return Vector of fingerprints with time positions
     */
    std::vector<std::pair<float, AudioFingerprint>> fingerprintWindowed(
        const AudioBuffer& input, float windowSeconds = 3.0f, float hopSeconds = 1.0f);
    
    // =========================================================================
    // Database Operations
    // =========================================================================
    
    /**
     * @brief Add fingerprint to internal database
     * @param id Unique identifier for this audio
     * @param fp Fingerprint to store
     * @param userData Optional user data pointer
     */
    void addToDatabase(const std::string& id, const AudioFingerprint& fp, 
                       void* userData = nullptr);
    
    /**
     * @brief Remove fingerprint from database
     * @param id Identifier to remove
     * @return true if found and removed
     */
    bool removeFromDatabase(const std::string& id);
    
    /**
     * @brief Clear all fingerprints from database
     */
    void clearDatabase();
    
    /**
     * @brief Get number of fingerprints in database
     */
    size_t getDatabaseSize() const;
    
    /**
     * @brief Query database for matches
     * @param fp Fingerprint to search for
     * @param maxResults Maximum number of results
     * @param threshold Minimum similarity threshold
     * @return Vector of matches sorted by similarity (descending)
     */
    std::vector<FingerprintMatch> query(const AudioFingerprint& fp, 
                                         size_t maxResults = 5,
                                         float threshold = 0.5f);
    
    /**
     * @brief Query database with audio buffer
     * @param input Audio to search for
     * @param maxResults Maximum number of results
     * @param threshold Minimum similarity threshold
     * @return Vector of matches
     */
    std::vector<FingerprintMatch> query(const AudioBuffer& input,
                                         size_t maxResults = 5,
                                         float threshold = 0.5f);
    
    // =========================================================================
    // Serialization
    // =========================================================================
    
    /**
     * @brief Save database to file
     * @param path File path
     * @return Result indicating success or failure
     */
    Result saveDatabase(const std::string& path);
    
    /**
     * @brief Load database from file
     * @param path File path
     * @return Result indicating success or failure
     */
    Result loadDatabase(const std::string& path);
    
    // =========================================================================
    // Configuration
    // =========================================================================
    
    /**
     * @brief Set embedding dimension (must match model)
     */
    void setEmbeddingDim(size_t dim);
    
    /**
     * @brief Get embedding dimension
     */
    size_t getEmbeddingDim() const;
    
    /**
     * @brief Reset internal state
     */
    void reset();

private:
    class Impl;
    std::unique_ptr<Impl> pImpl;
};

} // namespace AudioAI

#endif // AUDIOAI_AUDIOFINGERPRINTER_H

