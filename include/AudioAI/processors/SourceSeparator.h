#pragma once

#include <memory>
#include <vector>
#include <string>
#include <complex>

namespace AudioAI {

/**
 * @brief AI-powered source separation processor
 * 
 * Separates mixed audio into individual stems (vocals, instrumental).
 * Uses a U-Net style neural network operating on spectrograms.
 * 
 * Features:
 * - Real-time capable with streaming mode
 * - Vocals vs instrumental separation
 * - GPU acceleration when available
 * 
 * Usage:
 * @code
 * SourceSeparator separator;
 * separator.loadModel("models/source_separator.onnx");
 * 
 * auto [vocals, instrumental] = separator.separate(mixedAudio);
 * @endcode
 */
class SourceSeparator {
public:
    /**
     * @brief Separation mode
     */
    enum class Mode {
        VocalsInstrumental,  ///< 2-stem: vocals + instrumental
        FullSeparation       ///< 4-stem: vocals, drums, bass, other
    };
    
    /**
     * @brief Separation result
     */
    struct SeparationResult {
        std::vector<float> vocals;
        std::vector<float> instrumental;
        std::vector<float> drums;       // Only in FullSeparation mode
        std::vector<float> bass;        // Only in FullSeparation mode
        std::vector<float> other;       // Only in FullSeparation mode
    };
    
    /**
     * @brief Constructor
     * @param sampleRate Audio sample rate (default: 44100)
     * @param mode Separation mode
     */
    SourceSeparator(int sampleRate = 44100, Mode mode = Mode::VocalsInstrumental);
    
    /**
     * @brief Destructor
     */
    ~SourceSeparator();
    
    /**
     * @brief Load ONNX model
     * @param modelPath Path to .onnx model file
     * @return true if successful
     */
    bool loadModel(const std::string& modelPath);
    
    /**
     * @brief Check if model is loaded
     */
    bool isModelLoaded() const;
    
    /**
     * @brief Separate audio into stems
     * @param input Mixed audio samples
     * @return SeparationResult containing separated stems
     */
    SeparationResult separate(const std::vector<float>& input);
    
    /**
     * @brief Separate audio (simplified - returns just vocals)
     * @param input Mixed audio samples
     * @return Vocal track
     */
    std::vector<float> extractVocals(const std::vector<float>& input);
    
    /**
     * @brief Separate audio (simplified - returns just instrumental)
     * @param input Mixed audio samples
     * @return Instrumental track
     */
    std::vector<float> extractInstrumental(const std::vector<float>& input);
    
    /**
     * @brief Process in streaming mode (for real-time)
     * @param input Input chunk
     * @param outputVocals Output vocals chunk
     * @param outputInstrumental Output instrumental chunk
     */
    void processStreaming(const std::vector<float>& input,
                         std::vector<float>& outputVocals,
                         std::vector<float>& outputInstrumental);
    
    /**
     * @brief Reset internal state (for streaming mode)
     */
    void reset();
    
    /**
     * @brief Get current separation mode
     */
    Mode getMode() const { return mode_; }
    
    /**
     * @brief Get sample rate
     */
    int getSampleRate() const { return sampleRate_; }
    
    /**
     * @brief Get FFT size used by the model
     */
    int getFFTSize() const { return fftSize_; }
    
    /**
     * @brief Get hop size used by the model
     */
    int getHopSize() const { return hopSize_; }
    
    /**
     * @brief Set mix amount for blending original with separated
     * @param amount 0.0 = original, 1.0 = fully separated
     */
    void setMixAmount(float amount) { mixAmount_ = amount; }
    
    /**
     * @brief Get current mix amount
     */
    float getMixAmount() const { return mixAmount_; }

private:
    struct Impl;
    std::unique_ptr<Impl> pImpl_;
    
    int sampleRate_;
    Mode mode_;
    int fftSize_ = 2048;
    int hopSize_ = 512;
    float mixAmount_ = 1.0f;
    
    // STFT helpers
    std::vector<std::complex<float>> computeSTFT(const std::vector<float>& audio);
    std::vector<float> computeISTFT(const std::vector<std::complex<float>>& spec);
};

} // namespace AudioAI

