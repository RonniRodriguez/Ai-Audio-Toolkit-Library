/**
 * @file noise_reduction_demo.cpp
 * @brief Noise reduction demonstration with various modes
 * 
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#include <AudioAI/AudioAIToolkit.h>
#include <iostream>
#include <vector>
#include <cmath>

using namespace AudioAI;

int main() {
    std::cout << "Audio AI Toolkit - Noise Reduction Demo\n";
    std::cout << "========================================\n\n";
    
    AudioAI::initialize();
    
    constexpr float sampleRate = 48000.0f;
    constexpr size_t blockSize = 512;
    constexpr float duration = 2.0f;
    
    // Generate noisy speech-like signal
    size_t numSamples = static_cast<size_t>(duration * sampleRate);
    std::vector<float> noisyAudio(numSamples);
    std::vector<float> cleanedAudio(numSamples);
    
    // Simple "speech-like" signal: formants + noise
    for (size_t i = 0; i < numSamples; ++i) {
        float t = static_cast<float>(i) / sampleRate;
        
        // Simulated formants
        float f1 = 0.3f * std::sin(Constants::TWO_PI * 500.0f * t);
        float f2 = 0.2f * std::sin(Constants::TWO_PI * 1500.0f * t);
        float f3 = 0.1f * std::sin(Constants::TWO_PI * 2500.0f * t);
        
        // Amplitude modulation (syllables)
        float envelope = 0.5f + 0.5f * std::sin(Constants::TWO_PI * 3.0f * t);
        
        // Speech signal
        float speech = envelope * (f1 + f2 + f3);
        
        // Background noise
        float noise = 0.2f * (static_cast<float>(rand()) / RAND_MAX * 2.0f - 1.0f);
        
        noisyAudio[i] = speech + noise;
    }
    
    // Test different suppression modes
    const std::pair<NoiseSuppressionMode, const char*> modes[] = {
        {NoiseSuppressionMode::Light, "Light"},
        {NoiseSuppressionMode::Normal, "Normal"},
        {NoiseSuppressionMode::Aggressive, "Aggressive"},
        {NoiseSuppressionMode::Maximum, "Maximum"}
    };
    
    for (const auto& [mode, modeName] : modes) {
        NoiseSuppressor suppressor;
        suppressor.initialize(sampleRate, blockSize);
        suppressor.setMode(mode);
        
        // Reset output
        std::fill(cleanedAudio.begin(), cleanedAudio.end(), 0.0f);
        
        // Process
        size_t numBlocks = numSamples / blockSize;
        for (size_t b = 0; b < numBlocks; ++b) {
            suppressor.processBuffer(
                noisyAudio.data() + b * blockSize,
                cleanedAudio.data() + b * blockSize,
                blockSize
            );
        }
        
        // Measure results
        float inputRMS = 0.0f, outputRMS = 0.0f;
        for (size_t i = 0; i < numSamples; ++i) {
            inputRMS += noisyAudio[i] * noisyAudio[i];
            outputRMS += cleanedAudio[i] * cleanedAudio[i];
        }
        inputRMS = std::sqrt(inputRMS / numSamples);
        outputRMS = std::sqrt(outputRMS / numSamples);
        
        std::cout << modeName << " Mode:\n";
        std::cout << "  Strength: " << suppressor.getStrength() << "\n";
        std::cout << "  Input Level: " << linearToDb(inputRMS) << " dB\n";
        std::cout << "  Output Level: " << linearToDb(outputRMS) << " dB\n";
        std::cout << "  Reduction: " << (linearToDb(inputRMS) - linearToDb(outputRMS)) << " dB\n\n";
    }
    
    AudioAI::shutdown();
    
    std::cout << "Demo complete!\n";
    return 0;
}



