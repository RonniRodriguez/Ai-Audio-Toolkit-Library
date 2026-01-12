/**
 * @file realtime_demo.cpp
 * @brief Real-time audio processing demonstration
 * 
 * This example shows how to use the Audio AI Toolkit for real-time
 * audio processing in an audio callback context.
 * 
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#include <AudioAI/AudioAIToolkit.h>
#include <iostream>
#include <thread>
#include <chrono>
#include <atomic>
#include <cmath>

using namespace AudioAI;

// Simulated audio callback parameters
constexpr float SAMPLE_RATE = 48000.0f;
constexpr size_t BLOCK_SIZE = 512;
constexpr size_t NUM_CHANNELS = 2;

// Global processors
NoiseSuppressor g_noiseSuppressor;
VoiceTransformer g_voiceTransformer;
AutoEQ g_autoEQ;

std::atomic<bool> g_running{true};

/**
 * @brief Simulated audio callback
 * 
 * In a real application, this would be called by your audio driver
 * (e.g., JUCE, PortAudio, ASIO, CoreAudio, etc.)
 */
void audioCallback(const float* input, float* output, size_t numSamples) {
    // Process left channel
    g_noiseSuppressor.processBuffer(input, output, numSamples);
    
    // For stereo, process right channel too
    if (NUM_CHANNELS > 1) {
        g_noiseSuppressor.processBuffer(input + numSamples, output + numSamples, numSamples);
    }
}

/**
 * @brief Generate test signal (sine wave with noise)
 */
void generateTestSignal(float* buffer, size_t numSamples, float frequency, float noiseLevel) {
    static float phase = 0.0f;
    float phaseIncrement = Constants::TWO_PI * frequency / SAMPLE_RATE;
    
    for (size_t i = 0; i < numSamples; ++i) {
        // Clean sine wave
        float signal = 0.5f * std::sin(phase);
        
        // Add noise
        float noise = noiseLevel * (static_cast<float>(rand()) / RAND_MAX * 2.0f - 1.0f);
        
        buffer[i] = signal + noise;
        
        phase += phaseIncrement;
        if (phase >= Constants::TWO_PI) {
            phase -= Constants::TWO_PI;
        }
    }
}

/**
 * @brief Calculate RMS level of buffer
 */
float calculateRMS(const float* buffer, size_t numSamples) {
    float sum = 0.0f;
    for (size_t i = 0; i < numSamples; ++i) {
        sum += buffer[i] * buffer[i];
    }
    return std::sqrt(sum / static_cast<float>(numSamples));
}

int main() {
    std::cout << "===========================================\n";
    std::cout << "  Audio AI Toolkit - Real-time Demo\n";
    std::cout << "  Version " << AUDIOAI_VERSION_STRING << "\n";
    std::cout << "===========================================\n\n";
    
    // Initialize the library
    if (!AudioAI::initialize()) {
        std::cerr << "Failed to initialize Audio AI Toolkit\n";
        return 1;
    }
    
    // Initialize noise suppressor
    auto result = g_noiseSuppressor.initialize(SAMPLE_RATE, BLOCK_SIZE);
    if (!result) {
        std::cerr << "Failed to initialize NoiseSuppressor: " << result.errorString() << "\n";
        return 1;
    }
    
    g_noiseSuppressor.setMode(NoiseSuppressionMode::Normal);
    g_noiseSuppressor.setStrength(0.8f);
    
    std::cout << "Noise Suppressor initialized:\n";
    std::cout << "  Sample Rate: " << g_noiseSuppressor.getSampleRate() << " Hz\n";
    std::cout << "  Block Size: " << g_noiseSuppressor.getBlockSize() << " samples\n";
    std::cout << "  Latency: " << g_noiseSuppressor.getLatency() << " samples ("
              << (g_noiseSuppressor.getLatency() * 1000.0f / SAMPLE_RATE) << " ms)\n\n";
    
    // Allocate buffers
    std::vector<float> inputBuffer(BLOCK_SIZE);
    std::vector<float> outputBuffer(BLOCK_SIZE);
    
    std::cout << "Processing test signal (5 seconds)...\n";
    std::cout << "Signal: 440 Hz sine wave + noise\n\n";
    
    // Process for 5 seconds
    int numBlocks = static_cast<int>(5.0f * SAMPLE_RATE / BLOCK_SIZE);
    
    for (int block = 0; block < numBlocks && g_running; ++block) {
        // Generate noisy test signal
        generateTestSignal(inputBuffer.data(), BLOCK_SIZE, 440.0f, 0.3f);
        
        // Measure input level
        float inputRMS = calculateRMS(inputBuffer.data(), BLOCK_SIZE);
        
        // Process
        g_noiseSuppressor.processBuffer(inputBuffer.data(), outputBuffer.data(), BLOCK_SIZE);
        
        // Measure output level
        float outputRMS = calculateRMS(outputBuffer.data(), BLOCK_SIZE);
        
        // Print progress every 100 blocks
        if (block % 100 == 0) {
            float inputDb = linearToDb(inputRMS);
            float outputDb = linearToDb(outputRMS);
            float reduction = inputDb - outputDb;
            
            std::cout << "Block " << block << "/" << numBlocks 
                      << " - Input: " << inputDb << " dB"
                      << " - Output: " << outputDb << " dB"
                      << " - Noise Reduction: " << reduction << " dB\n";
        }
    }
    
    std::cout << "\nProcessing complete!\n";
    
    // Get spectral mask for visualization
    auto mask = g_noiseSuppressor.getSpectralMask();
    std::cout << "\nSpectral Mask (first 10 bins):\n";
    for (size_t i = 0; i < std::min(size_t(10), mask.size()); ++i) {
        std::cout << "  Bin " << i << ": " << mask[i] << "\n";
    }
    
    // Cleanup
    g_noiseSuppressor.release();
    AudioAI::shutdown();
    
    std::cout << "\nDemo complete. Goodbye!\n";
    return 0;
}



