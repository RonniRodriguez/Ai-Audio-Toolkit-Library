/**
 * @file file_processing.cpp
 * @brief Offline audio file processing demonstration
 * 
 * This example shows how to use the Audio AI Toolkit for processing
 * audio files (non-real-time batch processing).
 * 
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#include <AudioAI/AudioAIToolkit.h>
#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>

using namespace AudioAI;

constexpr float SAMPLE_RATE = 44100.0f;

/**
 * @brief Generate test audio (music-like signal with multiple frequencies)
 */
std::vector<float> generateTestAudio(float durationSeconds) {
    size_t numSamples = static_cast<size_t>(durationSeconds * SAMPLE_RATE);
    std::vector<float> audio(numSamples);
    
    // Chord frequencies (C major: C4, E4, G4)
    const float frequencies[] = {261.63f, 329.63f, 392.00f};
    
    for (size_t i = 0; i < numSamples; ++i) {
        float t = static_cast<float>(i) / SAMPLE_RATE;
        float sample = 0.0f;
        
        // Sum of sine waves
        for (float freq : frequencies) {
            sample += 0.2f * std::sin(Constants::TWO_PI * freq * t);
        }
        
        // Add some percussion (simple decay envelope)
        float beatTime = std::fmod(t, 0.5f);
        float envelope = std::exp(-beatTime * 10.0f);
        sample += 0.3f * envelope * (static_cast<float>(rand()) / RAND_MAX * 2.0f - 1.0f);
        
        // Add background noise
        sample += 0.1f * (static_cast<float>(rand()) / RAND_MAX * 2.0f - 1.0f);
        
        audio[i] = sample;
    }
    
    return audio;
}

void printProgress(size_t current, size_t total, const std::string& task) {
    float percent = 100.0f * static_cast<float>(current) / static_cast<float>(total);
    std::cout << "\r" << task << ": " << static_cast<int>(percent) << "% complete" << std::flush;
}

int main() {
    std::cout << "===========================================\n";
    std::cout << "  Audio AI Toolkit - File Processing Demo\n";
    std::cout << "  Version " << AUDIOAI_VERSION_STRING << "\n";
    std::cout << "===========================================\n\n";
    
    // Initialize
    AudioAI::initialize();
    
    // Generate test audio
    std::cout << "Generating 10 seconds of test audio...\n";
    auto testAudio = generateTestAudio(10.0f);
    std::cout << "Generated " << testAudio.size() << " samples\n\n";
    
    // ========================================
    // 1. Beat Detection
    // ========================================
    std::cout << "--- Beat Detection ---\n";
    
    BeatDetector beatDetector;
    beatDetector.initialize(SAMPLE_RATE);
    beatDetector.setBpmRange(60.0f, 180.0f);
    
    auto beatStart = std::chrono::high_resolution_clock::now();
    
    auto beatResult = beatDetector.analyze(testAudio.data(), testAudio.size(),
        [](size_t current, size_t total) {
            printProgress(current, total, "Beat detection");
            return true;
        });
    
    auto beatEnd = std::chrono::high_resolution_clock::now();
    auto beatTime = std::chrono::duration<double, std::milli>(beatEnd - beatStart).count();
    
    std::cout << "\n";
    std::cout << "BPM: " << beatResult.tempo.bpm << " (confidence: " 
              << beatResult.tempo.confidence * 100 << "%)\n";
    std::cout << "Beats detected: " << beatResult.beats.size() << "\n";
    std::cout << "Processing time: " << beatTime << " ms\n\n";
    
    // ========================================
    // 2. Key Detection
    // ========================================
    std::cout << "--- Key Detection ---\n";
    
    KeyDetector keyDetector;
    keyDetector.initialize(SAMPLE_RATE);
    
    auto keyStart = std::chrono::high_resolution_clock::now();
    
    auto keyResult = keyDetector.detect(testAudio.data(), testAudio.size(),
        [](size_t current, size_t total) {
            printProgress(current, total, "Key detection");
            return true;
        });
    
    auto keyEnd = std::chrono::high_resolution_clock::now();
    auto keyTime = std::chrono::duration<double, std::milli>(keyEnd - keyStart).count();
    
    std::cout << "\n";
    std::cout << "Key: " << keyResult.primaryKey.getName() << " (confidence: "
              << keyResult.primaryKey.confidence * 100 << "%)\n";
    std::cout << "Camelot: " << keyResult.primaryKey.getCamelotCode() << "\n";
    std::cout << "Processing time: " << keyTime << " ms\n\n";
    
    // ========================================
    // 3. Audio Classification
    // ========================================
    std::cout << "--- Audio Classification ---\n";
    
    AudioClassifier classifier;
    classifier.initialize(SAMPLE_RATE, ClassificationTask::SpeechMusic);
    
    auto classStart = std::chrono::high_resolution_clock::now();
    
    auto classResult = classifier.classify(testAudio.data(), testAudio.size());
    
    auto classEnd = std::chrono::high_resolution_clock::now();
    auto classTime = std::chrono::duration<double, std::milli>(classEnd - classStart).count();
    
    std::cout << "Classification: " << classResult.top().label << " (confidence: "
              << classResult.top().confidence * 100 << "%)\n";
    std::cout << "Processing time: " << classTime << " ms\n\n";
    
    // ========================================
    // 4. Noise Suppression (Batch)
    // ========================================
    std::cout << "--- Noise Suppression ---\n";
    
    NoiseSuppressor suppressor;
    suppressor.initialize(SAMPLE_RATE, 512);
    suppressor.setMode(NoiseSuppressionMode::Normal);
    
    std::vector<float> cleanedAudio(testAudio.size());
    
    auto nsStart = std::chrono::high_resolution_clock::now();
    
    // Process in blocks
    size_t blockSize = 512;
    size_t numBlocks = testAudio.size() / blockSize;
    
    for (size_t b = 0; b < numBlocks; ++b) {
        suppressor.processBuffer(
            testAudio.data() + b * blockSize,
            cleanedAudio.data() + b * blockSize,
            blockSize
        );
        
        if (b % 100 == 0) {
            printProgress(b, numBlocks, "Noise suppression");
        }
    }
    
    auto nsEnd = std::chrono::high_resolution_clock::now();
    auto nsTime = std::chrono::duration<double, std::milli>(nsEnd - nsStart).count();
    
    std::cout << "\n";
    
    // Calculate noise reduction
    float inputRMS = 0.0f, outputRMS = 0.0f;
    for (size_t i = 0; i < testAudio.size(); ++i) {
        inputRMS += testAudio[i] * testAudio[i];
        outputRMS += cleanedAudio[i] * cleanedAudio[i];
    }
    inputRMS = std::sqrt(inputRMS / testAudio.size());
    outputRMS = std::sqrt(outputRMS / cleanedAudio.size());
    
    std::cout << "Input RMS: " << linearToDb(inputRMS) << " dB\n";
    std::cout << "Output RMS: " << linearToDb(outputRMS) << " dB\n";
    std::cout << "Processing time: " << nsTime << " ms\n";
    std::cout << "Real-time factor: " << (10000.0 / nsTime) << "x\n\n";
    
    // ========================================
    // 5. Auto EQ Analysis
    // ========================================
    std::cout << "--- Auto EQ Analysis ---\n";
    
    AutoEQ autoEQ;
    autoEQ.initialize(SAMPLE_RATE, 512);
    autoEQ.setProfile(EQProfile::Music);
    
    auto eqStart = std::chrono::high_resolution_clock::now();
    
    auto eqAnalysis = autoEQ.analyze(testAudio.data(), testAudio.size());
    
    auto eqEnd = std::chrono::high_resolution_clock::now();
    auto eqTime = std::chrono::duration<double, std::milli>(eqEnd - eqStart).count();
    
    std::cout << "Loudness: " << eqAnalysis.overallLoudness << " LUFS\n";
    std::cout << "Tonal Balance: " << eqAnalysis.tonalBalance << "\n";
    std::cout << "Suggested EQ bands:\n";
    for (const auto& band : eqAnalysis.suggestedBands) {
        std::cout << "  " << band.frequency << " Hz: " << band.gain << " dB\n";
    }
    std::cout << "Processing time: " << eqTime << " ms\n\n";
    
    // Cleanup
    AudioAI::shutdown();
    
    std::cout << "===========================================\n";
    std::cout << "  Demo complete!\n";
    std::cout << "===========================================\n";
    
    return 0;
}



