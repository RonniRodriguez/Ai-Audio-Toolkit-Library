/**
 * @file beat_detection_demo.cpp
 * @brief Beat and BPM detection demonstration
 * 
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#include <AudioAI/AudioAIToolkit.h>
#include <iostream>
#include <vector>
#include <cmath>

using namespace AudioAI;

/**
 * @brief Generate a simple drum pattern at a given BPM
 */
std::vector<float> generateDrumPattern(float bpm, float durationSeconds, float sampleRate) {
    size_t numSamples = static_cast<size_t>(durationSeconds * sampleRate);
    std::vector<float> audio(numSamples, 0.0f);
    
    float beatsPerSecond = bpm / 60.0f;
    float samplesPerBeat = sampleRate / beatsPerSecond;
    
    // Generate kick on beats
    for (float beatPos = 0.0f; beatPos < durationSeconds * beatsPerSecond; beatPos += 1.0f) {
        size_t samplePos = static_cast<size_t>(beatPos * samplesPerBeat);
        
        // Kick drum: sine wave with fast decay
        for (size_t i = 0; i < 4000 && (samplePos + i) < numSamples; ++i) {
            float t = static_cast<float>(i) / sampleRate;
            float freq = 60.0f * std::exp(-t * 20.0f);  // Pitch drop
            float envelope = std::exp(-t * 10.0f);
            audio[samplePos + i] += 0.8f * envelope * std::sin(Constants::TWO_PI * freq * t);
        }
        
        // Hi-hat on off-beats
        size_t hihatPos = samplePos + static_cast<size_t>(samplesPerBeat / 2.0f);
        if (hihatPos < numSamples) {
            for (size_t i = 0; i < 1000 && (hihatPos + i) < numSamples; ++i) {
                float t = static_cast<float>(i) / sampleRate;
                float envelope = std::exp(-t * 30.0f);
                float noise = static_cast<float>(rand()) / RAND_MAX * 2.0f - 1.0f;
                audio[hihatPos + i] += 0.2f * envelope * noise;
            }
        }
    }
    
    return audio;
}

int main() {
    std::cout << "Audio AI Toolkit - Beat Detection Demo\n";
    std::cout << "=======================================\n\n";
    
    AudioAI::initialize();
    
    constexpr float sampleRate = 44100.0f;
    
    // Test with different BPMs
    const float testBPMs[] = {90.0f, 120.0f, 140.0f, 160.0f};
    
    BeatDetector detector;
    detector.initialize(sampleRate);
    detector.setMode(BeatDetectionMode::Hybrid);
    detector.setSensitivity(0.5f);
    
    for (float targetBPM : testBPMs) {
        std::cout << "Testing with " << targetBPM << " BPM drum pattern...\n";
        
        // Generate test audio
        auto audio = generateDrumPattern(targetBPM, 5.0f, sampleRate);
        
        // Analyze
        auto result = detector.analyze(audio.data(), audio.size());
        
        // Results
        float bpmError = std::abs(result.tempo.bpm - targetBPM);
        bool correct = bpmError < 2.0f || std::abs(result.tempo.bpm - targetBPM / 2) < 2.0f;
        
        std::cout << "  Target BPM: " << targetBPM << "\n";
        std::cout << "  Detected BPM: " << result.tempo.bpm << "\n";
        std::cout << "  Confidence: " << result.tempo.confidence * 100 << "%\n";
        std::cout << "  Beats found: " << result.beats.size() << "\n";
        std::cout << "  Result: " << (correct ? "PASS" : "FAIL") << "\n\n";
        
        // Print first few beats
        if (!result.beats.empty()) {
            std::cout << "  First 5 beats:\n";
            for (size_t i = 0; i < std::min(size_t(5), result.beats.size()); ++i) {
                std::cout << "    Beat " << i + 1 << ": " << result.beats[i].timeSeconds << "s"
                          << (result.beats[i].isDownbeat ? " (downbeat)" : "") << "\n";
            }
            std::cout << "\n";
        }
        
        detector.reset();
    }
    
    // Real-time tracking demo
    std::cout << "--- Real-time Beat Tracking ---\n";
    
    float bpm = 128.0f;
    auto audio = generateDrumPattern(bpm, 3.0f, sampleRate);
    
    detector.startTracking();
    
    size_t blockSize = 512;
    size_t numBlocks = audio.size() / blockSize;
    int beatCount = 0;
    
    for (size_t b = 0; b < numBlocks; ++b) {
        bool beatDetected = detector.processBlock(audio.data() + b * blockSize, blockSize);
        
        if (beatDetected) {
            beatCount++;
            float currentBpm = detector.getCurrentBpm();
            float phase = detector.getCurrentPhase();
            
            if (beatCount <= 10) {
                std::cout << "Beat " << beatCount << " at block " << b 
                          << " - BPM: " << currentBpm 
                          << " - Phase: " << phase << "\n";
            }
        }
    }
    
    detector.stopTracking();
    
    std::cout << "\nTotal beats detected: " << beatCount << "\n";
    std::cout << "Final BPM estimate: " << detector.getCurrentBpm() << "\n";
    
    AudioAI::shutdown();
    
    std::cout << "\nDemo complete!\n";
    return 0;
}



