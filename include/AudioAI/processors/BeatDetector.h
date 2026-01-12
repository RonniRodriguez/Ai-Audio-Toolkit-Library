/**
 * @file BeatDetector.h
 * @brief Beat and BPM detection
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#ifndef AUDIOAI_BEATDETECTOR_H
#define AUDIOAI_BEATDETECTOR_H

#include "AudioAI/Common.h"
#include "AudioAI/util/AudioBuffer.h"
#include <memory>
#include <string>
#include <vector>

namespace AudioAI {

enum class BeatDetectionMode { DSP, AI, Hybrid };

struct Beat {
    double timeSeconds;
    size_t samplePosition;
    float strength;
    bool isDownbeat;
    int beatInMeasure;
};

struct TempoEstimate {
    float bpm;
    float confidence;
    float bpmAlternate;
    int beatsPerMeasure;
    int beatUnit;
};

class AUDIOAI_API BeatDetector {
public:
    BeatDetector(size_t sampleRate = 44100);
    ~BeatDetector();
    BeatDetector(BeatDetector&&) noexcept;
    BeatDetector& operator=(BeatDetector&&) noexcept;
    
    Result loadModel(const std::string& modelPath);
    
    void setMode(BeatDetectionMode mode);
    BeatDetectionMode getMode() const;
    
    void analyze(const AudioBuffer& input);
    
    TempoEstimate getTempo() const;
    const std::vector<Beat>& getBeats() const;
    
    float processRealtime(const float* input, size_t numSamples);
    
    void reset();
    void setTempoRange(float minBpm, float maxBpm);
    void setSensitivity(float sensitivity);
    
private:
    class Impl;
    std::unique_ptr<Impl> pImpl;
};

} // namespace AudioAI

#endif // AUDIOAI_BEATDETECTOR_H
