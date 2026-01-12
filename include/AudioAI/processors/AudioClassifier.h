/**
 * @file AudioClassifier.h
 * @brief Audio classification
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#ifndef AUDIOAI_AUDIOCLASSIFIER_H
#define AUDIOAI_AUDIOCLASSIFIER_H

#include "AudioAI/Common.h"
#include "AudioAI/util/AudioBuffer.h"
#include <memory>
#include <string>
#include <vector>

namespace AudioAI {

enum class ClassificationTask {
    SpeechMusic, Emotion, Instrument, SoundEvent, Genre, Custom
};

struct ClassificationResult {
    std::string className;
    size_t classIndex;
    float confidence;
};

class AUDIOAI_API AudioClassifier {
public:
    AudioClassifier(size_t sampleRate = 16000);
    ~AudioClassifier();
    AudioClassifier(AudioClassifier&&) noexcept;
    AudioClassifier& operator=(AudioClassifier&&) noexcept;
    
    Result loadModel(const std::string& modelPath);
    
    void setTask(ClassificationTask task);
    ClassificationTask getTask() const;
    
    void classify(const AudioBuffer& input);
    
    const std::vector<ClassificationResult>& getResults() const;
    ClassificationResult getTopResult() const;
    
    void setConfidenceThreshold(float threshold);
    float getConfidenceThreshold() const;
    void setClassNames(const std::vector<std::string>& names);
    const std::vector<std::string>& getClassNames() const;
    
    void reset();
    
private:
    class Impl;
    std::unique_ptr<Impl> pImpl;
};

} // namespace AudioAI

#endif // AUDIOAI_AUDIOCLASSIFIER_H
