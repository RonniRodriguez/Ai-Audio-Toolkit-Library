/**
 * @file AudioClassifier.cpp
 * @brief Audio classification implementation
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#include "AudioAI/processors/AudioClassifier.h"
#include "AudioAI/ai/InferenceEngine.h"
#include "AudioAI/dsp/spectral/MelSpectrogram.h"
#include <cmath>
#include <algorithm>
#include <numeric>

namespace AudioAI {

// ============================================================================
// AudioClassifier Implementation
// ============================================================================

class AudioClassifier::Impl {
public:
    size_t sampleRate;
    ClassificationTask task = ClassificationTask::SpeechMusic;
    
    std::unique_ptr<InferenceEngine> model;
    std::unique_ptr<MelSpectrogram> melSpec;
    
    std::vector<std::string> classNames;
    std::vector<ClassificationResult> results;
    
    // Feature buffers
    std::vector<std::vector<float>> melFrames;
    
    bool modelLoaded = false;
    float confidenceThreshold = 0.5f;
    
    Impl(size_t sampleRate)
        : sampleRate(sampleRate)
        , melSpec(std::make_unique<MelSpectrogram>(sampleRate, 1024, 256, 80))
    {
        // Default class names for speech/music
        classNames = {"speech", "music"};
    }
    
    // Simple DSP-based classification (without AI model)
    void classifyDSP(const std::vector<std::vector<float>>& mels) {
        if (mels.empty()) return;
        
        results.clear();
        
        // Compute simple statistics for classification
        float totalEnergy = 0.0f;
        float spectralCentroid = 0.0f;
        float spectralFlatness = 0.0f;
        
        size_t numFrames = mels.size();
        size_t numMels = mels[0].size();
        
        for (const auto& frame : mels) {
            float frameEnergy = 0.0f;
            float weightedSum = 0.0f;
            float geoMean = 0.0f;
            float arithMean = 0.0f;
            
            for (size_t i = 0; i < numMels; ++i) {
                float val = std::exp(frame[i]);  // Convert from log
                frameEnergy += val;
                weightedSum += val * i;
                arithMean += val;
                geoMean += std::log(val + 1e-10f);
            }
            
            arithMean /= numMels;
            geoMean = std::exp(geoMean / numMels);
            
            totalEnergy += frameEnergy;
            if (frameEnergy > 0) {
                spectralCentroid += weightedSum / frameEnergy;
            }
            if (arithMean > 0) {
                spectralFlatness += geoMean / arithMean;
            }
        }
        
        spectralCentroid /= numFrames;
        spectralFlatness /= numFrames;
        
        // Simple heuristic classification
        // Music tends to have higher spectral flatness and more energy variation
        // Speech tends to have lower spectral centroid
        
        float musicScore = 0.0f;
        float speechScore = 0.0f;
        
        // Spectral flatness: music typically more "noisy" in spectrum
        if (spectralFlatness > 0.3f) {
            musicScore += 0.3f;
        } else {
            speechScore += 0.3f;
        }
        
        // Spectral centroid: speech typically lower
        if (spectralCentroid < numMels / 3.0f) {
            speechScore += 0.4f;
        } else {
            musicScore += 0.4f;
        }
        
        // Normalize
        float total = speechScore + musicScore;
        if (total > 0) {
            speechScore /= total;
            musicScore /= total;
        }
        
        ClassificationResult speechResult;
        speechResult.className = "speech";
        speechResult.classIndex = 0;
        speechResult.confidence = speechScore;
        results.push_back(speechResult);
        
        ClassificationResult musicResult;
        musicResult.className = "music";
        musicResult.classIndex = 1;
        musicResult.confidence = musicScore;
        results.push_back(musicResult);
        
        // Sort by confidence
        std::sort(results.begin(), results.end(),
            [](const ClassificationResult& a, const ClassificationResult& b) {
                return a.confidence > b.confidence;
            });
    }
};

AudioClassifier::AudioClassifier(size_t sampleRate)
    : pImpl(std::make_unique<Impl>(sampleRate))
{
}

AudioClassifier::~AudioClassifier() = default;
AudioClassifier::AudioClassifier(AudioClassifier&&) noexcept = default;
AudioClassifier& AudioClassifier::operator=(AudioClassifier&&) noexcept = default;

Result AudioClassifier::loadModel(const std::string& modelPath) {
    try {
        pImpl->model = std::make_unique<InferenceEngine>();
        auto result = pImpl->model->loadModel(modelPath);
        if (result.isOk()) {
            pImpl->modelLoaded = true;
        }
        return result;
    } catch (const std::exception& e) {
        return Result::error(e.what());
    }
}

void AudioClassifier::setTask(ClassificationTask task) {
    pImpl->task = task;
    
    // Update class names based on task
    switch (task) {
        case ClassificationTask::SpeechMusic:
            pImpl->classNames = {"speech", "music"};
            break;
        case ClassificationTask::Emotion:
            pImpl->classNames = {"neutral", "happy", "sad", "angry", 
                                 "fearful", "disgusted", "surprised"};
            break;
        case ClassificationTask::Instrument:
            pImpl->classNames = {"piano", "guitar", "drums", "bass", 
                                 "violin", "flute", "voice", "other"};
            break;
        case ClassificationTask::SoundEvent:
            pImpl->classNames = {"speech", "music", "noise", "silence",
                                 "dog", "siren", "car", "bird"};
            break;
        case ClassificationTask::Genre:
            pImpl->classNames = {"rock", "pop", "jazz", "classical",
                                 "electronic", "hip-hop", "country", "metal"};
            break;
        default:
            break;
    }
}

ClassificationTask AudioClassifier::getTask() const {
    return pImpl->task;
}

void AudioClassifier::classify(const AudioBuffer& input) {
    pImpl->melFrames.clear();
    
    const float* data = input.getReadPointer(0);
    size_t numSamples = input.getNumSamples();
    
    // Extract mel spectrogram
    pImpl->melSpec->process(data, numSamples,
        [this](const float* mel, size_t frame) {
            std::vector<float> melFrame(mel, mel + 80);
            // Convert to log scale
            for (float& m : melFrame) {
                m = std::log(m + 1e-8f);
            }
            pImpl->melFrames.push_back(melFrame);
        });
    
    // Use AI model if loaded, otherwise fall back to DSP
    if (pImpl->modelLoaded) {
        // Run inference
        // (Implementation depends on model architecture)
    } else {
        pImpl->classifyDSP(pImpl->melFrames);
    }
}

const std::vector<ClassificationResult>& AudioClassifier::getResults() const {
    return pImpl->results;
}

ClassificationResult AudioClassifier::getTopResult() const {
    if (pImpl->results.empty()) {
        return ClassificationResult{"unknown", 0, 0.0f};
    }
    return pImpl->results[0];
}

void AudioClassifier::setConfidenceThreshold(float threshold) {
    pImpl->confidenceThreshold = std::clamp(threshold, 0.0f, 1.0f);
}

float AudioClassifier::getConfidenceThreshold() const {
    return pImpl->confidenceThreshold;
}

void AudioClassifier::setClassNames(const std::vector<std::string>& names) {
    pImpl->classNames = names;
}

const std::vector<std::string>& AudioClassifier::getClassNames() const {
    return pImpl->classNames;
}

void AudioClassifier::reset() {
    pImpl->melSpec->reset();
    pImpl->melFrames.clear();
    pImpl->results.clear();
}

} // namespace AudioAI



