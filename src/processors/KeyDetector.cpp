/**
 * @file KeyDetector.cpp
 * @brief Musical key detection implementation
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#include "AudioAI/processors/KeyDetector.h"
#include "AudioAI/ai/InferenceEngine.h"
#include "AudioAI/dsp/spectral/ChromaFeatures.h"
#include <cmath>
#include <algorithm>
#include <numeric>

namespace AudioAI {

// ============================================================================
// Key Profile Templates (Krumhansl-Schmuckler)
// ============================================================================

namespace {

// Major key profile
const float MAJOR_PROFILE[] = {
    6.35f, 2.23f, 3.48f, 2.33f, 4.38f, 4.09f,
    2.52f, 5.19f, 2.39f, 3.66f, 2.29f, 2.88f
};

// Minor key profile  
const float MINOR_PROFILE[] = {
    6.33f, 2.68f, 3.52f, 5.38f, 2.60f, 3.53f,
    2.54f, 4.75f, 3.98f, 2.69f, 3.34f, 3.17f
};

const char* KEY_NAMES[] = {
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"
};

// Rotate array by n positions
void rotateProfile(const float* src, float* dst, int shift, size_t size) {
    for (size_t i = 0; i < size; ++i) {
        dst[i] = src[(i + size - shift) % size];
    }
}

// Pearson correlation
float correlation(const float* x, const float* y, size_t n) {
    float sumX = 0, sumY = 0, sumXY = 0, sumX2 = 0, sumY2 = 0;
    
    for (size_t i = 0; i < n; ++i) {
        sumX += x[i];
        sumY += y[i];
        sumXY += x[i] * y[i];
        sumX2 += x[i] * x[i];
        sumY2 += y[i] * y[i];
    }
    
    float num = n * sumXY - sumX * sumY;
    float den = std::sqrt((n * sumX2 - sumX * sumX) * (n * sumY2 - sumY * sumY));
    
    return (den > 0) ? num / den : 0.0f;
}

} // anonymous namespace

// ============================================================================
// KeyDetector Implementation
// ============================================================================

class KeyDetector::Impl {
public:
    size_t sampleRate;
    KeyDetectionMode mode = KeyDetectionMode::Hybrid;
    
    std::unique_ptr<InferenceEngine> model;
    std::unique_ptr<ChromaFeatures> chromaExtractor;
    
    // Accumulated chroma
    std::vector<float> chromaSum;
    size_t chromaFrames = 0;
    
    // Detection results
    KeyResult currentKey;
    
    bool modelLoaded = false;
    
    Impl(size_t sampleRate)
        : sampleRate(sampleRate)
        , chromaExtractor(std::make_unique<ChromaFeatures>(sampleRate, 4096, 512))
        , chromaSum(12, 0.0f)
    {
        currentKey.key = MusicalKey::C_Major;
        currentKey.confidence = 0.0f;
    }
    
    void detectKey() {
        if (chromaFrames == 0) return;
        
        // Average chroma
        std::vector<float> avgChroma(12);
        for (size_t i = 0; i < 12; ++i) {
            avgChroma[i] = chromaSum[i] / chromaFrames;
        }
        
        // Normalize
        float sum = std::accumulate(avgChroma.begin(), avgChroma.end(), 0.0f);
        if (sum > 0) {
            for (float& c : avgChroma) c /= sum;
        }
        
        // Compare with all 24 key profiles
        float bestCorr = -1.0f;
        int bestKey = 0;
        bool isMajor = true;
        
        float rotatedProfile[12];
        
        // Major keys
        for (int k = 0; k < 12; ++k) {
            rotateProfile(MAJOR_PROFILE, rotatedProfile, k, 12);
            float corr = correlation(avgChroma.data(), rotatedProfile, 12);
            if (corr > bestCorr) {
                bestCorr = corr;
                bestKey = k;
                isMajor = true;
            }
        }
        
        // Minor keys
        for (int k = 0; k < 12; ++k) {
            rotateProfile(MINOR_PROFILE, rotatedProfile, k, 12);
            float corr = correlation(avgChroma.data(), rotatedProfile, 12);
            if (corr > bestCorr) {
                bestCorr = corr;
                bestKey = k;
                isMajor = false;
            }
        }
        
        // Set result
        currentKey.key = static_cast<MusicalKey>(bestKey + (isMajor ? 0 : 12));
        currentKey.confidence = std::max(0.0f, bestCorr);
        currentKey.rootNote = bestKey;
        currentKey.isMajor = isMajor;
        
        // Copy chroma
        currentKey.chromagram = avgChroma;
    }
};

KeyDetector::KeyDetector(size_t sampleRate)
    : pImpl(std::make_unique<Impl>(sampleRate))
{
}

KeyDetector::~KeyDetector() = default;
KeyDetector::KeyDetector(KeyDetector&&) noexcept = default;
KeyDetector& KeyDetector::operator=(KeyDetector&&) noexcept = default;

Result KeyDetector::loadModel(const std::string& modelPath) {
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

void KeyDetector::setMode(KeyDetectionMode mode) {
    pImpl->mode = mode;
}

KeyDetectionMode KeyDetector::getMode() const {
    return pImpl->mode;
}

void KeyDetector::analyze(const AudioBuffer& input) {
    // Reset accumulator
    std::fill(pImpl->chromaSum.begin(), pImpl->chromaSum.end(), 0.0f);
    pImpl->chromaFrames = 0;
    
    const float* data = input.getReadPointer(0);
    size_t numSamples = input.getNumSamples();
    
    // Extract and accumulate chroma
    pImpl->chromaExtractor->process(data, numSamples,
        [this](const float* chroma, size_t frame) {
            for (size_t i = 0; i < 12; ++i) {
                pImpl->chromaSum[i] += chroma[i];
            }
            pImpl->chromaFrames++;
        });
    
    // Detect key from accumulated chroma
    pImpl->detectKey();
}

KeyResult KeyDetector::getKey() const {
    return pImpl->currentKey;
}

std::string KeyDetector::getKeyName() const {
    return keyToString(pImpl->currentKey.key);
}

std::string KeyDetector::keyToString(MusicalKey key) {
    int idx = static_cast<int>(key);
    bool isMajor = idx < 12;
    int root = idx % 12;
    
    return std::string(KEY_NAMES[root]) + (isMajor ? " major" : " minor");
}

void KeyDetector::reset() {
    pImpl->chromaExtractor->reset();
    std::fill(pImpl->chromaSum.begin(), pImpl->chromaSum.end(), 0.0f);
    pImpl->chromaFrames = 0;
    pImpl->currentKey.confidence = 0.0f;
}

const std::vector<float>& KeyDetector::getChromagram() const {
    return pImpl->currentKey.chromagram;
}

} // namespace AudioAI



