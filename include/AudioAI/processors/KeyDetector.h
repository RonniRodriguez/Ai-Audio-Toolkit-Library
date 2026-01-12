/**
 * @file KeyDetector.h
 * @brief Musical key detection
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#ifndef AUDIOAI_KEYDETECTOR_H
#define AUDIOAI_KEYDETECTOR_H

#include "AudioAI/Common.h"
#include "AudioAI/util/AudioBuffer.h"
#include <memory>
#include <string>
#include <vector>

namespace AudioAI {

enum class MusicalKey {
    C_Major, Cs_Major, D_Major, Ds_Major, E_Major, F_Major,
    Fs_Major, G_Major, Gs_Major, A_Major, As_Major, B_Major,
    C_Minor, Cs_Minor, D_Minor, Ds_Minor, E_Minor, F_Minor,
    Fs_Minor, G_Minor, Gs_Minor, A_Minor, As_Minor, B_Minor
};

enum class KeyDetectionMode { DSP, AI, Hybrid };

struct KeyResult {
    MusicalKey key;
    float confidence;
    int rootNote;
    bool isMajor;
    std::vector<float> chromagram;
};

class AUDIOAI_API KeyDetector {
public:
    KeyDetector(size_t sampleRate = 44100);
    ~KeyDetector();
    KeyDetector(KeyDetector&&) noexcept;
    KeyDetector& operator=(KeyDetector&&) noexcept;
    
    Result loadModel(const std::string& modelPath);
    
    void setMode(KeyDetectionMode mode);
    KeyDetectionMode getMode() const;
    
    void analyze(const AudioBuffer& input);
    
    KeyResult getKey() const;
    std::string getKeyName() const;
    static std::string keyToString(MusicalKey key);
    
    void reset();
    const std::vector<float>& getChromagram() const;
    
private:
    class Impl;
    std::unique_ptr<Impl> pImpl;
};

} // namespace AudioAI

#endif // AUDIOAI_KEYDETECTOR_H
