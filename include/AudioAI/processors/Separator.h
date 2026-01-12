/**
 * @file Separator.h
 * @brief Music stem separation
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#ifndef AUDIOAI_SEPARATOR_H
#define AUDIOAI_SEPARATOR_H

#include "AudioAI/Common.h"
#include "AudioAI/util/AudioBuffer.h"
#include <memory>
#include <string>
#include <map>
#include <vector>

namespace AudioAI {

enum class StemType { Vocals, Drums, Bass, Other, Piano, Guitar };

class AUDIOAI_API Separator {
public:
    Separator(size_t sampleRate = 44100);
    ~Separator();
    Separator(Separator&&) noexcept;
    Separator& operator=(Separator&&) noexcept;
    
    Result loadModel(const std::string& modelPath);
    
    void separate(const AudioBuffer& input);
    
    AudioBuffer getStem(StemType stem) const;
    bool hasStem(StemType stem) const;
    std::vector<StemType> getAvailableStems() const;
    
    void reset();
    void setChunkSize(size_t samples);
    size_t getChunkSize() const;
    
private:
    class Impl;
    std::unique_ptr<Impl> pImpl;
};

} // namespace AudioAI

#endif // AUDIOAI_SEPARATOR_H
