/**
 * @file AudioBuffer.h
 * @brief SIMD-aligned audio buffer container
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#ifndef AUDIOAI_AUDIOBUFFER_H
#define AUDIOAI_AUDIOBUFFER_H

#include "AudioAI/Common.h"
#include <vector>
#include <cstring>

namespace AudioAI {

/**
 * @class AudioBuffer
 * @brief Multi-channel audio buffer with SIMD-aligned memory
 */
class AUDIOAI_API AudioBuffer {
public:
    AudioBuffer();
    AudioBuffer(size_t numChannels, size_t numSamples);
    AudioBuffer(float* data, size_t numChannels, size_t numSamples);
    AudioBuffer(const AudioBuffer& other);
    AudioBuffer(AudioBuffer&& other) noexcept;
    ~AudioBuffer();
    
    AudioBuffer& operator=(const AudioBuffer& other);
    AudioBuffer& operator=(AudioBuffer&& other) noexcept;
    
    void setSize(size_t numChannels, size_t numSamples);
    void clear();
    
    size_t getNumChannels() const { return numChannels_; }
    size_t getNumSamples() const { return numSamples_; }
    
    float* getWritePointer(size_t channel);
    const float* getReadPointer(size_t channel) const;
    
    float getSample(size_t channel, size_t sample) const;
    void setSample(size_t channel, size_t sample, float value);
    
    void applyGain(float gain);
    void applyGain(size_t channel, float gain);
    void addFrom(const AudioBuffer& source, float gain = 1.0f);
    void copyFrom(const AudioBuffer& source);
    
    float getRMSLevel(size_t channel) const;
    float getPeakLevel(size_t channel) const;
    
private:
    static constexpr size_t ALIGNMENT = 32;
    
    void allocate();
    void deallocate();
    
    size_t numChannels_ = 0;
    size_t numSamples_ = 0;
    std::vector<float*> channelPointers_;
    float* data_ = nullptr;
    bool ownsData_ = true;
};

} // namespace AudioAI

#endif // AUDIOAI_AUDIOBUFFER_H
