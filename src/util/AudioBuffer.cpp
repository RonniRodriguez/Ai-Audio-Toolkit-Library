/**
 * @file AudioBuffer.cpp
 * @brief AudioBuffer implementation
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#include "AudioAI/util/AudioBuffer.h"
#include <cstdlib>
#include <algorithm>
#include <cmath>

#if defined(_MSC_VER)
    #include <malloc.h>
    #define ALIGNED_ALLOC(alignment, size) _aligned_malloc(size, alignment)
    #define ALIGNED_FREE(ptr) _aligned_free(ptr)
#else
    #define ALIGNED_ALLOC(alignment, size) std::aligned_alloc(alignment, size)
    #define ALIGNED_FREE(ptr) std::free(ptr)
#endif

namespace AudioAI {

AudioBuffer::AudioBuffer(size_t numChannels, size_t numSamples) {
    allocate(numChannels, numSamples);
}

AudioBuffer::AudioBuffer(const AudioBuffer& other) {
    if (!other.isEmpty()) {
        allocate(other.m_numChannels, other.m_numSamples);
        for (size_t ch = 0; ch < m_numChannels; ++ch) {
            std::memcpy(m_channels[ch], other.m_channels[ch], m_numSamples * sizeof(float));
        }
    }
}

AudioBuffer::AudioBuffer(AudioBuffer&& other) noexcept
    : m_channels(other.m_channels)
    , m_data(other.m_data)
    , m_numChannels(other.m_numChannels)
    , m_numSamples(other.m_numSamples)
    , m_allocatedSamples(other.m_allocatedSamples)
{
    other.m_channels = nullptr;
    other.m_data = nullptr;
    other.m_numChannels = 0;
    other.m_numSamples = 0;
    other.m_allocatedSamples = 0;
}

AudioBuffer::~AudioBuffer() {
    deallocate();
}

AudioBuffer& AudioBuffer::operator=(const AudioBuffer& other) {
    if (this != &other) {
        if (other.isEmpty()) {
            deallocate();
        } else {
            resize(other.m_numChannels, other.m_numSamples, false);
            for (size_t ch = 0; ch < m_numChannels; ++ch) {
                std::memcpy(m_channels[ch], other.m_channels[ch], m_numSamples * sizeof(float));
            }
        }
    }
    return *this;
}

AudioBuffer& AudioBuffer::operator=(AudioBuffer&& other) noexcept {
    if (this != &other) {
        deallocate();
        m_channels = other.m_channels;
        m_data = other.m_data;
        m_numChannels = other.m_numChannels;
        m_numSamples = other.m_numSamples;
        m_allocatedSamples = other.m_allocatedSamples;
        
        other.m_channels = nullptr;
        other.m_data = nullptr;
        other.m_numChannels = 0;
        other.m_numSamples = 0;
        other.m_allocatedSamples = 0;
    }
    return *this;
}

void AudioBuffer::allocate(size_t numChannels, size_t numSamples) {
    if (numChannels == 0 || numSamples == 0) return;
    
    // Round up samples to SIMD alignment
    size_t alignedSamples = (numSamples + 7) & ~7;  // Align to 8 floats (AVX)
    
    // Allocate contiguous storage
    size_t dataSize = numChannels * alignedSamples * sizeof(float);
    m_data = static_cast<float*>(ALIGNED_ALLOC(AUDIOAI_SIMD_ALIGNMENT, dataSize));
    
    // Allocate channel pointer array
    m_channels = new float*[numChannels];
    
    // Set up channel pointers
    for (size_t ch = 0; ch < numChannels; ++ch) {
        m_channels[ch] = m_data + ch * alignedSamples;
    }
    
    m_numChannels = numChannels;
    m_numSamples = numSamples;
    m_allocatedSamples = alignedSamples;
    
    // Initialize to zero
    std::memset(m_data, 0, dataSize);
}

void AudioBuffer::deallocate() {
    if (m_channels) {
        delete[] m_channels;
        m_channels = nullptr;
    }
    if (m_data) {
        ALIGNED_FREE(m_data);
        m_data = nullptr;
    }
    m_numChannels = 0;
    m_numSamples = 0;
    m_allocatedSamples = 0;
}

void AudioBuffer::resize(size_t numChannels, size_t numSamples, bool preserveData) {
    if (numChannels == m_numChannels && numSamples <= m_allocatedSamples) {
        m_numSamples = numSamples;
        return;
    }
    
    if (preserveData && !isEmpty()) {
        AudioBuffer temp(numChannels, numSamples);
        size_t copyChannels = std::min(numChannels, m_numChannels);
        size_t copySamples = std::min(numSamples, m_numSamples);
        
        for (size_t ch = 0; ch < copyChannels; ++ch) {
            std::memcpy(temp.m_channels[ch], m_channels[ch], copySamples * sizeof(float));
        }
        
        *this = std::move(temp);
    } else {
        deallocate();
        allocate(numChannels, numSamples);
    }
}

void AudioBuffer::clear() {
    if (m_data && m_numChannels > 0 && m_allocatedSamples > 0) {
        std::memset(m_data, 0, m_numChannels * m_allocatedSamples * sizeof(float));
    }
}

void AudioBuffer::clearChannel(size_t channel) {
    if (channel < m_numChannels) {
        std::memset(m_channels[channel], 0, m_numSamples * sizeof(float));
    }
}

void AudioBuffer::clearRange(size_t startSample, size_t numSamples) {
    if (startSample >= m_numSamples) return;
    size_t end = std::min(startSample + numSamples, m_numSamples);
    size_t count = end - startSample;
    
    for (size_t ch = 0; ch < m_numChannels; ++ch) {
        std::memset(m_channels[ch] + startSample, 0, count * sizeof(float));
    }
}

const float* AudioBuffer::getReadPointer(size_t channel) const {
    return (channel < m_numChannels) ? m_channels[channel] : nullptr;
}

float* AudioBuffer::getWritePointer(size_t channel) {
    return (channel < m_numChannels) ? m_channels[channel] : nullptr;
}

float AudioBuffer::getSample(size_t channel, size_t sample) const {
    if (channel < m_numChannels && sample < m_numSamples) {
        return m_channels[channel][sample];
    }
    return 0.0f;
}

void AudioBuffer::setSample(size_t channel, size_t sample, float value) {
    if (channel < m_numChannels && sample < m_numSamples) {
        m_channels[channel][sample] = value;
    }
}

void AudioBuffer::addSample(size_t channel, size_t sample, float value) {
    if (channel < m_numChannels && sample < m_numSamples) {
        m_channels[channel][sample] += value;
    }
}

void AudioBuffer::applyGain(float gain) {
    for (size_t ch = 0; ch < m_numChannels; ++ch) {
        applyGain(ch, gain);
    }
}

void AudioBuffer::applyGain(size_t channel, float gain) {
    if (channel >= m_numChannels) return;
    
    float* data = m_channels[channel];
    for (size_t i = 0; i < m_numSamples; ++i) {
        data[i] *= gain;
    }
}

void AudioBuffer::applyGainRamp(float startGain, float endGain) {
    if (m_numSamples == 0) return;
    
    float step = (endGain - startGain) / static_cast<float>(m_numSamples - 1);
    
    for (size_t ch = 0; ch < m_numChannels; ++ch) {
        float* data = m_channels[ch];
        float gain = startGain;
        for (size_t i = 0; i < m_numSamples; ++i) {
            data[i] *= gain;
            gain += step;
        }
    }
}

void AudioBuffer::copyFrom(const AudioBuffer& source,
                           size_t destStartSample,
                           size_t sourceStartSample,
                           size_t numSamples) {
    if (numSamples == 0) {
        numSamples = std::min(source.m_numSamples - sourceStartSample,
                              m_numSamples - destStartSample);
    }
    
    size_t copyChannels = std::min(m_numChannels, source.m_numChannels);
    for (size_t ch = 0; ch < copyChannels; ++ch) {
        copyFrom(ch, source, ch, destStartSample, sourceStartSample, numSamples);
    }
}

void AudioBuffer::copyFrom(size_t destChannel, const AudioBuffer& source, 
                           size_t sourceChannel,
                           size_t destStartSample, size_t sourceStartSample,
                           size_t numSamples) {
    if (destChannel >= m_numChannels || sourceChannel >= source.m_numChannels) return;
    
    if (numSamples == 0) {
        numSamples = std::min(source.m_numSamples - sourceStartSample,
                              m_numSamples - destStartSample);
    }
    
    numSamples = std::min(numSamples, m_numSamples - destStartSample);
    numSamples = std::min(numSamples, source.m_numSamples - sourceStartSample);
    
    if (numSamples > 0) {
        std::memcpy(m_channels[destChannel] + destStartSample,
                    source.m_channels[sourceChannel] + sourceStartSample,
                    numSamples * sizeof(float));
    }
}

void AudioBuffer::addFrom(const AudioBuffer& source, float gain) {
    size_t copyChannels = std::min(m_numChannels, source.m_numChannels);
    for (size_t ch = 0; ch < copyChannels; ++ch) {
        addFrom(ch, source, ch, gain);
    }
}

void AudioBuffer::addFrom(size_t destChannel, const AudioBuffer& source,
                          size_t sourceChannel, float gain) {
    if (destChannel >= m_numChannels || sourceChannel >= source.m_numChannels) return;
    
    size_t numSamples = std::min(m_numSamples, source.m_numSamples);
    float* dest = m_channels[destChannel];
    const float* src = source.m_channels[sourceChannel];
    
    for (size_t i = 0; i < numSamples; ++i) {
        dest[i] += src[i] * gain;
    }
}

float AudioBuffer::getPeak() const {
    float peak = 0.0f;
    for (size_t ch = 0; ch < m_numChannels; ++ch) {
        peak = std::max(peak, getPeak(ch));
    }
    return peak;
}

float AudioBuffer::getPeak(size_t channel) const {
    if (channel >= m_numChannels) return 0.0f;
    
    float peak = 0.0f;
    const float* data = m_channels[channel];
    for (size_t i = 0; i < m_numSamples; ++i) {
        peak = std::max(peak, std::abs(data[i]));
    }
    return peak;
}

float AudioBuffer::getRMS() const {
    if (m_numChannels == 0) return 0.0f;
    
    float sumSquared = 0.0f;
    for (size_t ch = 0; ch < m_numChannels; ++ch) {
        float rms = getRMS(ch);
        sumSquared += rms * rms;
    }
    return std::sqrt(sumSquared / static_cast<float>(m_numChannels));
}

float AudioBuffer::getRMS(size_t channel) const {
    if (channel >= m_numChannels || m_numSamples == 0) return 0.0f;
    
    float sum = 0.0f;
    const float* data = m_channels[channel];
    for (size_t i = 0; i < m_numSamples; ++i) {
        sum += data[i] * data[i];
    }
    return std::sqrt(sum / static_cast<float>(m_numSamples));
}

bool AudioBuffer::hasAudio() const {
    for (size_t ch = 0; ch < m_numChannels; ++ch) {
        const float* data = m_channels[ch];
        for (size_t i = 0; i < m_numSamples; ++i) {
            if (data[i] != 0.0f) return true;
        }
    }
    return false;
}

} // namespace AudioAI



