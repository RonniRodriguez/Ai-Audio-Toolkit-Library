/**
 * @file RingBuffer.h
 * @brief Lock-free ring buffer for real-time audio
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#ifndef AUDIOAI_RINGBUFFER_H
#define AUDIOAI_RINGBUFFER_H

#include "AudioAI/Common.h"
#include <vector>
#include <atomic>
#include <cstring>

namespace AudioAI {

template<typename T>
class RingBuffer {
public:
    explicit RingBuffer(size_t capacity)
        : capacity_(nextPowerOfTwo(capacity))
        , mask_(capacity_ - 1)
        , buffer_(capacity_)
        , readPos_(0)
        , writePos_(0)
    {}
    
    size_t capacity() const { return capacity_; }
    
    size_t availableToRead() const {
        return writePos_.load(std::memory_order_acquire) - readPos_.load(std::memory_order_relaxed);
    }
    
    size_t availableToWrite() const {
        return capacity_ - availableToRead();
    }
    
    bool write(const T* data, size_t count) {
        if (count > availableToWrite()) return false;
        
        size_t pos = writePos_.load(std::memory_order_relaxed);
        for (size_t i = 0; i < count; ++i) {
            buffer_[(pos + i) & mask_] = data[i];
        }
        writePos_.store(pos + count, std::memory_order_release);
        return true;
    }
    
    bool read(T* data, size_t count) {
        if (count > availableToRead()) return false;
        
        size_t pos = readPos_.load(std::memory_order_relaxed);
        for (size_t i = 0; i < count; ++i) {
            data[i] = buffer_[(pos + i) & mask_];
        }
        readPos_.store(pos + count, std::memory_order_release);
        return true;
    }
    
    void clear() {
        readPos_.store(0, std::memory_order_relaxed);
        writePos_.store(0, std::memory_order_relaxed);
    }
    
private:
    static size_t nextPowerOfTwo(size_t n) {
        n--;
        n |= n >> 1; n |= n >> 2; n |= n >> 4;
        n |= n >> 8; n |= n >> 16;
        return n + 1;
    }
    
    const size_t capacity_;
    const size_t mask_;
    std::vector<T> buffer_;
    std::atomic<size_t> readPos_;
    std::atomic<size_t> writePos_;
};

} // namespace AudioAI

#endif // AUDIOAI_RINGBUFFER_H
