/**
 * @file Common.h
 * @brief Common definitions and types for the Audio AI Toolkit
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#ifndef AUDIOAI_COMMON_H
#define AUDIOAI_COMMON_H

#include <cstdint>
#include <cstddef>
#include <string>
#include <memory>
#include <functional>
#include <complex>

// Platform detection
#if defined(_WIN32) || defined(_WIN64)
    #define AUDIOAI_PLATFORM_WINDOWS
    #ifdef AUDIOAI_BUILD_SHARED
        #ifdef AUDIOAI_EXPORTS
            #define AUDIOAI_API __declspec(dllexport)
        #else
            #define AUDIOAI_API __declspec(dllimport)
        #endif
    #else
        #define AUDIOAI_API
    #endif
#elif defined(__APPLE__)
    #define AUDIOAI_PLATFORM_APPLE
    #define AUDIOAI_API __attribute__((visibility("default")))
#elif defined(__linux__)
    #define AUDIOAI_PLATFORM_LINUX
    #define AUDIOAI_API __attribute__((visibility("default")))
#else
    #define AUDIOAI_API
#endif

// Compiler hints
#if defined(__GNUC__) || defined(__clang__)
    #define AUDIOAI_LIKELY(x) __builtin_expect(!!(x), 1)
    #define AUDIOAI_UNLIKELY(x) __builtin_expect(!!(x), 0)
    #define AUDIOAI_FORCE_INLINE __attribute__((always_inline)) inline
#elif defined(_MSC_VER)
    #define AUDIOAI_LIKELY(x) (x)
    #define AUDIOAI_UNLIKELY(x) (x)
    #define AUDIOAI_FORCE_INLINE __forceinline
#else
    #define AUDIOAI_LIKELY(x) (x)
    #define AUDIOAI_UNLIKELY(x) (x)
    #define AUDIOAI_FORCE_INLINE inline
#endif

namespace AudioAI {

// Type aliases
using Complex = std::complex<float>;

/**
 * @brief Result type for operations that can fail
 */
class Result {
public:
    Result() : success_(true) {}
    Result(bool success, const std::string& message = "") 
        : success_(success), message_(message) {}
    
    static Result ok() { return Result(true); }
    static Result error(const std::string& msg) { return Result(false, msg); }
    
    bool isOk() const { return success_; }
    bool isError() const { return !success_; }
    const std::string& message() const { return message_; }
    
    explicit operator bool() const { return success_; }
    
private:
    bool success_;
    std::string message_;
};

/**
 * @brief Audio format descriptor
 */
struct AudioFormat {
    size_t sampleRate = 44100;
    size_t numChannels = 2;
    size_t bitsPerSample = 32;
    bool isFloat = true;
    bool isInterleaved = false;
};

/**
 * @brief Sample rate enumeration
 */
enum class SampleRate : uint32_t {
    Rate_8000 = 8000,
    Rate_16000 = 16000,
    Rate_22050 = 22050,
    Rate_44100 = 44100,
    Rate_48000 = 48000,
    Rate_96000 = 96000
};

/**
 * @brief Window function types
 */
enum class WindowType {
    Rectangular,
    Hann,
    Hamming,
    Blackman,
    BlackmanHarris,
    Kaiser,
    FlatTop
};

/**
 * @brief Processing mode
 */
enum class ProcessingMode {
    Realtime,       ///< Optimized for low latency
    Offline,        ///< Optimized for quality
    Balanced        ///< Balance between latency and quality
};

// Constants
constexpr float PI = 3.14159265358979323846f;
constexpr float TWO_PI = 2.0f * PI;
constexpr float HALF_PI = PI / 2.0f;

// Utility functions
inline float dbToLinear(float db) {
    return std::pow(10.0f, db / 20.0f);
}

inline float linearToDb(float linear) {
    return 20.0f * std::log10(std::max(linear, 1e-10f));
}

inline float midiToFrequency(float midiNote, float tuning = 440.0f) {
    return tuning * std::pow(2.0f, (midiNote - 69.0f) / 12.0f);
}

inline float frequencyToMidi(float freq, float tuning = 440.0f) {
    return 69.0f + 12.0f * std::log2(freq / tuning);
}

} // namespace AudioAI

#endif // AUDIOAI_COMMON_H
