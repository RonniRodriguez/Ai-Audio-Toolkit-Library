/**
 * @file DSPCommon.h
 * @brief Common DSP utilities and definitions
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#ifndef AUDIOAI_DSPCOMMON_H
#define AUDIOAI_DSPCOMMON_H

#include "AudioAI/Common.h"
#include <cmath>
#include <algorithm>

namespace AudioAI {
namespace DSP {

// Clamp value to range
template<typename T>
inline T clamp(T value, T min, T max) {
    return std::max(min, std::min(max, value));
}

// Linear interpolation
inline float lerp(float a, float b, float t) {
    return a + t * (b - a);
}

// Cubic interpolation
inline float cubicInterp(float y0, float y1, float y2, float y3, float t) {
    float a = y3 - y2 - y0 + y1;
    float b = y0 - y1 - a;
    float c = y2 - y0;
    float d = y1;
    return a * t * t * t + b * t * t + c * t + d;
}

// Fast tanh approximation
inline float fastTanh(float x) {
    float x2 = x * x;
    return x * (27.0f + x2) / (27.0f + 9.0f * x2);
}

// Soft clipping
inline float softClip(float x, float threshold = 0.9f) {
    if (x > threshold) {
        return threshold + (1.0f - threshold) * fastTanh((x - threshold) / (1.0f - threshold));
    } else if (x < -threshold) {
        return -threshold + (1.0f - threshold) * fastTanh((x + threshold) / (1.0f - threshold));
    }
    return x;
}

// Convert normalized frequency (0-1) to radians
inline float normalizedToRadians(float normalized) {
    return normalized * PI;
}

// Sinc function
inline float sinc(float x) {
    if (std::abs(x) < 1e-6f) return 1.0f;
    float pi_x = PI * x;
    return std::sin(pi_x) / pi_x;
}

} // namespace DSP
} // namespace AudioAI

#endif // AUDIOAI_DSPCOMMON_H
