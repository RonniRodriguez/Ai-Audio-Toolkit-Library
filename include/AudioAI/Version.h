/**
 * @file Version.h
 * @brief Version information for the Audio AI Toolkit
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#ifndef AUDIOAI_VERSION_H
#define AUDIOAI_VERSION_H

#define AUDIOAI_VERSION_MAJOR 0
#define AUDIOAI_VERSION_MINOR 1
#define AUDIOAI_VERSION_PATCH 0
#define AUDIOAI_VERSION_STRING "0.1.0"

// Version as a single integer for comparison
#define AUDIOAI_VERSION ((AUDIOAI_VERSION_MAJOR << 16) | (AUDIOAI_VERSION_MINOR << 8) | AUDIOAI_VERSION_PATCH)

// Check if this version is at least (major, minor, patch)
#define AUDIOAI_VERSION_AT_LEAST(major, minor, patch) \
    (AUDIOAI_VERSION >= ((major << 16) | (minor << 8) | patch))

namespace AudioAI {

struct Version {
    static constexpr int major = AUDIOAI_VERSION_MAJOR;
    static constexpr int minor = AUDIOAI_VERSION_MINOR;
    static constexpr int patch = AUDIOAI_VERSION_PATCH;
    static constexpr const char* string = AUDIOAI_VERSION_STRING;
};

} // namespace AudioAI

#endif // AUDIOAI_VERSION_H
