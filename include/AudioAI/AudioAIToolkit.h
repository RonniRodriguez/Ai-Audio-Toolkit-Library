/**
 * @file AudioAIToolkit.h
 * @brief Main include header for the Audio AI Toolkit library
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 * 
 * Include this single header to access all AudioAI functionality.
 */

#ifndef AUDIOAI_TOOLKIT_H
#define AUDIOAI_TOOLKIT_H

// Version and common definitions
#include "AudioAI/Version.h"
#include "AudioAI/Common.h"

// Utilities
#include "AudioAI/util/AudioBuffer.h"
#include "AudioAI/util/Logger.h"
#include "AudioAI/util/WindowFunctions.h"
#include "AudioAI/util/RingBuffer.h"
#include "AudioAI/util/ThreadPool.h"

// DSP modules
#include "AudioAI/dsp/DSPCommon.h"
#include "AudioAI/dsp/fft/FFT.h"
#include "AudioAI/dsp/fft/RFFT.h"
#include "AudioAI/dsp/filters/Biquad.h"
#include "AudioAI/dsp/filters/FIRFilter.h"
#include "AudioAI/dsp/filters/IIRFilter.h"
#include "AudioAI/dsp/spectral/STFT.h"
#include "AudioAI/dsp/spectral/MelSpectrogram.h"
#include "AudioAI/dsp/spectral/ChromaFeatures.h"
#include "AudioAI/dsp/resampler/Resampler.h"

// AI modules
#include "AudioAI/ai/ModelLoader.h"
#include "AudioAI/ai/InferenceEngine.h"
#include "AudioAI/ai/TensorUtils.h"

// Processors
#include "AudioAI/processors/NoiseSuppressor.h"
#include "AudioAI/processors/VoiceTransformer.h"
#include "AudioAI/processors/AutoEQ.h"
#include "AudioAI/processors/Separator.h"
#include "AudioAI/processors/BeatDetector.h"
#include "AudioAI/processors/KeyDetector.h"
#include "AudioAI/processors/AudioClassifier.h"

/**
 * @namespace AudioAI
 * @brief Main namespace for the Audio AI Toolkit library
 */
namespace AudioAI {

/**
 * @brief Initialize the AudioAI library
 * @return true if initialization succeeded
 */
inline bool initialize() {
    Logger::info("AudioAI Toolkit v{}.{}.{} initialized",
                 AUDIOAI_VERSION_MAJOR, AUDIOAI_VERSION_MINOR, AUDIOAI_VERSION_PATCH);
    return true;
}

/**
 * @brief Shutdown the AudioAI library and release resources
 */
inline void shutdown() {
    Logger::info("AudioAI Toolkit shutdown");
}

/**
 * @brief Get the library version string
 * @return Version string (e.g., "0.1.0")
 */
inline const char* getVersionString() {
    return AUDIOAI_VERSION_STRING;
}

} // namespace AudioAI

#endif // AUDIOAI_TOOLKIT_H
