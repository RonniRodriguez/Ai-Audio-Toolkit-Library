# ============================================================================
# AudioAIToolkit - AI-Powered Audio Processing Library
# ============================================================================
# A high-performance C++ library for real-time, AI-accelerated audio processing
# 
# Copyright (c) 2025 AudioAIToolkit Contributors
# Licensed under the MIT License
# ============================================================================

cmake_minimum_required(VERSION 3.16)

project(AudioAIToolkit
    VERSION 0.1.0
    DESCRIPTION "High-performance C++ library for real-time AI audio processing"
    LANGUAGES CXX
)

# ============================================================================
# Build Options
# ============================================================================
option(AUDIOAI_BUILD_EXAMPLES "Build example applications" ON)
option(AUDIOAI_BUILD_TESTS "Build unit tests" ON)
option(AUDIOAI_BUILD_BENCHMARKS "Build performance benchmarks" ON)
option(AUDIOAI_USE_ONNX "Enable ONNX Runtime for AI inference" ON)
option(AUDIOAI_USE_JUCE "Build JUCE plugin compatibility layer" OFF)
option(AUDIOAI_USE_SIMD "Enable SIMD optimizations" ON)
option(AUDIOAI_BUILD_SHARED "Build shared library instead of static" OFF)

# ============================================================================
# C++ Standard and Compiler Settings
# ============================================================================
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Position independent code for shared libraries
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Export compile commands for IDE support
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ============================================================================
# Platform Detection
# ============================================================================
if(WIN32)
    set(AUDIOAI_PLATFORM "Windows")
    add_definitions(-DAUDIOAI_WINDOWS)
elseif(APPLE)
    set(AUDIOAI_PLATFORM "macOS")
    add_definitions(-DAUDIOAI_MACOS)
elseif(UNIX)
    set(AUDIOAI_PLATFORM "Linux")
    add_definitions(-DAUDIOAI_LINUX)
endif()

message(STATUS "AudioAIToolkit v${PROJECT_VERSION}")
message(STATUS "Platform: ${AUDIOAI_PLATFORM}")
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")

# ============================================================================
# Compiler Flags
# ============================================================================
if(MSVC)
    add_compile_options(/W4 /WX- /MP /fp:fast)
    if(AUDIOAI_USE_SIMD)
        add_compile_options(/arch:AVX2)
    endif()
else()
    add_compile_options(-Wall -Wextra -Wpedantic -ffast-math)
    if(AUDIOAI_USE_SIMD)
        add_compile_options(-mavx2 -mfma)
    endif()
    if(CMAKE_BUILD_TYPE STREQUAL "Release")
        add_compile_options(-O3 -DNDEBUG)
    endif()
endif()

# ============================================================================
# Find Dependencies
# ============================================================================
find_package(Threads REQUIRED)

# ONNX Runtime (optional but recommended)
if(AUDIOAI_USE_ONNX)
    find_package(onnxruntime QUIET)
    if(onnxruntime_FOUND)
        message(STATUS "ONNX Runtime found")
        add_definitions(-DAUDIOAI_HAS_ONNX)
    else()
        message(STATUS "ONNX Runtime not found - AI features will use fallback implementations")
    endif()
endif()

# Eigen (optional, for optimized linear algebra)
find_package(Eigen3 QUIET)
if(Eigen3_FOUND)
    message(STATUS "Eigen3 found")
    add_definitions(-DAUDIOAI_HAS_EIGEN)
endif()

# ============================================================================
# Source Files
# ============================================================================
set(AUDIOAI_SOURCES
    # Utilities
    src/util/Logger.cpp
    src/util/AudioBuffer.cpp
    src/util/ThreadPool.cpp
    
    # DSP Core
    src/dsp/fft/FFT.cpp
    src/dsp/fft/RFFT.cpp
    src/dsp/filters/Biquad.cpp
    src/dsp/filters/FIRFilter.cpp
    src/dsp/filters/IIRFilter.cpp
    src/dsp/spectral/STFT.cpp
    src/dsp/spectral/MelSpectrogram.cpp
    src/dsp/spectral/ChromaFeatures.cpp
    src/dsp/resampler/Resampler.cpp
    
    # AI Infrastructure
    src/ai/ModelLoader.cpp
    src/ai/InferenceEngine.cpp
    src/ai/TensorUtils.cpp
    
    # Processors
    src/processors/NoiseSuppressor.cpp
    src/processors/VoiceTransformer.cpp
    src/processors/AutoEQ.cpp
    src/processors/Separator.cpp
    src/processors/BeatDetector.cpp
    src/processors/KeyDetector.cpp
    src/processors/AudioClassifier.cpp
)

set(AUDIOAI_HEADERS
    # Public API
    include/AudioAI/AudioAIToolkit.h
    include/AudioAI/Common.h
    include/AudioAI/Version.h
    
    # Utilities
    include/AudioAI/util/Logger.h
    include/AudioAI/util/AudioBuffer.h
    include/AudioAI/util/WindowFunctions.h
    include/AudioAI/util/RingBuffer.h
    include/AudioAI/util/ThreadPool.h
    
    # DSP
    include/AudioAI/dsp/DSPCommon.h
    include/AudioAI/dsp/fft/FFT.h
    include/AudioAI/dsp/fft/RFFT.h
    include/AudioAI/dsp/filters/Biquad.h
    include/AudioAI/dsp/filters/FIRFilter.h
    include/AudioAI/dsp/filters/IIRFilter.h
    include/AudioAI/dsp/spectral/STFT.h
    include/AudioAI/dsp/spectral/MelSpectrogram.h
    include/AudioAI/dsp/spectral/ChromaFeatures.h
    include/AudioAI/dsp/resampler/Resampler.h
    
    # AI
    include/AudioAI/ai/ModelLoader.h
    include/AudioAI/ai/InferenceEngine.h
    include/AudioAI/ai/TensorUtils.h
    
    # Processors
    include/AudioAI/processors/NoiseSuppressor.h
    include/AudioAI/processors/VoiceTransformer.h
    include/AudioAI/processors/AutoEQ.h
    include/AudioAI/processors/Separator.h
    include/AudioAI/processors/BeatDetector.h
    include/AudioAI/processors/KeyDetector.h
    include/AudioAI/processors/AudioClassifier.h
)

# ============================================================================
# Library Target
# ============================================================================
if(AUDIOAI_BUILD_SHARED)
    add_library(AudioAIToolkit SHARED ${AUDIOAI_SOURCES} ${AUDIOAI_HEADERS})
    target_compile_definitions(AudioAIToolkit PRIVATE AUDIOAI_EXPORTS)
else()
    add_library(AudioAIToolkit STATIC ${AUDIOAI_SOURCES} ${AUDIOAI_HEADERS})
endif()

add_library(AudioAI::Toolkit ALIAS AudioAIToolkit)

target_include_directories(AudioAIToolkit
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(AudioAIToolkit
    PUBLIC
        Threads::Threads
)

if(onnxruntime_FOUND)
    target_link_libraries(AudioAIToolkit PRIVATE onnxruntime::onnxruntime)
endif()

if(Eigen3_FOUND)
    target_link_libraries(AudioAIToolkit PRIVATE Eigen3::Eigen)
endif()

# ============================================================================
# Examples
# ============================================================================
if(AUDIOAI_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

# ============================================================================
# Tests
# ============================================================================
if(AUDIOAI_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

# ============================================================================
# Benchmarks
# ============================================================================
if(AUDIOAI_BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()

# ============================================================================
# Installation
# ============================================================================
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

install(TARGETS AudioAIToolkit
    EXPORT AudioAIToolkitTargets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

install(DIRECTORY include/AudioAI
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

install(DIRECTORY models/
    DESTINATION ${CMAKE_INSTALL_DATADIR}/AudioAIToolkit/models
    FILES_MATCHING PATTERN "*.onnx"
)

# CMake Package Config
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/AudioAIToolkitConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)

configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/AudioAIToolkitConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/AudioAIToolkitConfig.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/AudioAIToolkit
)

install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/AudioAIToolkitConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/AudioAIToolkitConfigVersion.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/AudioAIToolkit
)

install(EXPORT AudioAIToolkitTargets
    FILE AudioAIToolkitTargets.cmake
    NAMESPACE AudioAI::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/AudioAIToolkit
)

# ============================================================================
# Summary
# ============================================================================
message(STATUS "")
message(STATUS "AudioAIToolkit Configuration Summary:")
message(STATUS "  Version:        ${PROJECT_VERSION}")
message(STATUS "  Build Examples: ${AUDIOAI_BUILD_EXAMPLES}")
message(STATUS "  Build Tests:    ${AUDIOAI_BUILD_TESTS}")
message(STATUS "  ONNX Runtime:   ${AUDIOAI_USE_ONNX}")
message(STATUS "  SIMD:           ${AUDIOAI_USE_SIMD}")
message(STATUS "  Shared Library: ${AUDIOAI_BUILD_SHARED}")
message(STATUS "")


