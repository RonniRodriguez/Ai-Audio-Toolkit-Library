/**
 * @file ChromaFeatures.cpp
 * @brief Chroma feature extraction implementation
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#include "AudioAI/dsp/spectral/ChromaFeatures.h"
#include "AudioAI/dsp/spectral/STFT.h"
#include <cmath>
#include <algorithm>
#include <numeric>

namespace AudioAI {

// ============================================================================
// Helper Functions
// ============================================================================

namespace {

const char* PITCH_CLASS_NAMES[] = {
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"
};

// Convert frequency to pitch class (0-11)
int frequencyToPitchClass(float freq) {
    if (freq <= 0) return -1;
    
    // MIDI note number
    float midiNote = 12.0f * std::log2(freq / 440.0f) + 69.0f;
    int pitchClass = static_cast<int>(std::round(midiNote)) % 12;
    if (pitchClass < 0) pitchClass += 12;
    return pitchClass;
}

} // anonymous namespace

// ============================================================================
// ChromaFeatures Implementation
// ============================================================================

class ChromaFeatures::Impl {
public:
    size_t sampleRate;
    size_t fftSize;
    size_t hopSize;
    float tuningFreq;
    
    std::unique_ptr<STFT> stft;
    std::vector<std::vector<float>> chromaFilterBank;
    std::vector<float> chroma;
    
    Impl(size_t sampleRate, size_t fftSize, size_t hopSize, float tuningFreq)
        : sampleRate(sampleRate)
        , fftSize(fftSize)
        , hopSize(hopSize)
        , tuningFreq(tuningFreq)
        , stft(std::make_unique<STFT>(fftSize, hopSize))
        , chroma(12, 0.0f)
    {
        createChromaFilterBank();
    }
    
    void createChromaFilterBank() {
        size_t numBins = fftSize / 2 + 1;
        chromaFilterBank.resize(12);
        
        for (int c = 0; c < 12; ++c) {
            chromaFilterBank[c].resize(numBins, 0.0f);
        }
        
        // Map each FFT bin to its pitch class
        for (size_t k = 1; k < numBins; ++k) {
            float freq = static_cast<float>(k) * sampleRate / fftSize;
            int pitchClass = frequencyToPitchClass(freq);
            
            if (pitchClass >= 0 && pitchClass < 12) {
                // Use Gaussian weighting based on distance to exact pitch
                float exactMidi = 12.0f * std::log2(freq / tuningFreq) + 69.0f;
                float nearestMidi = std::round(exactMidi);
                float distance = std::abs(exactMidi - nearestMidi);
                float weight = std::exp(-0.5f * distance * distance / 0.25f);
                
                chromaFilterBank[pitchClass][k] = weight;
            }
        }
    }
};

ChromaFeatures::ChromaFeatures(size_t sampleRate, size_t fftSize, size_t hopSize,
                               float tuningFreq)
    : pImpl(std::make_unique<Impl>(sampleRate, fftSize, hopSize, tuningFreq))
{
}

ChromaFeatures::~ChromaFeatures() = default;
ChromaFeatures::ChromaFeatures(ChromaFeatures&&) noexcept = default;
ChromaFeatures& ChromaFeatures::operator=(ChromaFeatures&&) noexcept = default;

void ChromaFeatures::reset() {
    pImpl->stft->reset();
    std::fill(pImpl->chroma.begin(), pImpl->chroma.end(), 0.0f);
}

void ChromaFeatures::process(const float* input, size_t numSamples,
                             ChromaCallback callback) {
    pImpl->stft->analyze(input, numSamples, [this, callback](const Complex* spectrum, size_t frame) {
        // Compute chroma from spectrum
        size_t numBins = pImpl->fftSize / 2 + 1;
        
        std::fill(pImpl->chroma.begin(), pImpl->chroma.end(), 0.0f);
        
        for (int c = 0; c < 12; ++c) {
            for (size_t k = 0; k < numBins; ++k) {
                float power = spectrum[k].real() * spectrum[k].real() +
                              spectrum[k].imag() * spectrum[k].imag();
                pImpl->chroma[c] += power * pImpl->chromaFilterBank[c][k];
            }
        }
        
        // Normalize
        float sum = std::accumulate(pImpl->chroma.begin(), pImpl->chroma.end(), 0.0f);
        if (sum > 0) {
            for (float& c : pImpl->chroma) {
                c /= sum;
            }
        }
        
        // Call user callback
        if (callback) {
            callback(pImpl->chroma.data(), frame);
        }
    });
}

void ChromaFeatures::spectrumToChroma(const Complex* spectrum, float* chromaOutput) {
    size_t numBins = pImpl->fftSize / 2 + 1;
    
    std::fill(chromaOutput, chromaOutput + 12, 0.0f);
    
    for (int c = 0; c < 12; ++c) {
        for (size_t k = 0; k < numBins; ++k) {
            float power = spectrum[k].real() * spectrum[k].real() +
                          spectrum[k].imag() * spectrum[k].imag();
            chromaOutput[c] += power * pImpl->chromaFilterBank[c][k];
        }
    }
    
    // Normalize
    float sum = 0.0f;
    for (int c = 0; c < 12; ++c) sum += chromaOutput[c];
    if (sum > 0) {
        for (int c = 0; c < 12; ++c) chromaOutput[c] /= sum;
    }
}

const char* ChromaFeatures::pitchClassName(int pitchClass) {
    if (pitchClass < 0 || pitchClass >= 12) return "?";
    return PITCH_CLASS_NAMES[pitchClass];
}

int ChromaFeatures::dominantPitchClass(const float* chroma) {
    return static_cast<int>(
        std::distance(chroma, std::max_element(chroma, chroma + 12))
    );
}

} // namespace AudioAI



