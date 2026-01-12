/**
 * @file AudioFingerprinter.cpp
 * @brief AI-powered audio fingerprinting implementation
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#include "AudioAI/processors/AudioFingerprinter.h"
#include "AudioAI/ai/InferenceEngine.h"
#include "AudioAI/dsp/spectral/STFT.h"
#include "AudioAI/dsp/spectral/MelSpectrogram.h"
#include "AudioAI/util/Logger.h"
#include <cmath>
#include <algorithm>
#include <numeric>
#include <unordered_map>
#include <fstream>

namespace AudioAI {

// ============================================================================
// AudioFingerprint Implementation
// ============================================================================

float AudioFingerprint::similarity(const AudioFingerprint& other) const {
    if (embedding.size() != other.embedding.size() || embedding.empty()) {
        return 0.0f;
    }
    
    // Cosine similarity
    float dot = 0.0f;
    float norm1 = 0.0f;
    float norm2 = 0.0f;
    
    for (size_t i = 0; i < embedding.size(); ++i) {
        dot += embedding[i] * other.embedding[i];
        norm1 += embedding[i] * embedding[i];
        norm2 += other.embedding[i] * other.embedding[i];
    }
    
    float denom = std::sqrt(norm1) * std::sqrt(norm2);
    if (denom < 1e-8f) return 0.0f;
    
    return dot / denom;
}

bool AudioFingerprint::matches(const AudioFingerprint& other, float threshold) const {
    return similarity(other) >= threshold;
}

// ============================================================================
// Implementation
// ============================================================================

struct DatabaseEntry {
    std::string id;
    AudioFingerprint fingerprint;
    void* userData;
};

class AudioFingerprinter::Impl {
public:
    std::unique_ptr<InferenceEngine> model;
    std::unique_ptr<MelSpectrogram> melSpec;
    
    size_t sampleRate = 16000;
    size_t embeddingDim = 128;
    size_t fftSize = 512;
    size_t hopSize = 160;
    size_t numMels = 80;
    
    std::vector<DatabaseEntry> database;
    bool modelLoaded = false;
    
    Impl(size_t sr)
        : sampleRate(sr)
    {
        melSpec = std::make_unique<MelSpectrogram>(sr, fftSize, hopSize, numMels);
    }
    
    uint64_t computeHash(const std::vector<float>& embedding) {
        // Simple hash from embedding
        uint64_t hash = 0;
        for (size_t i = 0; i < std::min(embedding.size(), size_t(8)); ++i) {
            int8_t quantized = static_cast<int8_t>(embedding[i] * 127.0f);
            hash |= (static_cast<uint64_t>(quantized & 0xFF) << (i * 8));
        }
        return hash;
    }
};

// ============================================================================
// Public Interface
// ============================================================================

AudioFingerprinter::AudioFingerprinter(size_t sampleRate)
    : pImpl(std::make_unique<Impl>(sampleRate))
{
}

AudioFingerprinter::~AudioFingerprinter() = default;
AudioFingerprinter::AudioFingerprinter(AudioFingerprinter&&) noexcept = default;
AudioFingerprinter& AudioFingerprinter::operator=(AudioFingerprinter&&) noexcept = default;

Result AudioFingerprinter::loadModel(const std::string& modelPath) {
    try {
        pImpl->model = std::make_unique<InferenceEngine>();
        auto result = pImpl->model->loadModel(modelPath);
        if (result.isOk()) {
            pImpl->modelLoaded = true;
            AUDIOAI_INFO("AudioFingerprinter model loaded: " + modelPath);
        }
        return result;
    } catch (const std::exception& e) {
        AUDIOAI_ERROR("Failed to load AudioFingerprinter model: " + std::string(e.what()));
        return Result::error(e.what());
    }
}

bool AudioFingerprinter::isReady() const {
    return pImpl->modelLoaded;
}

AudioFingerprint AudioFingerprinter::fingerprint(const AudioBuffer& input) {
    if (input.getNumSamples() == 0) {
        return AudioFingerprint{};
    }
    
    return fingerprint(input.getReadPointer(0), input.getNumSamples());
}

AudioFingerprint AudioFingerprinter::fingerprint(const float* samples, size_t numSamples) {
    AudioFingerprint fp;
    fp.duration = static_cast<float>(numSamples) / pImpl->sampleRate;
    fp.embedding.resize(pImpl->embeddingDim, 0.0f);
    
    if (!pImpl->modelLoaded || numSamples == 0) {
        // DSP fallback: simple spectral features
        // This won't be as good as the neural model but provides basic functionality
        std::vector<float> magnitudes(pImpl->fftSize / 2 + 1);
        std::vector<float> melBuffer(pImpl->numMels);
        
        // Compute average mel spectrum
        size_t numFrames = 0;
        for (size_t i = 0; i + pImpl->fftSize <= numSamples; i += pImpl->hopSize) {
            // Simple magnitude estimation (without full FFT)
            for (size_t j = 0; j < magnitudes.size(); ++j) {
                float sum = 0.0f;
                for (size_t k = 0; k < 16 && i + j * 16 + k < numSamples; ++k) {
                    sum += std::abs(samples[i + j * 16 + k]);
                }
                magnitudes[j] = sum / 16.0f;
            }
            
            // Accumulate
            for (size_t j = 0; j < pImpl->embeddingDim && j < magnitudes.size(); ++j) {
                fp.embedding[j] += magnitudes[j];
            }
            numFrames++;
        }
        
        // Average and normalize
        if (numFrames > 0) {
            float norm = 0.0f;
            for (auto& v : fp.embedding) {
                v /= numFrames;
                norm += v * v;
            }
            norm = std::sqrt(norm);
            if (norm > 1e-8f) {
                for (auto& v : fp.embedding) {
                    v /= norm;
                }
            }
        }
    } else {
        // Neural model inference
        // Compute mel spectrogram
        size_t numFrames = (numSamples - pImpl->fftSize) / pImpl->hopSize + 1;
        std::vector<float> melFeatures(pImpl->numMels * numFrames);
        
        // This would use the actual mel spectrogram computation
        // For now, simplified version
        Tensor<float> input({1, static_cast<int>(pImpl->numMels), static_cast<int>(numFrames)}, 
                           melFeatures.data());
        
        Tensor<float> output = pImpl->model->run(input);
        
        // Copy embedding
        size_t copySize = std::min(fp.embedding.size(), static_cast<size_t>(output.size()));
        std::copy(output.data(), output.data() + copySize, fp.embedding.begin());
    }
    
    fp.hash = pImpl->computeHash(fp.embedding);
    return fp;
}

std::vector<std::pair<float, AudioFingerprint>> AudioFingerprinter::fingerprintWindowed(
    const AudioBuffer& input, float windowSeconds, float hopSeconds) {
    
    std::vector<std::pair<float, AudioFingerprint>> results;
    
    size_t windowSamples = static_cast<size_t>(windowSeconds * pImpl->sampleRate);
    size_t hopSamples = static_cast<size_t>(hopSeconds * pImpl->sampleRate);
    size_t numSamples = input.getNumSamples();
    
    const float* data = input.getReadPointer(0);
    
    for (size_t i = 0; i + windowSamples <= numSamples; i += hopSamples) {
        float timePos = static_cast<float>(i) / pImpl->sampleRate;
        auto fp = fingerprint(data + i, windowSamples);
        results.emplace_back(timePos, std::move(fp));
    }
    
    return results;
}

void AudioFingerprinter::addToDatabase(const std::string& id, const AudioFingerprint& fp,
                                        void* userData) {
    // Check if ID already exists
    for (auto& entry : pImpl->database) {
        if (entry.id == id) {
            entry.fingerprint = fp;
            entry.userData = userData;
            return;
        }
    }
    
    pImpl->database.push_back({id, fp, userData});
}

bool AudioFingerprinter::removeFromDatabase(const std::string& id) {
    auto it = std::find_if(pImpl->database.begin(), pImpl->database.end(),
                           [&id](const DatabaseEntry& e) { return e.id == id; });
    
    if (it != pImpl->database.end()) {
        pImpl->database.erase(it);
        return true;
    }
    return false;
}

void AudioFingerprinter::clearDatabase() {
    pImpl->database.clear();
}

size_t AudioFingerprinter::getDatabaseSize() const {
    return pImpl->database.size();
}

std::vector<FingerprintMatch> AudioFingerprinter::query(const AudioFingerprint& fp,
                                                         size_t maxResults,
                                                         float threshold) {
    std::vector<FingerprintMatch> matches;
    
    for (const auto& entry : pImpl->database) {
        float sim = fp.similarity(entry.fingerprint);
        if (sim >= threshold) {
            matches.push_back({entry.id, sim, 0.0f, entry.userData});
        }
    }
    
    // Sort by similarity (descending)
    std::sort(matches.begin(), matches.end(),
              [](const FingerprintMatch& a, const FingerprintMatch& b) {
                  return a.similarity > b.similarity;
              });
    
    // Limit results
    if (matches.size() > maxResults) {
        matches.resize(maxResults);
    }
    
    return matches;
}

std::vector<FingerprintMatch> AudioFingerprinter::query(const AudioBuffer& input,
                                                         size_t maxResults,
                                                         float threshold) {
    auto fp = fingerprint(input);
    return query(fp, maxResults, threshold);
}

Result AudioFingerprinter::saveDatabase(const std::string& path) {
    try {
        std::ofstream file(path, std::ios::binary);
        if (!file) {
            return Result::error("Failed to open file for writing");
        }
        
        // Write header
        uint32_t numEntries = static_cast<uint32_t>(pImpl->database.size());
        uint32_t embDim = static_cast<uint32_t>(pImpl->embeddingDim);
        file.write(reinterpret_cast<const char*>(&numEntries), sizeof(numEntries));
        file.write(reinterpret_cast<const char*>(&embDim), sizeof(embDim));
        
        // Write entries
        for (const auto& entry : pImpl->database) {
            // Write ID
            uint32_t idLen = static_cast<uint32_t>(entry.id.size());
            file.write(reinterpret_cast<const char*>(&idLen), sizeof(idLen));
            file.write(entry.id.data(), idLen);
            
            // Write fingerprint
            file.write(reinterpret_cast<const char*>(&entry.fingerprint.duration), 
                      sizeof(entry.fingerprint.duration));
            file.write(reinterpret_cast<const char*>(&entry.fingerprint.hash),
                      sizeof(entry.fingerprint.hash));
            file.write(reinterpret_cast<const char*>(entry.fingerprint.embedding.data()),
                      entry.fingerprint.embedding.size() * sizeof(float));
        }
        
        AUDIOAI_INFO("Saved " + std::to_string(numEntries) + " fingerprints to " + path);
        return Result::ok();
    } catch (const std::exception& e) {
        return Result::error(e.what());
    }
}

Result AudioFingerprinter::loadDatabase(const std::string& path) {
    try {
        std::ifstream file(path, std::ios::binary);
        if (!file) {
            return Result::error("Failed to open file for reading");
        }
        
        // Read header
        uint32_t numEntries, embDim;
        file.read(reinterpret_cast<char*>(&numEntries), sizeof(numEntries));
        file.read(reinterpret_cast<char*>(&embDim), sizeof(embDim));
        
        pImpl->embeddingDim = embDim;
        pImpl->database.clear();
        pImpl->database.reserve(numEntries);
        
        // Read entries
        for (uint32_t i = 0; i < numEntries; ++i) {
            DatabaseEntry entry;
            
            // Read ID
            uint32_t idLen;
            file.read(reinterpret_cast<char*>(&idLen), sizeof(idLen));
            entry.id.resize(idLen);
            file.read(&entry.id[0], idLen);
            
            // Read fingerprint
            entry.fingerprint.embedding.resize(embDim);
            file.read(reinterpret_cast<char*>(&entry.fingerprint.duration),
                     sizeof(entry.fingerprint.duration));
            file.read(reinterpret_cast<char*>(&entry.fingerprint.hash),
                     sizeof(entry.fingerprint.hash));
            file.read(reinterpret_cast<char*>(entry.fingerprint.embedding.data()),
                     embDim * sizeof(float));
            
            entry.userData = nullptr;
            pImpl->database.push_back(std::move(entry));
        }
        
        AUDIOAI_INFO("Loaded " + std::to_string(numEntries) + " fingerprints from " + path);
        return Result::ok();
    } catch (const std::exception& e) {
        return Result::error(e.what());
    }
}

void AudioFingerprinter::setEmbeddingDim(size_t dim) {
    pImpl->embeddingDim = dim;
}

size_t AudioFingerprinter::getEmbeddingDim() const {
    return pImpl->embeddingDim;
}

void AudioFingerprinter::reset() {
    // Reset any internal state
}

} // namespace AudioAI

