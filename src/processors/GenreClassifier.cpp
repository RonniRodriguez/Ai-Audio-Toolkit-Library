#include "AudioAI/processors/GenreClassifier.h"
#include <cmath>
#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace AudioAI {

class GenreClassifier::Impl {
public:
    std::unique_ptr<ONNXInference> inference;
    std::vector<float> melBuffer;
    std::vector<float> outputBuffer;
};

GenreClassifier::GenreClassifier()
    : m_impl(std::make_unique<Impl>())
    , m_modelLoaded(false)
    , m_sampleRate(22050)
    , m_analysisDuration(3.0f)
{
}

GenreClassifier::~GenreClassifier() = default;

bool GenreClassifier::loadModel(const std::string& modelPath) {
    try {
        m_impl->inference = std::make_unique<ONNXInference>();
        if (!m_impl->inference->loadModel(modelPath)) {
            m_modelLoaded = false;
            return false;
        }
        m_modelLoaded = true;
        return true;
    } catch (const std::exception& e) {
        m_modelLoaded = false;
        return false;
    }
}

bool GenreClassifier::isReady() const {
    return m_modelLoaded && m_impl->inference != nullptr;
}

void GenreClassifier::setSampleRate(int sampleRate) {
    m_sampleRate = sampleRate;
}

void GenreClassifier::setAnalysisDuration(float seconds) {
    m_analysisDuration = seconds;
}

std::string GenreClassifier::getGenreName(int index) {
    if (index >= 0 && index < NUM_GENRES) {
        return GENRE_NAMES[index];
    }
    return "";
}

int GenreClassifier::getGenreIndex(const std::string& name) {
    std::string lowerName = name;
    std::transform(lowerName.begin(), lowerName.end(), lowerName.begin(), ::tolower);
    
    for (int i = 0; i < NUM_GENRES; ++i) {
        if (lowerName == GENRE_NAMES[i]) {
            return i;
        }
    }
    return -1;
}

GenreResult GenreClassifier::classify(const AudioBuffer& audio) {
    auto probs = getGenreProbabilities(audio);
    
    // Find max
    int maxIdx = 0;
    float maxProb = probs[0];
    for (int i = 1; i < NUM_GENRES; ++i) {
        if (probs[i] > maxProb) {
            maxProb = probs[i];
            maxIdx = i;
        }
    }
    
    GenreResult result;
    result.genre = GENRE_NAMES[maxIdx];
    result.confidence = maxProb;
    result.genreIndex = maxIdx;
    
    return result;
}

std::vector<float> GenreClassifier::getGenreProbabilities(const AudioBuffer& audio) {
    if (!isReady()) {
        throw std::runtime_error("GenreClassifier: Model not loaded");
    }
    
    // Get audio samples
    size_t numSamples = static_cast<size_t>(m_sampleRate * m_analysisDuration);
    numSamples = std::min(numSamples, audio.getNumSamples());
    
    // Use first channel
    const float* samples = audio.getReadPointer(0);
    
    // Compute mel spectrogram
    auto melSpec = computeMelSpectrogram(samples, numSamples);
    
    // Run inference
    auto logits = runInference(melSpec);
    
    // Apply softmax
    softmax(logits);
    
    return logits;
}

std::vector<GenreResult> GenreClassifier::getTopGenres(const AudioBuffer& audio, int topN) {
    auto probs = getGenreProbabilities(audio);
    
    // Create index array
    std::vector<int> indices(NUM_GENRES);
    std::iota(indices.begin(), indices.end(), 0);
    
    // Sort by probability (descending)
    std::sort(indices.begin(), indices.end(), [&probs](int a, int b) {
        return probs[a] > probs[b];
    });
    
    // Return top N
    std::vector<GenreResult> results;
    for (int i = 0; i < std::min(topN, NUM_GENRES); ++i) {
        GenreResult result;
        result.genreIndex = indices[i];
        result.genre = GENRE_NAMES[indices[i]];
        result.confidence = probs[indices[i]];
        results.push_back(result);
    }
    
    return results;
}

std::vector<float> GenreClassifier::computeMelSpectrogram(const float* audio, size_t numSamples) {
    // Compute number of frames
    size_t numFrames = (numSamples - N_FFT) / HOP_LENGTH + 1;
    
    // Allocate mel spectrogram buffer
    std::vector<float> melSpec(N_MELS * numFrames, 0.0f);
    
    // Hann window
    std::vector<float> window(N_FFT);
    for (int i = 0; i < N_FFT; ++i) {
        window[i] = 0.5f * (1.0f - std::cos(2.0f * M_PI * i / (N_FFT - 1)));
    }
    
    // Mel filter bank (simplified - in production use proper mel filterbank)
    std::vector<std::vector<float>> melFilters(N_MELS, std::vector<float>(N_FFT / 2 + 1, 0.0f));
    
    // Create triangular mel filters
    float melMin = 0.0f;
    float melMax = 2595.0f * std::log10(1.0f + (m_sampleRate / 2.0f) / 700.0f);
    
    std::vector<float> melPoints(N_MELS + 2);
    for (int i = 0; i < N_MELS + 2; ++i) {
        float mel = melMin + (melMax - melMin) * i / (N_MELS + 1);
        melPoints[i] = 700.0f * (std::pow(10.0f, mel / 2595.0f) - 1.0f);
    }
    
    // Convert to FFT bins
    std::vector<int> fftBins(N_MELS + 2);
    for (int i = 0; i < N_MELS + 2; ++i) {
        fftBins[i] = static_cast<int>(std::floor((N_FFT + 1) * melPoints[i] / m_sampleRate));
        fftBins[i] = std::min(fftBins[i], N_FFT / 2);
    }
    
    // Create filters
    for (int m = 0; m < N_MELS; ++m) {
        for (int k = fftBins[m]; k < fftBins[m + 1]; ++k) {
            if (k < N_FFT / 2 + 1) {
                melFilters[m][k] = static_cast<float>(k - fftBins[m]) / (fftBins[m + 1] - fftBins[m]);
            }
        }
        for (int k = fftBins[m + 1]; k < fftBins[m + 2]; ++k) {
            if (k < N_FFT / 2 + 1) {
                melFilters[m][k] = static_cast<float>(fftBins[m + 2] - k) / (fftBins[m + 2] - fftBins[m + 1]);
            }
        }
    }
    
    // Process each frame
    for (size_t frame = 0; frame < numFrames; ++frame) {
        size_t start = frame * HOP_LENGTH;
        
        // Compute power spectrum (simplified DFT)
        std::vector<float> powerSpec(N_FFT / 2 + 1, 0.0f);
        
        for (int k = 0; k < N_FFT / 2 + 1; ++k) {
            float real = 0.0f, imag = 0.0f;
            
            for (int n = 0; n < N_FFT && (start + n) < numSamples; ++n) {
                float sample = audio[start + n] * window[n];
                float angle = -2.0f * M_PI * k * n / N_FFT;
                real += sample * std::cos(angle);
                imag += sample * std::sin(angle);
            }
            
            powerSpec[k] = real * real + imag * imag;
        }
        
        // Apply mel filterbank
        for (int m = 0; m < N_MELS; ++m) {
            float melEnergy = 0.0f;
            for (int k = 0; k < N_FFT / 2 + 1; ++k) {
                melEnergy += powerSpec[k] * melFilters[m][k];
            }
            
            // Convert to dB
            melEnergy = std::max(melEnergy, 1e-10f);
            melSpec[m * numFrames + frame] = 10.0f * std::log10(melEnergy);
        }
    }
    
    // Normalize
    float mean = 0.0f, std = 0.0f;
    for (float v : melSpec) mean += v;
    mean /= melSpec.size();
    for (float v : melSpec) std += (v - mean) * (v - mean);
    std = std::sqrt(std / melSpec.size()) + 1e-8f;
    
    for (float& v : melSpec) {
        v = (v - mean) / std;
    }
    
    return melSpec;
}

std::vector<float> GenreClassifier::runInference(const std::vector<float>& melSpec) {
    // Reshape for model: (1, 1, N_MELS, time)
    size_t numFrames = melSpec.size() / N_MELS;
    
    std::vector<int64_t> inputShape = {1, 1, N_MELS, static_cast<int64_t>(numFrames)};
    std::vector<float> output;
    
    if (!m_impl->inference->run(melSpec, inputShape, output)) {
        // Return uniform distribution on error
        return std::vector<float>(NUM_GENRES, 1.0f / NUM_GENRES);
    }
    
    return output;
}

void GenreClassifier::softmax(std::vector<float>& logits) {
    float maxVal = *std::max_element(logits.begin(), logits.end());
    
    float sum = 0.0f;
    for (float& v : logits) {
        v = std::exp(v - maxVal);
        sum += v;
    }
    
    for (float& v : logits) {
        v /= sum;
    }
}

} // namespace AudioAI

