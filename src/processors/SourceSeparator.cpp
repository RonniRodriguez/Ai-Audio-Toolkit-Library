#include "AudioAI/processors/SourceSeparator.h"
#include <cmath>
#include <algorithm>
#include <numeric>
#include <stdexcept>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// ONNX Runtime (optional - stub implementation if not available)
#ifdef USE_ONNX_RUNTIME
#include <onnxruntime_cxx_api.h>
#endif

namespace AudioAI {

struct SourceSeparator::Impl {
#ifdef USE_ONNX_RUNTIME
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "SourceSeparator"};
    Ort::SessionOptions sessionOptions;
    std::unique_ptr<Ort::Session> session;
    Ort::MemoryInfo memoryInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
#endif
    bool modelLoaded = false;
    
    // Streaming state
    std::vector<float> inputBuffer;
    std::vector<float> outputBuffer;
    std::vector<float> overlapBuffer;
};

SourceSeparator::SourceSeparator(int sampleRate, Mode mode)
    : pImpl_(std::make_unique<Impl>())
    , sampleRate_(sampleRate)
    , mode_(mode)
{
#ifdef USE_ONNX_RUNTIME
    pImpl_->sessionOptions.SetIntraOpNumThreads(1);
    pImpl_->sessionOptions.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
#endif
}

SourceSeparator::~SourceSeparator() = default;

bool SourceSeparator::loadModel(const std::string& modelPath) {
#ifdef USE_ONNX_RUNTIME
    try {
        pImpl_->session = std::make_unique<Ort::Session>(
            pImpl_->env, modelPath.c_str(), pImpl_->sessionOptions);
        pImpl_->modelLoaded = true;
        return true;
    } catch (const Ort::Exception& e) {
        pImpl_->modelLoaded = false;
        return false;
    }
#else
    // Stub: pretend model loaded for testing
    pImpl_->modelLoaded = true;
    return true;
#endif
}

bool SourceSeparator::isModelLoaded() const {
    return pImpl_->modelLoaded;
}

std::vector<std::complex<float>> SourceSeparator::computeSTFT(const std::vector<float>& audio) {
    const int nBins = fftSize_ / 2 + 1;
    const int nFrames = (audio.size() - fftSize_) / hopSize_ + 1;
    
    std::vector<std::complex<float>> stft(nBins * nFrames);
    
    // Hann window
    std::vector<float> window(fftSize_);
    for (int i = 0; i < fftSize_; ++i) {
        window[i] = 0.5f * (1.0f - std::cos(2.0f * M_PI * i / (fftSize_ - 1)));
    }
    
    // Simple DFT (in production, use FFT library)
    for (int frame = 0; frame < nFrames; ++frame) {
        int start = frame * hopSize_;
        
        for (int k = 0; k < nBins; ++k) {
            std::complex<float> sum(0.0f, 0.0f);
            
            for (int n = 0; n < fftSize_; ++n) {
                float sample = (start + n < audio.size()) ? audio[start + n] * window[n] : 0.0f;
                float angle = -2.0f * M_PI * k * n / fftSize_;
                sum += sample * std::complex<float>(std::cos(angle), std::sin(angle));
            }
            
            stft[frame * nBins + k] = sum;
        }
    }
    
    return stft;
}

std::vector<float> SourceSeparator::computeISTFT(const std::vector<std::complex<float>>& spec) {
    const int nBins = fftSize_ / 2 + 1;
    const int nFrames = spec.size() / nBins;
    const int outputLength = (nFrames - 1) * hopSize_ + fftSize_;
    
    std::vector<float> output(outputLength, 0.0f);
    std::vector<float> windowSum(outputLength, 0.0f);
    
    // Hann window
    std::vector<float> window(fftSize_);
    for (int i = 0; i < fftSize_; ++i) {
        window[i] = 0.5f * (1.0f - std::cos(2.0f * M_PI * i / (fftSize_ - 1)));
    }
    
    // Inverse DFT for each frame
    for (int frame = 0; frame < nFrames; ++frame) {
        int start = frame * hopSize_;
        
        for (int n = 0; n < fftSize_; ++n) {
            float sum = 0.0f;
            
            // Reconstruct using Hermitian symmetry
            for (int k = 0; k < nBins; ++k) {
                float angle = 2.0f * M_PI * k * n / fftSize_;
                std::complex<float> coeff = spec[frame * nBins + k];
                sum += coeff.real() * std::cos(angle) - coeff.imag() * std::sin(angle);
                
                // Mirror for negative frequencies (except DC and Nyquist)
                if (k > 0 && k < nBins - 1) {
                    sum += coeff.real() * std::cos(angle) + coeff.imag() * std::sin(angle);
                }
            }
            
            sum /= fftSize_;
            
            if (start + n < outputLength) {
                output[start + n] += sum * window[n];
                windowSum[start + n] += window[n] * window[n];
            }
        }
    }
    
    // Normalize by window sum
    for (size_t i = 0; i < output.size(); ++i) {
        if (windowSum[i] > 1e-8f) {
            output[i] /= windowSum[i];
        }
    }
    
    return output;
}

SourceSeparator::SeparationResult SourceSeparator::separate(const std::vector<float>& input) {
    SeparationResult result;
    
    if (!pImpl_->modelLoaded || input.empty()) {
        // Return input as instrumental if no model
        result.vocals.resize(input.size(), 0.0f);
        result.instrumental = input;
        return result;
    }
    
    // Compute STFT
    auto stft = computeSTFT(input);
    const int nBins = fftSize_ / 2 + 1;
    const int nFrames = stft.size() / nBins;
    
#ifdef USE_ONNX_RUNTIME
    // Prepare input tensor [1, 2, nBins, nFrames]
    std::vector<float> inputTensor(2 * nBins * nFrames);
    for (int f = 0; f < nFrames; ++f) {
        for (int b = 0; b < nBins; ++b) {
            inputTensor[0 * nBins * nFrames + b * nFrames + f] = stft[f * nBins + b].real();
            inputTensor[1 * nBins * nFrames + b * nFrames + f] = stft[f * nBins + b].imag();
        }
    }
    
    std::vector<int64_t> inputShape = {1, 2, nBins, nFrames};
    Ort::Value inputOrt = Ort::Value::CreateTensor<float>(
        pImpl_->memoryInfo, inputTensor.data(), inputTensor.size(),
        inputShape.data(), inputShape.size());
    
    // Run inference
    const char* inputNames[] = {"mixture_spec"};
    const char* outputNames[] = {"vocal_mask"};
    
    auto outputs = pImpl_->session->Run(Ort::RunOptions{nullptr},
                                        inputNames, &inputOrt, 1,
                                        outputNames, 1);
    
    // Get mask
    float* maskData = outputs[0].GetTensorMutableData<float>();
    
    // Apply mask to get vocals
    std::vector<std::complex<float>> vocalStft(stft.size());
    std::vector<std::complex<float>> instStft(stft.size());
    
    for (int f = 0; f < nFrames; ++f) {
        for (int b = 0; b < nBins; ++b) {
            float maskReal = maskData[0 * nBins * nFrames + b * nFrames + f];
            float maskImag = maskData[1 * nBins * nFrames + b * nFrames + f];
            
            std::complex<float> mask(maskReal, maskImag);
            std::complex<float> orig = stft[f * nBins + b];
            
            vocalStft[f * nBins + b] = mask * orig;
            instStft[f * nBins + b] = (1.0f - mask) * orig;
        }
    }
    
    // ISTFT
    result.vocals = computeISTFT(vocalStft);
    result.instrumental = computeISTFT(instStft);
#else
    // Stub: simple spectral separation based on frequency
    // (vocals tend to be in mid frequencies)
    std::vector<std::complex<float>> vocalStft(stft.size());
    std::vector<std::complex<float>> instStft(stft.size());
    
    const int lowCut = nBins / 8;      // ~275 Hz at 44.1kHz
    const int highCut = nBins * 3 / 4; // ~8kHz at 44.1kHz
    
    for (int f = 0; f < nFrames; ++f) {
        for (int b = 0; b < nBins; ++b) {
            float vocalWeight = 0.0f;
            
            // Simple vocal range estimation
            if (b >= lowCut && b <= highCut) {
                // Smooth transition
                float pos = (float)(b - lowCut) / (highCut - lowCut);
                vocalWeight = std::sin(pos * M_PI);
                vocalWeight *= vocalWeight; // Sharper
            }
            
            std::complex<float> orig = stft[f * nBins + b];
            vocalStft[f * nBins + b] = vocalWeight * orig;
            instStft[f * nBins + b] = (1.0f - vocalWeight) * orig;
        }
    }
    
    result.vocals = computeISTFT(vocalStft);
    result.instrumental = computeISTFT(instStft);
#endif
    
    // Trim to input length
    result.vocals.resize(input.size());
    result.instrumental.resize(input.size());
    
    // Apply mix amount
    if (mixAmount_ < 1.0f) {
        for (size_t i = 0; i < input.size(); ++i) {
            result.vocals[i] = mixAmount_ * result.vocals[i] + (1.0f - mixAmount_) * input[i];
            result.instrumental[i] = mixAmount_ * result.instrumental[i] + (1.0f - mixAmount_) * input[i];
        }
    }
    
    return result;
}

std::vector<float> SourceSeparator::extractVocals(const std::vector<float>& input) {
    return separate(input).vocals;
}

std::vector<float> SourceSeparator::extractInstrumental(const std::vector<float>& input) {
    return separate(input).instrumental;
}

void SourceSeparator::processStreaming(const std::vector<float>& input,
                                       std::vector<float>& outputVocals,
                                       std::vector<float>& outputInstrumental) {
    // Add to input buffer
    pImpl_->inputBuffer.insert(pImpl_->inputBuffer.end(), input.begin(), input.end());
    
    // Process when we have enough samples
    const int chunkSize = fftSize_ * 4;
    
    if (pImpl_->inputBuffer.size() >= chunkSize) {
        // Process chunk
        std::vector<float> chunk(pImpl_->inputBuffer.begin(), 
                                  pImpl_->inputBuffer.begin() + chunkSize);
        
        auto result = separate(chunk);
        
        // Output with overlap-add
        outputVocals = result.vocals;
        outputInstrumental = result.instrumental;
        
        // Keep overlap for next chunk
        int overlap = fftSize_;
        pImpl_->inputBuffer.erase(pImpl_->inputBuffer.begin(), 
                                   pImpl_->inputBuffer.begin() + chunkSize - overlap);
    } else {
        outputVocals.clear();
        outputInstrumental.clear();
    }
}

void SourceSeparator::reset() {
    pImpl_->inputBuffer.clear();
    pImpl_->outputBuffer.clear();
    pImpl_->overlapBuffer.clear();
}

} // namespace AudioAI

