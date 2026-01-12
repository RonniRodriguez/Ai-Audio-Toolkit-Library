/**
 * @file benchmark_fft.cpp
 * @brief FFT performance benchmarks
 */

#include <benchmark/benchmark.h>
#include <AudioAI/dsp/fft/FFT.h>
#include <AudioAI/dsp/fft/RFFT.h>
#include <vector>
#include <random>

using namespace AudioAI;

// Benchmark FFT forward transform
static void BM_FFT_Forward(benchmark::State& state) {
    size_t size = state.range(0);
    FFT fft(size);
    
    std::vector<Complex> data(size);
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    
    for (auto& d : data) {
        d = Complex(dist(gen), 0.0f);
    }
    
    for (auto _ : state) {
        fft.forward(data.data());
        benchmark::DoNotOptimize(data.data());
    }
    
    state.SetItemsProcessed(state.iterations() * size);
    state.SetBytesProcessed(state.iterations() * size * sizeof(Complex));
}

BENCHMARK(BM_FFT_Forward)
    ->Args({256})
    ->Args({512})
    ->Args({1024})
    ->Args({2048})
    ->Args({4096})
    ->Args({8192})
    ->Unit(benchmark::kMicrosecond);

// Benchmark FFT inverse transform
static void BM_FFT_Inverse(benchmark::State& state) {
    size_t size = state.range(0);
    FFT fft(size);
    
    std::vector<Complex> data(size);
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    
    for (auto& d : data) {
        d = Complex(dist(gen), dist(gen));
    }
    
    for (auto _ : state) {
        fft.inverse(data.data());
        benchmark::DoNotOptimize(data.data());
    }
    
    state.SetItemsProcessed(state.iterations() * size);
}

BENCHMARK(BM_FFT_Inverse)
    ->Args({256})
    ->Args({512})
    ->Args({1024})
    ->Args({2048})
    ->Args({4096})
    ->Unit(benchmark::kMicrosecond);

// Benchmark RFFT
static void BM_RFFT_Forward(benchmark::State& state) {
    size_t size = state.range(0);
    RFFT rfft(size);
    
    std::vector<float> timeData(size);
    std::vector<Complex> freqData(rfft.numBins());
    
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    
    for (auto& d : timeData) {
        d = dist(gen);
    }
    
    for (auto _ : state) {
        rfft.forward(timeData.data(), freqData.data());
        benchmark::DoNotOptimize(freqData.data());
    }
    
    state.SetItemsProcessed(state.iterations() * size);
}

BENCHMARK(BM_RFFT_Forward)
    ->Args({256})
    ->Args({512})
    ->Args({1024})
    ->Args({2048})
    ->Args({4096})
    ->Unit(benchmark::kMicrosecond);

// Benchmark RFFT inverse
static void BM_RFFT_Inverse(benchmark::State& state) {
    size_t size = state.range(0);
    RFFT rfft(size);
    
    std::vector<float> timeData(size);
    std::vector<Complex> freqData(rfft.numBins());
    
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    
    for (auto& d : freqData) {
        d = Complex(dist(gen), dist(gen));
    }
    // Make DC and Nyquist real
    freqData[0] = Complex(freqData[0].real(), 0.0f);
    freqData[size/2] = Complex(freqData[size/2].real(), 0.0f);
    
    for (auto _ : state) {
        rfft.inverse(freqData.data(), timeData.data());
        benchmark::DoNotOptimize(timeData.data());
    }
    
    state.SetItemsProcessed(state.iterations() * size);
}

BENCHMARK(BM_RFFT_Inverse)
    ->Args({256})
    ->Args({512})
    ->Args({1024})
    ->Args({2048})
    ->Args({4096})
    ->Unit(benchmark::kMicrosecond);



