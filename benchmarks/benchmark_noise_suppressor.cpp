/**
 * @file benchmark_noise_suppressor.cpp
 * @brief Noise suppressor performance benchmarks
 */

#include <benchmark/benchmark.h>
#include <AudioAI/processors/NoiseSuppressor.h>
#include <vector>
#include <random>
#include <cmath>

using namespace AudioAI;

// Benchmark noise suppressor initialization
static void BM_NoiseSuppressor_Init(benchmark::State& state) {
    float sampleRate = static_cast<float>(state.range(0));
    size_t blockSize = state.range(1);
    
    for (auto _ : state) {
        NoiseSuppressor suppressor;
        auto result = suppressor.initialize(sampleRate, blockSize);
        benchmark::DoNotOptimize(result);
    }
}

BENCHMARK(BM_NoiseSuppressor_Init)
    ->Args({48000, 256})
    ->Args({48000, 512})
    ->Args({44100, 256})
    ->Args({44100, 512})
    ->Unit(benchmark::kMillisecond);

// Benchmark noise suppressor processing
static void BM_NoiseSuppressor_Process(benchmark::State& state) {
    float sampleRate = static_cast<float>(state.range(0));
    size_t blockSize = state.range(1);
    
    NoiseSuppressor suppressor;
    suppressor.initialize(sampleRate, blockSize);
    suppressor.setMode(NoiseSuppressionMode::Normal);
    
    std::vector<float> input(blockSize);
    std::vector<float> output(blockSize);
    
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    
    // Generate noisy signal
    for (size_t i = 0; i < blockSize; ++i) {
        float t = static_cast<float>(i) / sampleRate;
        input[i] = 0.5f * std::sin(2.0f * 3.14159f * 440.0f * t) + 0.2f * dist(gen);
    }
    
    for (auto _ : state) {
        suppressor.processBuffer(input.data(), output.data(), blockSize);
        benchmark::DoNotOptimize(output.data());
    }
    
    // Calculate real-time factor
    double blockDurationMs = 1000.0 * blockSize / sampleRate;
    state.counters["RTF"] = benchmark::Counter(
        state.iterations() * blockDurationMs,
        benchmark::Counter::kIsRate | benchmark::Counter::kInvert
    );
    
    state.SetItemsProcessed(state.iterations() * blockSize);
}

BENCHMARK(BM_NoiseSuppressor_Process)
    ->Args({48000, 128})
    ->Args({48000, 256})
    ->Args({48000, 512})
    ->Args({44100, 128})
    ->Args({44100, 256})
    ->Args({44100, 512})
    ->Unit(benchmark::kMicrosecond);

// Benchmark different suppression modes
static void BM_NoiseSuppressor_Modes(benchmark::State& state) {
    NoiseSuppressionMode mode = static_cast<NoiseSuppressionMode>(state.range(0));
    size_t blockSize = 512;
    float sampleRate = 48000.0f;
    
    NoiseSuppressor suppressor;
    suppressor.initialize(sampleRate, blockSize);
    suppressor.setMode(mode);
    
    std::vector<float> input(blockSize);
    std::vector<float> output(blockSize);
    
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    
    for (auto& s : input) {
        s = dist(gen);
    }
    
    for (auto _ : state) {
        suppressor.processBuffer(input.data(), output.data(), blockSize);
        benchmark::DoNotOptimize(output.data());
    }
    
    state.SetItemsProcessed(state.iterations() * blockSize);
}

BENCHMARK(BM_NoiseSuppressor_Modes)
    ->Args({static_cast<int>(NoiseSuppressionMode::Light)})
    ->Args({static_cast<int>(NoiseSuppressionMode::Normal)})
    ->Args({static_cast<int>(NoiseSuppressionMode::Aggressive)})
    ->Args({static_cast<int>(NoiseSuppressionMode::Maximum)})
    ->Unit(benchmark::kMicrosecond);

// Benchmark latency measurement
static void BM_NoiseSuppressor_Latency(benchmark::State& state) {
    size_t blockSize = state.range(0);
    float sampleRate = 48000.0f;
    
    NoiseSuppressor suppressor;
    suppressor.initialize(sampleRate, blockSize);
    
    size_t latency = suppressor.getLatency();
    
    for (auto _ : state) {
        benchmark::DoNotOptimize(latency);
    }
    
    // Report latency in milliseconds
    double latencyMs = 1000.0 * latency / sampleRate;
    state.counters["LatencyMs"] = latencyMs;
    state.counters["LatencySamples"] = latency;
}

BENCHMARK(BM_NoiseSuppressor_Latency)
    ->Args({128})
    ->Args({256})
    ->Args({512})
    ->Args({1024})
    ->Unit(benchmark::kNanosecond);



