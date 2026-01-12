/**
 * @file benchmark_filters.cpp
 * @brief Filter performance benchmarks
 */

#include <benchmark/benchmark.h>
#include <AudioAI/dsp/filters/Biquad.h>
#include <AudioAI/dsp/filters/FIRFilter.h>
#include <AudioAI/dsp/filters/IIRFilter.h>
#include <vector>
#include <random>

using namespace AudioAI;

// Benchmark biquad filter processing
static void BM_Biquad_Process(benchmark::State& state) {
    size_t numSamples = state.range(0);
    
    Biquad filter;
    filter.setLowPass(48000.0f, 1000.0f, 0.707f);
    
    std::vector<float> buffer(numSamples);
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    
    for (auto& s : buffer) {
        s = dist(gen);
    }
    
    for (auto _ : state) {
        filter.processBlock(buffer.data(), numSamples);
        benchmark::DoNotOptimize(buffer.data());
    }
    
    state.SetItemsProcessed(state.iterations() * numSamples);
}

BENCHMARK(BM_Biquad_Process)
    ->Args({64})
    ->Args({128})
    ->Args({256})
    ->Args({512})
    ->Args({1024})
    ->Args({2048})
    ->Unit(benchmark::kMicrosecond);

// Benchmark cascaded biquad filter
static void BM_BiquadCascade_Process(benchmark::State& state) {
    size_t numSamples = state.range(0);
    int order = state.range(1);
    
    BiquadCascade filter;
    filter.setButterworthLowPass(48000.0f, 1000.0f, order);
    
    std::vector<float> buffer(numSamples);
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    
    for (auto& s : buffer) {
        s = dist(gen);
    }
    
    for (auto _ : state) {
        filter.processBlock(buffer.data(), numSamples);
        benchmark::DoNotOptimize(buffer.data());
    }
    
    state.SetItemsProcessed(state.iterations() * numSamples);
}

BENCHMARK(BM_BiquadCascade_Process)
    ->Args({512, 2})
    ->Args({512, 4})
    ->Args({512, 8})
    ->Args({1024, 4})
    ->Args({1024, 8})
    ->Unit(benchmark::kMicrosecond);

// Benchmark FIR filter
static void BM_FIR_Process(benchmark::State& state) {
    size_t numSamples = state.range(0);
    size_t numTaps = state.range(1);
    
    auto coeffs = FIRFilter::designLowPass(48000.0f, 1000.0f, numTaps);
    FIRFilter filter(coeffs);
    
    std::vector<float> buffer(numSamples);
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    
    for (auto& s : buffer) {
        s = dist(gen);
    }
    
    for (auto _ : state) {
        filter.processBlock(buffer.data(), numSamples);
        benchmark::DoNotOptimize(buffer.data());
    }
    
    state.SetItemsProcessed(state.iterations() * numSamples);
}

BENCHMARK(BM_FIR_Process)
    ->Args({512, 32})
    ->Args({512, 64})
    ->Args({512, 128})
    ->Args({1024, 64})
    ->Args({1024, 128})
    ->Unit(benchmark::kMicrosecond);

// Benchmark IIR filter
static void BM_IIR_Process(benchmark::State& state) {
    size_t numSamples = state.range(0);
    int order = state.range(1);
    
    IIRFilter filter;
    filter.designButterworth(IIRFilter::Type::LowPass, 48000.0f, 1000.0f, order);
    
    std::vector<float> buffer(numSamples);
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    
    for (auto& s : buffer) {
        s = dist(gen);
    }
    
    for (auto _ : state) {
        filter.processBlock(buffer.data(), numSamples);
        benchmark::DoNotOptimize(buffer.data());
    }
    
    state.SetItemsProcessed(state.iterations() * numSamples);
}

BENCHMARK(BM_IIR_Process)
    ->Args({512, 4})
    ->Args({512, 8})
    ->Args({1024, 4})
    ->Args({1024, 8})
    ->Unit(benchmark::kMicrosecond);



