# Benchmarks CMakeLists.txt

# Find or fetch Google Benchmark
include(FetchContent)
FetchContent_Declare(
    googlebenchmark
    GIT_REPOSITORY https://github.com/google/benchmark.git
    GIT_TAG v1.8.3
)
set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googlebenchmark)

# Benchmark executable
add_executable(audio_ai_benchmarks
    benchmark_main.cpp
    benchmark_fft.cpp
    benchmark_filters.cpp
    benchmark_noise_suppressor.cpp
)

target_link_libraries(audio_ai_benchmarks PRIVATE
    AudioAIToolkit
    benchmark::benchmark
)

target_include_directories(audio_ai_benchmarks PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)



