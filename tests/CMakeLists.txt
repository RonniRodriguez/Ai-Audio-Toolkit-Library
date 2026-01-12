# Tests CMakeLists.txt

# Find or fetch Google Test
include(FetchContent)
FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.14.0
)
FetchContent_MakeAvailable(googletest)

enable_testing()

# Test executable
add_executable(audio_ai_tests
    test_main.cpp
    test_audiobuffer.cpp
    test_fft.cpp
    test_filters.cpp
    test_window_functions.cpp
    test_tensor.cpp
)

target_link_libraries(audio_ai_tests PRIVATE
    AudioAIToolkit
    GTest::gtest
    GTest::gtest_main
)

target_include_directories(audio_ai_tests PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)

include(GoogleTest)
gtest_discover_tests(audio_ai_tests)



