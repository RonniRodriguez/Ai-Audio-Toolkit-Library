/**
 * @file test_window_functions.cpp
 * @brief Window functions unit tests
 */

#include <gtest/gtest.h>
#include <AudioAI/util/WindowFunctions.h>
#include <cmath>
#include <numeric>

using namespace AudioAI;

class WindowFunctionsTest : public ::testing::Test {
protected:
    static constexpr size_t WINDOW_SIZE = 256;
    static constexpr float TOLERANCE = 1e-5f;
};

TEST_F(WindowFunctionsTest, RectangularWindow) {
    std::vector<float> window(WINDOW_SIZE);
    WindowFunctions::rectangular(window.data(), WINDOW_SIZE);
    
    for (size_t i = 0; i < WINDOW_SIZE; ++i) {
        EXPECT_FLOAT_EQ(window[i], 1.0f);
    }
}

TEST_F(WindowFunctionsTest, HannWindowSymmetry) {
    std::vector<float> window(WINDOW_SIZE);
    WindowFunctions::hann(window.data(), WINDOW_SIZE);
    
    // Hann window should be symmetric
    for (size_t i = 0; i < WINDOW_SIZE / 2; ++i) {
        EXPECT_NEAR(window[i], window[WINDOW_SIZE - 1 - i], TOLERANCE);
    }
}

TEST_F(WindowFunctionsTest, HannWindowEnds) {
    std::vector<float> window(WINDOW_SIZE);
    WindowFunctions::hann(window.data(), WINDOW_SIZE);
    
    // Hann window should start and end at 0
    EXPECT_NEAR(window[0], 0.0f, TOLERANCE);
    EXPECT_NEAR(window[WINDOW_SIZE - 1], 0.0f, TOLERANCE);
}

TEST_F(WindowFunctionsTest, HannWindowPeak) {
    std::vector<float> window(WINDOW_SIZE);
    WindowFunctions::hann(window.data(), WINDOW_SIZE);
    
    // Peak should be at center, value = 1
    size_t center = WINDOW_SIZE / 2;
    EXPECT_NEAR(window[center], 1.0f, 0.01f);
}

TEST_F(WindowFunctionsTest, HammingWindowEnds) {
    std::vector<float> window(WINDOW_SIZE);
    WindowFunctions::hamming(window.data(), WINDOW_SIZE);
    
    // Hamming window has non-zero ends (~0.08)
    EXPECT_NEAR(window[0], 0.08f, 0.01f);
    EXPECT_NEAR(window[WINDOW_SIZE - 1], 0.08f, 0.01f);
}

TEST_F(WindowFunctionsTest, BlackmanWindow) {
    std::vector<float> window(WINDOW_SIZE);
    WindowFunctions::blackman(window.data(), WINDOW_SIZE);
    
    // Blackman window should have near-zero ends
    EXPECT_NEAR(window[0], 0.0f, 0.01f);
    EXPECT_NEAR(window[WINDOW_SIZE - 1], 0.0f, 0.01f);
    
    // Symmetric
    for (size_t i = 0; i < WINDOW_SIZE / 2; ++i) {
        EXPECT_NEAR(window[i], window[WINDOW_SIZE - 1 - i], TOLERANCE);
    }
}

TEST_F(WindowFunctionsTest, TriangularWindow) {
    std::vector<float> window(WINDOW_SIZE);
    WindowFunctions::triangular(window.data(), WINDOW_SIZE);
    
    // Should be zero at ends
    EXPECT_NEAR(window[0], 0.0f, 0.01f);
    EXPECT_NEAR(window[WINDOW_SIZE - 1], 0.0f, 0.01f);
    
    // Peak at center should be ~1
    size_t center = WINDOW_SIZE / 2;
    EXPECT_NEAR(window[center], 1.0f, 0.02f);
}

TEST_F(WindowFunctionsTest, GaussianWindow) {
    std::vector<float> window(WINDOW_SIZE);
    WindowFunctions::gaussian(window.data(), WINDOW_SIZE, 0.4f);
    
    // Symmetric
    for (size_t i = 0; i < WINDOW_SIZE / 2; ++i) {
        EXPECT_NEAR(window[i], window[WINDOW_SIZE - 1 - i], TOLERANCE);
    }
    
    // Peak at center
    size_t center = WINDOW_SIZE / 2;
    EXPECT_FLOAT_EQ(window[center], 1.0f);
}

TEST_F(WindowFunctionsTest, TukeyWindowAlpha0) {
    std::vector<float> window(WINDOW_SIZE);
    WindowFunctions::tukey(window.data(), WINDOW_SIZE, 0.0f);
    
    // Alpha=0 should give rectangular window
    for (size_t i = 0; i < WINDOW_SIZE; ++i) {
        EXPECT_NEAR(window[i], 1.0f, TOLERANCE);
    }
}

TEST_F(WindowFunctionsTest, TukeyWindowAlpha1) {
    std::vector<float> window(WINDOW_SIZE);
    WindowFunctions::tukey(window.data(), WINDOW_SIZE, 1.0f);
    
    std::vector<float> hannWindow(WINDOW_SIZE);
    WindowFunctions::hann(hannWindow.data(), WINDOW_SIZE);
    
    // Alpha=1 should give Hann window
    for (size_t i = 0; i < WINDOW_SIZE; ++i) {
        EXPECT_NEAR(window[i], hannWindow[i], TOLERANCE);
    }
}

TEST_F(WindowFunctionsTest, CreateFunction) {
    auto window = WindowFunctions::create(WindowType::Hann, WINDOW_SIZE);
    
    EXPECT_EQ(window.size(), WINDOW_SIZE);
    EXPECT_NEAR(window[0], 0.0f, TOLERANCE);
}

TEST_F(WindowFunctionsTest, ApplyWindow) {
    std::vector<float> window(WINDOW_SIZE);
    WindowFunctions::hann(window.data(), WINDOW_SIZE);
    
    std::vector<float> signal(WINDOW_SIZE, 1.0f);
    
    WindowFunctions::apply(signal.data(), window.data(), WINDOW_SIZE);
    
    // After applying, signal should equal window
    for (size_t i = 0; i < WINDOW_SIZE; ++i) {
        EXPECT_FLOAT_EQ(signal[i], window[i]);
    }
}

TEST_F(WindowFunctionsTest, GetRecommendedOverlap) {
    EXPECT_FLOAT_EQ(WindowFunctions::getRecommendedOverlap(WindowType::Hann), 0.5f);
    EXPECT_FLOAT_EQ(WindowFunctions::getRecommendedOverlap(WindowType::Rectangular), 0.0f);
    EXPECT_GT(WindowFunctions::getRecommendedOverlap(WindowType::Blackman), 0.5f);
}

TEST_F(WindowFunctionsTest, GetName) {
    EXPECT_STREQ(WindowFunctions::getName(WindowType::Hann), "Hann");
    EXPECT_STREQ(WindowFunctions::getName(WindowType::Hamming), "Hamming");
    EXPECT_STREQ(WindowFunctions::getName(WindowType::Blackman), "Blackman");
}



