/**
 * @file test_filters.cpp
 * @brief Filter unit tests
 */

#include <gtest/gtest.h>
#include <AudioAI/dsp/filters/Biquad.h>
#include <AudioAI/dsp/filters/FIRFilter.h>
#include <AudioAI/dsp/filters/IIRFilter.h>
#include <cmath>
#include <vector>

using namespace AudioAI;

class BiquadTest : public ::testing::Test {
protected:
    static constexpr float SAMPLE_RATE = 48000.0f;
    static constexpr float TOLERANCE = 0.01f;
};

TEST_F(BiquadTest, PassThrough) {
    Biquad filter;
    // Default filter should be pass-through
    
    float input = 0.5f;
    float output = filter.process(input);
    
    EXPECT_FLOAT_EQ(output, input);
}

TEST_F(BiquadTest, LowPassAttenuation) {
    Biquad filter;
    filter.setLowPass(SAMPLE_RATE, 1000.0f, 0.707f);
    
    // Generate high frequency signal
    std::vector<float> output(1000);
    for (size_t i = 0; i < 1000; ++i) {
        float input = std::sin(2.0f * Constants::PI * 10000.0f * i / SAMPLE_RATE);
        output[i] = filter.process(input);
    }
    
    // After settling, output should be attenuated
    float rms = 0.0f;
    for (size_t i = 500; i < 1000; ++i) {
        rms += output[i] * output[i];
    }
    rms = std::sqrt(rms / 500.0f);
    
    EXPECT_LT(rms, 0.1f);  // Should be heavily attenuated
}

TEST_F(BiquadTest, LowPassPassband) {
    Biquad filter;
    filter.setLowPass(SAMPLE_RATE, 1000.0f, 0.707f);
    
    // Generate low frequency signal
    std::vector<float> output(1000);
    for (size_t i = 0; i < 1000; ++i) {
        float input = std::sin(2.0f * Constants::PI * 100.0f * i / SAMPLE_RATE);
        output[i] = filter.process(input);
    }
    
    // After settling, output should be close to input amplitude
    float rms = 0.0f;
    for (size_t i = 500; i < 1000; ++i) {
        rms += output[i] * output[i];
    }
    rms = std::sqrt(rms / 500.0f);
    
    EXPECT_GT(rms, 0.5f);  // Should mostly pass through
}

TEST_F(BiquadTest, HighPassAttenuation) {
    Biquad filter;
    filter.setHighPass(SAMPLE_RATE, 1000.0f, 0.707f);
    
    // Generate low frequency signal
    std::vector<float> output(1000);
    for (size_t i = 0; i < 1000; ++i) {
        float input = std::sin(2.0f * Constants::PI * 100.0f * i / SAMPLE_RATE);
        output[i] = filter.process(input);
    }
    
    float rms = 0.0f;
    for (size_t i = 500; i < 1000; ++i) {
        rms += output[i] * output[i];
    }
    rms = std::sqrt(rms / 500.0f);
    
    EXPECT_LT(rms, 0.1f);  // Should be attenuated
}

TEST_F(BiquadTest, MagnitudeResponse) {
    Biquad filter;
    filter.setLowPass(SAMPLE_RATE, 1000.0f, 0.707f);
    
    // At cutoff frequency, magnitude should be ~-3dB
    float magAtCutoff = filter.getMagnitudeResponse(1000.0f, SAMPLE_RATE);
    float dbAtCutoff = linearToDb(magAtCutoff);
    
    EXPECT_NEAR(dbAtCutoff, -3.0f, 0.5f);
}

TEST_F(BiquadTest, Reset) {
    Biquad filter;
    filter.setLowPass(SAMPLE_RATE, 1000.0f, 0.707f);
    
    // Process some samples
    for (int i = 0; i < 100; ++i) {
        filter.process(0.5f);
    }
    
    filter.reset();
    
    // After reset, processing zero should give zero
    float output = filter.process(0.0f);
    EXPECT_FLOAT_EQ(output, 0.0f);
}

TEST_F(BiquadTest, ProcessBlock) {
    Biquad filter;
    filter.setLowPass(SAMPLE_RATE, 1000.0f, 0.707f);
    
    std::vector<float> input(100, 1.0f);
    std::vector<float> output(100);
    
    filter.processBlock(input.data(), output.data(), 100);
    
    // Output should be different from input (filtered)
    bool different = false;
    for (size_t i = 0; i < 100; ++i) {
        if (std::abs(output[i] - input[i]) > 0.001f) {
            different = true;
            break;
        }
    }
    
    EXPECT_TRUE(different);
}

// FIR Filter tests
class FIRFilterTest : public ::testing::Test {
protected:
    static constexpr float SAMPLE_RATE = 48000.0f;
};

TEST_F(FIRFilterTest, DesignLowPass) {
    auto coeffs = FIRFilter::designLowPass(SAMPLE_RATE, 1000.0f, 64);
    
    EXPECT_EQ(coeffs.size(), 64);
    
    // Coefficients should sum to ~1 (for normalized filter)
    float sum = 0.0f;
    for (float c : coeffs) {
        sum += c;
    }
    EXPECT_NEAR(sum, 1.0f, 0.01f);
}

TEST_F(FIRFilterTest, DesignHighPass) {
    auto coeffs = FIRFilter::designHighPass(SAMPLE_RATE, 1000.0f, 65);
    
    EXPECT_EQ(coeffs.size(), 65);
    
    // Sum should be ~0 for highpass
    float sum = 0.0f;
    for (float c : coeffs) {
        sum += c;
    }
    EXPECT_NEAR(sum, 0.0f, 0.1f);
}

TEST_F(FIRFilterTest, ProcessDC) {
    auto coeffs = FIRFilter::designLowPass(SAMPLE_RATE, 1000.0f, 64);
    FIRFilter filter(coeffs);
    
    // After settling, DC input should produce DC output
    for (int i = 0; i < 100; ++i) {
        filter.process(1.0f);
    }
    
    float output = filter.process(1.0f);
    EXPECT_NEAR(output, 1.0f, 0.05f);
}

// IIR Filter tests
class IIRFilterTest : public ::testing::Test {
protected:
    static constexpr float SAMPLE_RATE = 48000.0f;
};

TEST_F(IIRFilterTest, ButterworthStability) {
    IIRFilter filter;
    filter.designButterworth(IIRFilter::Type::LowPass, SAMPLE_RATE, 1000.0f, 4);
    
    EXPECT_TRUE(filter.isStable());
}

TEST_F(IIRFilterTest, HigherOrderButterworth) {
    IIRFilter filter;
    filter.designButterworth(IIRFilter::Type::LowPass, SAMPLE_RATE, 1000.0f, 8);
    
    EXPECT_TRUE(filter.isStable());
    EXPECT_EQ(filter.order(), 8);
}



