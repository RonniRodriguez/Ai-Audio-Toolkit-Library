/**
 * @file test_fft.cpp
 * @brief FFT unit tests
 */

#include <gtest/gtest.h>
#include <AudioAI/dsp/fft/FFT.h>
#include <AudioAI/dsp/fft/RFFT.h>
#include <cmath>
#include <vector>

using namespace AudioAI;

class FFTTest : public ::testing::Test {
protected:
    static constexpr float TOLERANCE = 1e-5f;
};

TEST_F(FFTTest, PowerOfTwoCheck) {
    EXPECT_TRUE(isPowerOfTwo(1));
    EXPECT_TRUE(isPowerOfTwo(2));
    EXPECT_TRUE(isPowerOfTwo(256));
    EXPECT_TRUE(isPowerOfTwo(1024));
    
    EXPECT_FALSE(isPowerOfTwo(0));
    EXPECT_FALSE(isPowerOfTwo(3));
    EXPECT_FALSE(isPowerOfTwo(100));
}

TEST_F(FFTTest, NextPowerOfTwo) {
    EXPECT_EQ(nextPowerOfTwo(1), 1);
    EXPECT_EQ(nextPowerOfTwo(2), 2);
    EXPECT_EQ(nextPowerOfTwo(3), 4);
    EXPECT_EQ(nextPowerOfTwo(100), 128);
    EXPECT_EQ(nextPowerOfTwo(1000), 1024);
}

TEST_F(FFTTest, ForwardInverseIdentity) {
    const size_t N = 256;
    FFT fft(N);
    
    std::vector<Complex> original(N);
    for (size_t i = 0; i < N; ++i) {
        original[i] = Complex(std::sin(2.0f * Constants::PI * i / N), 0.0f);
    }
    
    std::vector<Complex> data = original;
    
    fft.forward(data.data());
    fft.inverse(data.data());
    
    for (size_t i = 0; i < N; ++i) {
        EXPECT_NEAR(data[i].real(), original[i].real(), TOLERANCE);
        EXPECT_NEAR(data[i].imag(), original[i].imag(), TOLERANCE);
    }
}

TEST_F(FFTTest, DCComponent) {
    const size_t N = 256;
    FFT fft(N);
    
    // Constant signal should have all energy in DC
    std::vector<Complex> data(N, Complex(1.0f, 0.0f));
    
    fft.forward(data.data());
    
    EXPECT_NEAR(data[0].real(), static_cast<float>(N), TOLERANCE);
    EXPECT_NEAR(data[0].imag(), 0.0f, TOLERANCE);
    
    for (size_t i = 1; i < N; ++i) {
        EXPECT_NEAR(std::abs(data[i]), 0.0f, TOLERANCE);
    }
}

TEST_F(FFTTest, SineWavePeak) {
    const size_t N = 256;
    FFT fft(N);
    
    // Single sine wave should have peak at its frequency bin
    const size_t targetBin = 10;
    std::vector<Complex> data(N);
    
    for (size_t i = 0; i < N; ++i) {
        float angle = 2.0f * Constants::PI * targetBin * i / N;
        data[i] = Complex(std::cos(angle), 0.0f);
    }
    
    fft.forward(data.data());
    
    // Find peak
    size_t peakBin = 0;
    float peakMag = 0.0f;
    
    for (size_t i = 0; i < N / 2; ++i) {
        float mag = std::abs(data[i]);
        if (mag > peakMag) {
            peakMag = mag;
            peakBin = i;
        }
    }
    
    EXPECT_EQ(peakBin, targetBin);
}

TEST_F(FFTTest, BinToFrequency) {
    FFT fft(1024);
    float sampleRate = 48000.0f;
    
    EXPECT_NEAR(fft.binToFrequency(0, sampleRate), 0.0f, TOLERANCE);
    EXPECT_NEAR(fft.binToFrequency(512, sampleRate), 24000.0f, TOLERANCE);
    EXPECT_NEAR(fft.binToFrequency(256, sampleRate), 12000.0f, TOLERANCE);
}

TEST_F(FFTTest, FrequencyToBin) {
    FFT fft(1024);
    float sampleRate = 48000.0f;
    
    EXPECT_NEAR(fft.frequencyToBin(0.0f, sampleRate), 0.0f, TOLERANCE);
    EXPECT_NEAR(fft.frequencyToBin(1000.0f, sampleRate), 21.333f, 0.01f);
}

// RFFT tests
class RFFTTest : public ::testing::Test {
protected:
    static constexpr float TOLERANCE = 1e-4f;
};

TEST_F(RFFTTest, NumBins) {
    RFFT rfft(1024);
    EXPECT_EQ(rfft.numBins(), 513);
    
    RFFT rfft2(2048);
    EXPECT_EQ(rfft2.numBins(), 1025);
}

TEST_F(RFFTTest, ForwardInverseIdentity) {
    const size_t N = 256;
    RFFT rfft(N);
    
    std::vector<float> original(N);
    for (size_t i = 0; i < N; ++i) {
        original[i] = std::sin(2.0f * Constants::PI * 10 * i / N);
    }
    
    std::vector<float> timeData = original;
    std::vector<Complex> freqData(rfft.numBins());
    std::vector<float> reconstructed(N);
    
    rfft.forward(timeData.data(), freqData.data());
    rfft.inverse(freqData.data(), reconstructed.data());
    
    for (size_t i = 0; i < N; ++i) {
        EXPECT_NEAR(reconstructed[i], original[i], TOLERANCE);
    }
}

TEST_F(RFFTTest, RealInputSymmetry) {
    const size_t N = 256;
    RFFT rfft(N);
    
    std::vector<float> timeData(N);
    for (size_t i = 0; i < N; ++i) {
        timeData[i] = std::sin(2.0f * Constants::PI * 10 * i / N);
    }
    
    std::vector<Complex> freqData(rfft.numBins());
    rfft.forward(timeData.data(), freqData.data());
    
    // DC and Nyquist should be purely real
    EXPECT_NEAR(freqData[0].imag(), 0.0f, TOLERANCE);
    EXPECT_NEAR(freqData[N/2].imag(), 0.0f, TOLERANCE);
}

TEST_F(RFFTTest, GetMagnitudes) {
    const size_t N = 256;
    RFFT rfft(N);
    
    std::vector<float> timeData(N, 1.0f);  // DC signal
    std::vector<Complex> freqData(rfft.numBins());
    std::vector<float> magnitudes(rfft.numBins());
    
    rfft.forward(timeData.data(), freqData.data());
    rfft.getMagnitudes(freqData.data(), magnitudes.data());
    
    EXPECT_NEAR(magnitudes[0], static_cast<float>(N), TOLERANCE);
    for (size_t i = 1; i < rfft.numBins(); ++i) {
        EXPECT_NEAR(magnitudes[i], 0.0f, TOLERANCE);
    }
}



