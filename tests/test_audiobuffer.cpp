/**
 * @file test_audiobuffer.cpp
 * @brief AudioBuffer unit tests
 */

#include <gtest/gtest.h>
#include <AudioAI/util/AudioBuffer.h>
#include <cmath>

using namespace AudioAI;

class AudioBufferTest : public ::testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

TEST_F(AudioBufferTest, DefaultConstruction) {
    AudioBuffer buffer;
    EXPECT_TRUE(buffer.isEmpty());
    EXPECT_EQ(buffer.getNumChannels(), 0);
    EXPECT_EQ(buffer.getNumSamples(), 0);
}

TEST_F(AudioBufferTest, ParameterizedConstruction) {
    AudioBuffer buffer(2, 512);
    EXPECT_FALSE(buffer.isEmpty());
    EXPECT_EQ(buffer.getNumChannels(), 2);
    EXPECT_EQ(buffer.getNumSamples(), 512);
}

TEST_F(AudioBufferTest, Clear) {
    AudioBuffer buffer(1, 100);
    
    // Fill with non-zero values
    float* data = buffer.getWritePointer(0);
    for (size_t i = 0; i < 100; ++i) {
        data[i] = 1.0f;
    }
    
    buffer.clear();
    
    // Check all zeros
    const float* readData = buffer.getReadPointer(0);
    for (size_t i = 0; i < 100; ++i) {
        EXPECT_FLOAT_EQ(readData[i], 0.0f);
    }
}

TEST_F(AudioBufferTest, SampleAccess) {
    AudioBuffer buffer(2, 100);
    
    buffer.setSample(0, 50, 0.5f);
    buffer.setSample(1, 75, -0.25f);
    
    EXPECT_FLOAT_EQ(buffer.getSample(0, 50), 0.5f);
    EXPECT_FLOAT_EQ(buffer.getSample(1, 75), -0.25f);
    EXPECT_FLOAT_EQ(buffer.getSample(0, 0), 0.0f);
}

TEST_F(AudioBufferTest, AddSample) {
    AudioBuffer buffer(1, 10);
    
    buffer.setSample(0, 5, 0.5f);
    buffer.addSample(0, 5, 0.3f);
    
    EXPECT_FLOAT_EQ(buffer.getSample(0, 5), 0.8f);
}

TEST_F(AudioBufferTest, ApplyGain) {
    AudioBuffer buffer(1, 100);
    
    float* data = buffer.getWritePointer(0);
    for (size_t i = 0; i < 100; ++i) {
        data[i] = 1.0f;
    }
    
    buffer.applyGain(0.5f);
    
    for (size_t i = 0; i < 100; ++i) {
        EXPECT_FLOAT_EQ(buffer.getSample(0, i), 0.5f);
    }
}

TEST_F(AudioBufferTest, ApplyGainRamp) {
    AudioBuffer buffer(1, 100);
    
    float* data = buffer.getWritePointer(0);
    for (size_t i = 0; i < 100; ++i) {
        data[i] = 1.0f;
    }
    
    buffer.applyGainRamp(0.0f, 1.0f);
    
    EXPECT_NEAR(buffer.getSample(0, 0), 0.0f, 0.01f);
    EXPECT_NEAR(buffer.getSample(0, 99), 1.0f, 0.01f);
    EXPECT_NEAR(buffer.getSample(0, 49), 0.5f, 0.02f);
}

TEST_F(AudioBufferTest, CopyFrom) {
    AudioBuffer source(1, 100);
    AudioBuffer dest(1, 100);
    
    float* data = source.getWritePointer(0);
    for (size_t i = 0; i < 100; ++i) {
        data[i] = static_cast<float>(i);
    }
    
    dest.copyFrom(source);
    
    for (size_t i = 0; i < 100; ++i) {
        EXPECT_FLOAT_EQ(dest.getSample(0, i), static_cast<float>(i));
    }
}

TEST_F(AudioBufferTest, AddFrom) {
    AudioBuffer a(1, 100);
    AudioBuffer b(1, 100);
    
    float* dataA = a.getWritePointer(0);
    float* dataB = b.getWritePointer(0);
    
    for (size_t i = 0; i < 100; ++i) {
        dataA[i] = 1.0f;
        dataB[i] = 0.5f;
    }
    
    a.addFrom(b, 1.0f);
    
    for (size_t i = 0; i < 100; ++i) {
        EXPECT_FLOAT_EQ(a.getSample(0, i), 1.5f);
    }
}

TEST_F(AudioBufferTest, GetPeak) {
    AudioBuffer buffer(1, 100);
    
    float* data = buffer.getWritePointer(0);
    data[50] = 0.8f;
    data[75] = -0.9f;
    
    EXPECT_FLOAT_EQ(buffer.getPeak(0), 0.9f);
    EXPECT_FLOAT_EQ(buffer.getPeak(), 0.9f);
}

TEST_F(AudioBufferTest, GetRMS) {
    AudioBuffer buffer(1, 100);
    
    // Fill with constant value
    float* data = buffer.getWritePointer(0);
    for (size_t i = 0; i < 100; ++i) {
        data[i] = 0.5f;
    }
    
    EXPECT_FLOAT_EQ(buffer.getRMS(0), 0.5f);
}

TEST_F(AudioBufferTest, HasAudio) {
    AudioBuffer buffer(1, 100);
    
    EXPECT_FALSE(buffer.hasAudio());
    
    buffer.setSample(0, 50, 0.1f);
    
    EXPECT_TRUE(buffer.hasAudio());
}

TEST_F(AudioBufferTest, CopyConstruction) {
    AudioBuffer original(2, 100);
    original.setSample(0, 50, 0.5f);
    original.setSample(1, 75, 0.75f);
    
    AudioBuffer copy(original);
    
    EXPECT_EQ(copy.getNumChannels(), 2);
    EXPECT_EQ(copy.getNumSamples(), 100);
    EXPECT_FLOAT_EQ(copy.getSample(0, 50), 0.5f);
    EXPECT_FLOAT_EQ(copy.getSample(1, 75), 0.75f);
}

TEST_F(AudioBufferTest, MoveConstruction) {
    AudioBuffer original(2, 100);
    original.setSample(0, 50, 0.5f);
    
    AudioBuffer moved(std::move(original));
    
    EXPECT_EQ(moved.getNumChannels(), 2);
    EXPECT_EQ(moved.getNumSamples(), 100);
    EXPECT_FLOAT_EQ(moved.getSample(0, 50), 0.5f);
    
    EXPECT_TRUE(original.isEmpty());
}

TEST_F(AudioBufferTest, Resize) {
    AudioBuffer buffer(1, 100);
    buffer.setSample(0, 50, 0.5f);
    
    buffer.resize(2, 200, true);
    
    EXPECT_EQ(buffer.getNumChannels(), 2);
    EXPECT_EQ(buffer.getNumSamples(), 200);
    EXPECT_FLOAT_EQ(buffer.getSample(0, 50), 0.5f);
}



