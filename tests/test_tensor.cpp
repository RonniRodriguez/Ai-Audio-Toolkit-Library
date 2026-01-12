/**
 * @file test_tensor.cpp
 * @brief Tensor utilities unit tests
 */

#include <gtest/gtest.h>
#include <AudioAI/ai/TensorUtils.h>
#include <cmath>

using namespace AudioAI;

class TensorTest : public ::testing::Test {
protected:
    static constexpr float TOLERANCE = 1e-5f;
};

TEST_F(TensorTest, DefaultConstruction) {
    Tensor<float> tensor;
    EXPECT_TRUE(tensor.empty());
    EXPECT_EQ(tensor.size(), 0);
    EXPECT_EQ(tensor.ndim(), 0);
}

TEST_F(TensorTest, ShapeConstruction) {
    Tensor<float> tensor({2, 3, 4});
    
    EXPECT_FALSE(tensor.empty());
    EXPECT_EQ(tensor.ndim(), 3);
    EXPECT_EQ(tensor.dim(0), 2);
    EXPECT_EQ(tensor.dim(1), 3);
    EXPECT_EQ(tensor.dim(2), 4);
    EXPECT_EQ(tensor.size(), 24);
}

TEST_F(TensorTest, InitializerListConstruction) {
    Tensor<float> tensor({1.0f, 2.0f, 3.0f, 4.0f});
    
    EXPECT_EQ(tensor.ndim(), 1);
    EXPECT_EQ(tensor.size(), 4);
    EXPECT_FLOAT_EQ(tensor[0], 1.0f);
    EXPECT_FLOAT_EQ(tensor[3], 4.0f);
}

TEST_F(TensorTest, DataConstruction) {
    std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    Tensor<float> tensor({2, 3}, data.data());
    
    EXPECT_EQ(tensor.size(), 6);
    EXPECT_FLOAT_EQ(tensor[0], 1.0f);
    EXPECT_FLOAT_EQ(tensor[5], 6.0f);
}

TEST_F(TensorTest, Fill) {
    Tensor<float> tensor({10});
    tensor.fill(5.0f);
    
    for (size_t i = 0; i < tensor.size(); ++i) {
        EXPECT_FLOAT_EQ(tensor[i], 5.0f);
    }
}

TEST_F(TensorTest, Zero) {
    Tensor<float> tensor({10});
    tensor.fill(5.0f);
    tensor.zero();
    
    for (size_t i = 0; i < tensor.size(); ++i) {
        EXPECT_FLOAT_EQ(tensor[i], 0.0f);
    }
}

TEST_F(TensorTest, Reshape) {
    Tensor<float> tensor({2, 3});
    tensor.reshape({3, 2});
    
    EXPECT_EQ(tensor.dim(0), 3);
    EXPECT_EQ(tensor.dim(1), 2);
    EXPECT_EQ(tensor.size(), 6);
}

TEST_F(TensorTest, ReshapeInvalidSize) {
    Tensor<float> tensor({2, 3});
    
    EXPECT_THROW(tensor.reshape({4, 2}), std::invalid_argument);
}

TEST_F(TensorTest, Flatten) {
    Tensor<float> tensor({2, 3, 4});
    tensor.flatten();
    
    EXPECT_EQ(tensor.ndim(), 1);
    EXPECT_EQ(tensor.dim(0), 24);
}

TEST_F(TensorTest, Squeeze) {
    Tensor<float> tensor({1, 3, 1, 4});
    tensor.squeeze();
    
    EXPECT_EQ(tensor.ndim(), 2);
    EXPECT_EQ(tensor.dim(0), 3);
    EXPECT_EQ(tensor.dim(1), 4);
}

TEST_F(TensorTest, Unsqueeze) {
    Tensor<float> tensor({3, 4});
    tensor.unsqueeze(0);
    
    EXPECT_EQ(tensor.ndim(), 3);
    EXPECT_EQ(tensor.dim(0), 1);
    EXPECT_EQ(tensor.dim(1), 3);
    EXPECT_EQ(tensor.dim(2), 4);
}

TEST_F(TensorTest, TwoDimensionalAccess) {
    Tensor<float> tensor({2, 3});
    
    tensor(0, 0) = 1.0f;
    tensor(0, 1) = 2.0f;
    tensor(1, 2) = 6.0f;
    
    EXPECT_FLOAT_EQ(tensor(0, 0), 1.0f);
    EXPECT_FLOAT_EQ(tensor(0, 1), 2.0f);
    EXPECT_FLOAT_EQ(tensor(1, 2), 6.0f);
}

TEST_F(TensorTest, ThreeDimensionalAccess) {
    Tensor<float> tensor({2, 3, 4});
    
    tensor(0, 0, 0) = 1.0f;
    tensor(1, 2, 3) = 24.0f;
    
    EXPECT_FLOAT_EQ(tensor(0, 0, 0), 1.0f);
    EXPECT_FLOAT_EQ(tensor(1, 2, 3), 24.0f);
}

TEST_F(TensorTest, MinMax) {
    Tensor<float> tensor({1.0f, -5.0f, 3.0f, 10.0f, -2.0f});
    
    EXPECT_FLOAT_EQ(tensor.min(), -5.0f);
    EXPECT_FLOAT_EQ(tensor.max(), 10.0f);
}

TEST_F(TensorTest, SumMean) {
    Tensor<float> tensor({1.0f, 2.0f, 3.0f, 4.0f});
    
    EXPECT_FLOAT_EQ(tensor.sum(), 10.0f);
    EXPECT_FLOAT_EQ(tensor.mean(), 2.5f);
}

TEST_F(TensorTest, Clone) {
    Tensor<float> original({1.0f, 2.0f, 3.0f});
    Tensor<float> clone = original.clone();
    
    // Modify original
    original[0] = 100.0f;
    
    // Clone should be unchanged
    EXPECT_FLOAT_EQ(clone[0], 1.0f);
}

TEST_F(TensorTest, Apply) {
    Tensor<float> tensor({1.0f, 2.0f, 3.0f, 4.0f});
    tensor.apply([](float x) { return x * 2.0f; });
    
    EXPECT_FLOAT_EQ(tensor[0], 2.0f);
    EXPECT_FLOAT_EQ(tensor[1], 4.0f);
    EXPECT_FLOAT_EQ(tensor[2], 6.0f);
    EXPECT_FLOAT_EQ(tensor[3], 8.0f);
}

TEST_F(TensorTest, CopyFromTo) {
    float source[] = {1.0f, 2.0f, 3.0f};
    float dest[3];
    
    Tensor<float> tensor({3});
    tensor.copyFrom(source);
    tensor.copyTo(dest);
    
    EXPECT_FLOAT_EQ(dest[0], 1.0f);
    EXPECT_FLOAT_EQ(dest[1], 2.0f);
    EXPECT_FLOAT_EQ(dest[2], 3.0f);
}



