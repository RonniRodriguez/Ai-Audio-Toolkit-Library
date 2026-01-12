/**
 * @file TensorUtils.h
 * @brief Tensor manipulation utilities
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#ifndef AUDIOAI_TENSORUTILS_H
#define AUDIOAI_TENSORUTILS_H

#include "AudioAI/Common.h"
#include <vector>
#include <memory>

namespace AudioAI {

class AUDIOAI_API TensorUtils {
public:
    static std::vector<float> createTensor(const std::vector<int64_t>& shape, float value = 0.0f);
    static size_t tensorSize(const std::vector<int64_t>& shape);
    
    static void reshape(const float* input, const std::vector<int64_t>& inputShape,
                       float* output, const std::vector<int64_t>& outputShape);
    
    static void transpose(const float* input, const std::vector<int64_t>& shape,
                         float* output, const std::vector<size_t>& axes);
    
    static void squeeze(const float* input, const std::vector<int64_t>& inputShape,
                       float* output, std::vector<int64_t>& outputShape, int axis = -1);
    
    static void unsqueeze(const float* input, const std::vector<int64_t>& inputShape,
                         float* output, std::vector<int64_t>& outputShape, int axis);
    
    static void concat(const std::vector<const float*>& inputs,
                      const std::vector<std::vector<int64_t>>& shapes,
                      float* output, std::vector<int64_t>& outputShape, int axis);
    
    static void slice(const float* input, const std::vector<int64_t>& shape,
                     float* output, const std::vector<int64_t>& start,
                     const std::vector<int64_t>& end);
    
    static void pad(const float* input, const std::vector<int64_t>& inputShape,
                   float* output, std::vector<int64_t>& outputShape,
                   const std::vector<int64_t>& padding, float value = 0.0f);
    
    static void normalize(float* data, size_t size, float mean = 0.0f, float std = 1.0f);
    static void softmax(float* data, size_t size);
};

} // namespace AudioAI

#endif // AUDIOAI_TENSORUTILS_H
