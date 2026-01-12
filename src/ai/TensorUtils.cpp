/**
 * @file TensorUtils.cpp
 * @brief Tensor utilities implementation
 * @copyright Copyright (c) 2025 AudioAIToolkit Contributors
 */

#include "AudioAI/ai/TensorUtils.h"
#include <cmath>
#include <algorithm>
#include <numeric>

namespace AudioAI {
namespace TensorOps {

template<typename T>
Tensor<T> concatenate(const std::vector<Tensor<T>>& tensors, size_t dim) {
    if (tensors.empty()) return Tensor<T>();
    
    // Calculate output shape
    auto shape = tensors[0].shape();
    int64_t totalDim = 0;
    for (const auto& t : tensors) {
        totalDim += t.dim(dim);
    }
    shape[dim] = totalDim;
    
    Tensor<T> result(shape);
    
    // Copy data
    size_t offset = 0;
    for (const auto& t : tensors) {
        std::copy(t.data(), t.data() + t.size(), result.data() + offset);
        offset += t.size();
    }
    
    return result;
}

template<typename T>
Tensor<T> stack(const std::vector<Tensor<T>>& tensors, size_t dim) {
    if (tensors.empty()) return Tensor<T>();
    
    auto shape = tensors[0].shape();
    shape.insert(shape.begin() + dim, static_cast<int64_t>(tensors.size()));
    
    Tensor<T> result(shape);
    
    size_t elementSize = tensors[0].size();
    for (size_t i = 0; i < tensors.size(); ++i) {
        std::copy(tensors[i].data(), tensors[i].data() + elementSize,
                  result.data() + i * elementSize);
    }
    
    return result;
}

template<typename T>
Tensor<T> transpose(const Tensor<T>& tensor) {
    if (tensor.ndim() != 2) {
        return tensor.clone();
    }
    
    int64_t rows = tensor.dim(0);
    int64_t cols = tensor.dim(1);
    
    Tensor<T> result({cols, rows});
    
    for (int64_t i = 0; i < rows; ++i) {
        for (int64_t j = 0; j < cols; ++j) {
            result(j, i) = tensor(i, j);
        }
    }
    
    return result;
}

template<typename T>
Tensor<T> add(const Tensor<T>& a, const Tensor<T>& b) {
    Tensor<T> result = a.clone();
    for (size_t i = 0; i < result.size(); ++i) {
        result[i] += b[i];
    }
    return result;
}

template<typename T>
Tensor<T> multiply(const Tensor<T>& a, const Tensor<T>& b) {
    Tensor<T> result = a.clone();
    for (size_t i = 0; i < result.size(); ++i) {
        result[i] *= b[i];
    }
    return result;
}

template<typename T>
Tensor<T> matmul(const Tensor<T>& a, const Tensor<T>& b) {
    // Simple 2D matrix multiplication
    if (a.ndim() != 2 || b.ndim() != 2) {
        return Tensor<T>();
    }
    
    int64_t M = a.dim(0);
    int64_t K = a.dim(1);
    int64_t N = b.dim(1);
    
    if (K != b.dim(0)) {
        return Tensor<T>();  // Incompatible shapes
    }
    
    Tensor<T> result({M, N});
    result.fill(T(0));
    
    for (int64_t i = 0; i < M; ++i) {
        for (int64_t j = 0; j < N; ++j) {
            T sum = T(0);
            for (int64_t k = 0; k < K; ++k) {
                sum += a(i, k) * b(k, j);
            }
            result(i, j) = sum;
        }
    }
    
    return result;
}

template<typename T>
Tensor<T> softmax(const Tensor<T>& tensor, size_t dim) {
    Tensor<T> result = tensor.clone();
    
    // Simple implementation for 1D case
    if (tensor.ndim() == 1 || dim == 0) {
        T maxVal = result.max();
        T sum = T(0);
        
        for (size_t i = 0; i < result.size(); ++i) {
            result[i] = std::exp(result[i] - maxVal);
            sum += result[i];
        }
        
        for (size_t i = 0; i < result.size(); ++i) {
            result[i] /= sum;
        }
    }
    
    return result;
}

template<typename T>
Tensor<T> relu(const Tensor<T>& tensor) {
    Tensor<T> result = tensor.clone();
    for (size_t i = 0; i < result.size(); ++i) {
        result[i] = std::max(T(0), result[i]);
    }
    return result;
}

template<typename T>
Tensor<T> sigmoid(const Tensor<T>& tensor) {
    Tensor<T> result = tensor.clone();
    for (size_t i = 0; i < result.size(); ++i) {
        result[i] = T(1) / (T(1) + std::exp(-result[i]));
    }
    return result;
}

template<typename T>
std::vector<int64_t> argmax(const Tensor<T>& tensor, size_t /*dim*/) {
    // Simple 1D argmax
    if (tensor.empty()) return {};
    
    int64_t maxIdx = 0;
    T maxVal = tensor[0];
    
    for (size_t i = 1; i < tensor.size(); ++i) {
        if (tensor[i] > maxVal) {
            maxVal = tensor[i];
            maxIdx = static_cast<int64_t>(i);
        }
    }
    
    return {maxIdx};
}

// Explicit template instantiations
template Tensor<float> concatenate(const std::vector<Tensor<float>>&, size_t);
template Tensor<float> stack(const std::vector<Tensor<float>>&, size_t);
template Tensor<float> transpose(const Tensor<float>&);
template Tensor<float> add(const Tensor<float>&, const Tensor<float>&);
template Tensor<float> multiply(const Tensor<float>&, const Tensor<float>&);
template Tensor<float> matmul(const Tensor<float>&, const Tensor<float>&);
template Tensor<float> softmax(const Tensor<float>&, size_t);
template Tensor<float> relu(const Tensor<float>&);
template Tensor<float> sigmoid(const Tensor<float>&);
template std::vector<int64_t> argmax(const Tensor<float>&, size_t);

} // namespace TensorOps
} // namespace AudioAI



