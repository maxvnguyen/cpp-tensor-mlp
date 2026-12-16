
#pragma once

#include <iostream>
#include <vector>
#include <stdexcept>
#include <limits>
#include <cstddef>

template <typename T>
class Tensor {
private:
    std::vector<std::size_t> shape_;
    std::vector<T> data_;

    static std::size_t calculateSize(
        const std::vector<std::size_t>& shape
    ) {
        if (shape.empty()) {
            return 0;
        }

        std::size_t total = 1;

        for (std::size_t dim : shape) {
            if (dim != 0 &&
                total > std::numeric_limits<std::size_t>::max() / dim) {
                throw std::overflow_error("Tensor size overflow.");
            }

            total *= dim;
        }

        return total;
    }

public:

    // Default constructor
    Tensor() = default;

    // Shape constructor
    Tensor(const std::vector<std::size_t>& shape) {
        shape_ = shape;
        data_.resize(calculateSize(shape), T{});
    }

    // Constructor with initial values
    Tensor(
        const std::vector<std::size_t>& shape,
        const std::vector<T>& values
    ) {
        std::size_t total = calculateSize(shape);

        if (total != values.size()) {
            throw std::invalid_argument(
                "Shape and data size do not match."
            );
        }

        shape_ = shape;
        data_ = values;
    }

    std::size_t ndim() const {
        return shape_.size();
    }

    std::size_t size() const {
        return data_.size();
    }

    const std::vector<std::size_t>& shape() const {
        return shape_;
    }

    // Convert multidimensional indices into a linear index
    std::size_t linearIndex(
        const std::vector<std::size_t>& indices
    ) const {

        if (indices.size() != shape_.size()) {
            throw std::out_of_range("Invalid number of indices.");
        }

        std::size_t index = 0;

        for (std::size_t i = 0; i < indices.size(); i++) {

            if (indices[i] >= shape_[i]) {
                throw std::out_of_range("Index out of range.");
            }

            index = index * shape_[i] + indices[i];
        }

        return index;
    }

    T& at(const std::vector<std::size_t>& indices) {
        return data_.at(linearIndex(indices));
    }

    const T& at(
        const std::vector<std::size_t>& indices
    ) const {
        return data_.at(linearIndex(indices));
    }

    // Reshape
    void reshape(
        const std::vector<std::size_t>& newShape
    ) {
        if (calculateSize(newShape) != data_.size()) {
            throw std::invalid_argument("Invalid reshape.");
        }

        shape_ = newShape;
    }

    // Flatten into a 1D tensor
    void flatten() {
        shape_ = {data_.size()};
    }

    // Element-wise addition
    Tensor<T> operator+(const Tensor<T>& other) const {

        if (shape_ != other.shape_) {
            throw std::invalid_argument(
                "Tensors must have identical shapes."
            );
        }

        Tensor<T> result(shape_);

        for (std::size_t i = 0; i < size(); i++) {
            result.data_[i] = data_[i] + other.data_[i];
        }

        return result;
    }

    // Element-wise subtraction
    Tensor<T> operator-(const Tensor<T>& other) const {

        if (shape_ != other.shape_) {
            throw std::invalid_argument(
                "Tensors must have identical shapes."
            );
        }

        Tensor<T> result(shape_);

        for (std::size_t i = 0; i < size(); i++) {
            result.data_[i] = data_[i] - other.data_[i];
        }

        return result;
    }

    // Element-wise multiplication
    Tensor<T> operator*(const Tensor<T>& other) const {

        if (shape_ != other.shape_) {
            throw std::invalid_argument(
                "Tensors must have identical shapes."
            );
        }

        Tensor<T> result(shape_);

        for (std::size_t i = 0; i < size(); i++) {
            result.data_[i] = data_[i] * other.data_[i];
        }

        return result;
    }

    // Matrix multiplication
    Tensor<T> matmul(const Tensor<T>& other) const {

        if (ndim() != 2 || other.ndim() != 2) {
            throw std::invalid_argument(
                "Matrix multiplication requires 2D tensors."
            );
        }

        std::size_t M = shape_[0];
        std::size_t N = shape_[1];
        std::size_t K = other.shape_[1];

        if (N != other.shape_[0]) {
            throw std::invalid_argument(
                "Incompatible matrix dimensions."
            );
        }

        Tensor<T> result({M, K});

        for (std::size_t i = 0; i < M; i++) {
            for (std::size_t j = 0; j < K; j++) {

                T sum = T{};

                for (std::size_t k = 0; k < N; k++) {
                    sum += at({i, k}) * other.at({k, j});
                }

                result.at({i, j}) = sum;
            }
        }

        return result;
    }

    // Broadcasting addition: [B,D] + [D]
    Tensor<T> broadcastAdd(const Tensor<T>& other) const {

        if (ndim() != 2 || other.ndim() != 1) {
            throw std::invalid_argument(
                "Broadcasting requires a 2D and 1D tensor."
            );
        }

        std::size_t B = shape_[0];
        std::size_t D = shape_[1];

        if (D != other.shape_[0]) {
            throw std::invalid_argument(
                "Incompatible broadcasting dimensions."
            );
        }

        Tensor<T> result(shape_);

        for (std::size_t i = 0; i < B; i++) {
            for (std::size_t j = 0; j < D; j++) {

                result.at({i, j}) =
                    at({i, j}) + other.at({j});
            }
        }

        return result;
    }

    // Sum
    T sum() const {

        T result = T{};

        for (std::size_t i = 0; i < size(); i++) {
            result += data_[i];
        }

        return result;
    }

    // Mean
    double mean() const {

        if (data_.empty()) {
            throw std::runtime_error(
                "Cannot calculate mean of empty tensor."
            );
        }

        return static_cast<double>(sum()) /
               static_cast<double>(size());
    }

    T& flatAt(std::size_t index) {

    if (index >= data_.size()) {
        throw std::out_of_range("Flat index out of range.");
    }

    return data_[index];
}

const T& flatAt(std::size_t index) const {

    if (index >= data_.size()) {
        throw std::out_of_range("Flat index out of range.");
    }

    return data_[index];
}

    // Print information
    void printInfo() const {

        std::cout << "Shape: (";

        for (std::size_t i = 0; i < ndim(); i++) {
            std::cout << shape_[i];

            if (i + 1 < ndim()) {
                std::cout << ", ";
            }
        }

        std::cout << ")\n";
        std::cout << "Dimensions: " << ndim() << "\n";
        std::cout << "Elements: " << size() << "\n";
    }
};
