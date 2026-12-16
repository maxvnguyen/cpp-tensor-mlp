
#include "MLP.h"
#include "ModelIO.h"

#include <iostream>
#include <cmath>
#include <stdexcept>
#include <cstdio>
#include <map>
#include <vector>
#include <memory>
#include <string>

void check(bool condition, const std::string& message) {

    if (!condition) {
        throw std::runtime_error("FAILED: " + message);
    }

    std::cout << "[PASSED] " << message << "\n";
}

bool approximatelyEqual(
    double a,
    double b,
    double tolerance = 1e-9
) {
    return std::abs(a - b) < tolerance;
}


// Tensor Tests
void testTensor() {

    std::cout << "\n--- Tensor Tests ---\n";

    bool caught = false;

    Tensor<double> A(
        {2, 2},
        {1, 2, 3, 4}
    );

    Tensor<double> B(
        {2, 2},
        {5, 6, 7, 8}
    );

    check(A.size() == 4, "Tensor size");
    check(A.ndim() == 2, "Tensor dimensions");
    check(A.at({1, 1}) == 4, "Tensor indexing");

    // Addition
    Tensor<double> C = A + B;

    check(
        C.at({0, 0}) == 6 &&
        C.at({1, 1}) == 12,
        "Element-wise addition"
    );

    // Subtraction
    Tensor<double> subtraction = A - B;

    check(
        subtraction.at({0, 0}) == -4 &&
        subtraction.at({1, 1}) == -4,
        "Element-wise subtraction"
    );

    // Element-wise multiplication
    Tensor<double> multiplication = A * B;

    check(
        multiplication.at({0, 0}) == 5 &&
        multiplication.at({1, 1}) == 32,
        "Element-wise multiplication"
    );

    // Sum
    check(A.sum() == 10, "Tensor sum");

    // Mean
    check(
        approximatelyEqual(A.mean(), 2.5),
        "Tensor mean"
    );

    // Flatten
    Tensor<double> flattened = A;
    flattened.flatten();

    check(
        flattened.shape() == std::vector<std::size_t>{4},
        "Tensor flatten"
    );

    // Valid reshape
    flattened.reshape({2, 2});

    check(
        flattened.shape() == std::vector<std::size_t>{2, 2},
        "Valid tensor reshape"
    );

    // Matrix multiplication
    Tensor<double> D(
        {2, 2},
        {1, 2, 3, 4}
    );

    Tensor<double> E(
        {2, 2},
        {5, 6, 7, 8}
    );

    Tensor<double> F = D.matmul(E);

    check(
        F.at({0, 0}) == 19 &&
        F.at({0, 1}) == 22 &&
        F.at({1, 0}) == 43 &&
        F.at({1, 1}) == 50,
        "Matrix multiplication"
    );

    // Broadcasting
    Tensor<double> matrix(
        {2, 3},
        {1, 2, 3, 4, 5, 6}
    );

    Tensor<double> bias(
        {3},
        {10, 20, 30}
    );

    Tensor<double> result = matrix.broadcastAdd(bias);

    check(
        result.at({0, 0}) == 11 &&
        result.at({0, 1}) == 22 &&
        result.at({0, 2}) == 33 &&
        result.at({1, 0}) == 14 &&
        result.at({1, 1}) == 25 &&
        result.at({1, 2}) == 36,
        "Broadcasting addition"
    );

    // Invalid indexing
    caught = false;

    try {
        A.at({5, 5});
    }
    catch (const std::out_of_range&) {
        caught = true;
    }

    check(caught, "Invalid tensor indexing");

    // Invalid matrix multiplication
    caught = false;

    try {
        Tensor<double> invalid({3, 2});
        D.matmul(invalid);
    }
    catch (const std::invalid_argument&) {
        caught = true;
    }

    check(caught, "Invalid matrix multiplication");

    // Invalid broadcasting
    caught = false;

    try {
        Tensor<double> invalidBias({2});
        matrix.broadcastAdd(invalidBias);
    }
    catch (const std::invalid_argument&) {
        caught = true;
    }

    check(caught, "Invalid broadcasting");

    // Invalid reshape
    caught = false;

    try {
        A.reshape({3, 3});
    }
    catch (const std::invalid_argument&) {
        caught = true;
    }

    check(caught, "Invalid reshape");
}


// ReLU Tests
void testReLU() {

    std::cout << "\n--- ReLU Tests ---\n";

    ReLU relu;

    Tensor<double> input(
        {2, 3},
        {-1, 2, -3, 4, -5, 6}
    );

    Tensor<double> output = relu.forward(input);

    check(
        output.at({0, 0}) == 0 &&
        output.at({0, 1}) == 2 &&
        output.at({0, 2}) == 0 &&
        output.at({1, 0}) == 4 &&
        output.at({1, 1}) == 0 &&
        output.at({1, 2}) == 6,
        "ReLU calculation"
    );

    check(
        output.shape() == std::vector<std::size_t>{2, 3},
        "ReLU preserves original shape"
    );
}


// Linear Tests
void testLinear() {

    std::cout << "\n--- Linear Tests ---\n";

    Linear linear(4, 3);

    Tensor<double> input(
        {2, 4},
        {
            1, 2, 3, 4,
            5, 6, 7, 8
        }
    );

    Tensor<double> output = linear.forward(input);

    check(
        output.shape() == std::vector<std::size_t>{2, 3},
        "Linear output shape"
    );
}


// MLP Tests
void testMLP() {

    std::cout << "\n--- MLP Tests ---\n";

    MLP mlp;

    mlp.addLayer(std::make_unique<Linear>(4, 3));
    mlp.addLayer(std::make_unique<ReLU>());
    mlp.addLayer(std::make_unique<Linear>(3, 2));

    Tensor<double> input(
        {2, 4},
        {
            1, 2, 3, 4,
            5, 6, 7, 8
        }
    );

    Tensor<double> output = mlp.forward(input);

    check(
        output.shape() == std::vector<std::size_t>{2, 2},
        "MLP output shape"
    );

    // Empty MLP
    MLP emptyMLP;

    bool caught = false;

    try {
        emptyMLP.forward(input);
    }
    catch (const std::runtime_error&) {
        caught = true;
    }

    check(caught, "Empty MLP error");
}


// Model I/O Tests
void testModelIO() {

    std::cout << "\n--- Model I/O Tests ---\n";

    MLP original;

    original.addLayer(std::make_unique<Linear>(4, 3));
    original.addLayer(std::make_unique<ReLU>());
    original.addLayer(std::make_unique<Linear>(3, 2));

    Tensor<double> input(
        {2, 4},
        {
            1, 2, 3, 4,
            5, 6, 7, 8
        }
    );

    Tensor<double> originalOutput = original.forward(input);

    // Save model
    saveModel(original, "test_model.txt");

    // Create the same architecture
    MLP loaded;

    loaded.addLayer(std::make_unique<Linear>(4, 3));
    loaded.addLayer(std::make_unique<ReLU>());
    loaded.addLayer(std::make_unique<Linear>(3, 2));

    // Load model
    loadModel(loaded, "test_model.txt");

    Tensor<double> loadedOutput = loaded.forward(input);

    // Compare original and loaded outputs
    bool same = true;

    for (std::size_t i = 0; i < originalOutput.size(); i++) {

        if (!approximatelyEqual(
            originalOutput.flatAt(i),
            loadedOutput.flatAt(i)
        )) {
            same = false;
            break;
        }
    }

    check(same, "Model save and load consistency");

    // Missing file
    bool caught = false;

    try {
        loadModel(loaded, "missing_model.txt");
    }
    catch (const std::runtime_error&) {
        caught = true;
    }

    check(caught, "Missing model file error");

    // Incompatible parameter shapes
    caught = false;

    try {
        std::map<std::string, Tensor<double>> badParams =
            original.getParameters();

        badParams["layer0.weight"] = Tensor<double>({2, 2});

        original.setParameters(badParams);
    }
    catch (const std::invalid_argument&) {
        caught = true;
    }

    check(caught, "Incompatible model parameter shapes");

    std::remove("test_model.txt");
}


// Main
int main() {

    try {

        testTensor();
        testReLU();
        testLinear();
        testMLP();
        testModelIO();

        std::cout << "\nALL TESTS COMPLETED\n";
    }
    catch (const std::exception& e) {

        std::cerr << "\nTEST ERROR: "
                  << e.what() << "\n";

        return 1;
    }

    return 0;
}
