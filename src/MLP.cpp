
#include "MLP.h"

#include <iostream>
#include <cstdlib>
#include <stdexcept>
#include <random>


Linear::Linear(int inputSize, int outputSize)
    : weights({
        static_cast<std::size_t>(inputSize),
        static_cast<std::size_t>(outputSize)
      }),
      bias({
        static_cast<std::size_t>(outputSize)
      }) {

    if (inputSize <= 0 || outputSize <= 0) {
        throw std::invalid_argument(
            "Linear dimensions must be positive."
        );
    }

    // Initialize weights with small random values
    static std::mt19937 generator(42);

    static std::uniform_real_distribution<double> distribution(
        -0.01, 0.01
    );

    for (std::size_t i = 0; i < weights.shape()[0]; i++) {
        for (std::size_t j = 0; j < weights.shape()[1]; j++) {

            weights.at({i, j}) = distribution(generator);
        }
    }

    // Initialize biases to zero
    for (std::size_t i = 0; i < bias.size(); i++) {
        bias.at({i}) = 0.0;
    }
}



Tensor<double> Linear::forward(
    Tensor<double>& input
) {

    if (input.ndim() != 2) {
        throw std::invalid_argument(
            "Linear input must be 2D."
        );
    }

    if (input.shape()[1] != weights.shape()[0]) {
        throw std::invalid_argument(
            "Linear input dimension does not match weights."
        );
    }

    Tensor<double> output = input.matmul(weights);

    output = output.broadcastAdd(bias);

    return output;
}

void Linear::saveParameters(
    const std::string& prefix,
    std::map<std::string, Tensor<double>>& params
) const {

    params[prefix + ".weight"] = weights;
    params[prefix + ".bias"] = bias;
}


void Linear::loadParameters(
    const std::string& prefix,
    const std::map<std::string, Tensor<double>>& params
) {

    auto weightIt = params.find(prefix + ".weight");
    auto biasIt = params.find(prefix + ".bias");

    if (weightIt == params.end() ||
        biasIt == params.end()) {

        throw std::runtime_error(
            "Missing model parameters: " + prefix
        );
    }

    if (weightIt->second.shape() != weights.shape()) {
        throw std::invalid_argument(
            "Weight shape mismatch: " + prefix
        );
    }

    if (biasIt->second.shape() != bias.shape()) {
        throw std::invalid_argument(
            "Bias shape mismatch: " + prefix
        );
    }

    weights = weightIt->second;
    bias = biasIt->second;
}

void Linear::getWeights() const {

    std::cout << "Weights:\n";

    for (std::size_t i = 0; i < weights.shape()[0]; i++) {
        for (std::size_t j = 0; j < weights.shape()[1]; j++) {

            std::cout << weights.at({i, j}) << " ";
        }

        std::cout << "\n";
    }

    std::cout << "Bias:\n";

    for (std::size_t i = 0; i < bias.size(); i++) {
        std::cout << bias.at({i}) << " ";
    }

    std::cout << "\n";
}


Tensor<double> ReLU::forward(
    Tensor<double>& input
) {

    Tensor<double> output = input;

    std::vector<std::size_t> originalShape =
        output.shape();

    output.flatten();

    for (std::size_t i = 0; i < output.size(); i++) {

        double& value = output.at({i});

        if (value < 0) {
            value = 0;
        }
    }

    output.reshape(originalShape);

    return output;
}


void MLP::addLayer(
    std::unique_ptr<Layer> layer
) {

    if (!layer) {
        throw std::invalid_argument(
            "Cannot add a null layer."
        );
    }

    layers.push_back(std::move(layer));
}




Tensor<double> MLP::forward(
    Tensor<double>& input
) {

    if (layers.empty()) {
        throw std::runtime_error(
            "MLP has no layers."
        );
    }

    Tensor<double> output = input;

    for (std::size_t i = 0; i < layers.size(); i++) {

        output = layers[i]->forward(output);
    }

    return output;
}


void MLP::getWeights() const {

    for (std::size_t i = 0; i < layers.size(); i++) {

        std::cout << "\nLayer " << i << "\n";

        layers[i]->getWeights();
    }
}



std::map<std::string, Tensor<double>>
MLP::getParameters() const {

    std::map<std::string, Tensor<double>> params;

    for (std::size_t i = 0; i < layers.size(); i++) {

        std::string prefix =
            "layer" + std::to_string(i);

        layers[i]->saveParameters(prefix, params);
    }

    return params;
}


void MLP::setParameters(
    const std::map<std::string, Tensor<double>>& params
) {

    std::map<std::string, Tensor<double>> expected =
        getParameters();

    if (params.size() != expected.size()) {
        throw std::invalid_argument(
            "Model parameter count mismatch."
        );
    }

    for (const auto& item : expected) {

        if (params.find(item.first) == params.end()) {
            throw std::runtime_error(
                "Missing parameter: " + item.first
            );
        }
    }

    for (std::size_t i = 0; i < layers.size(); i++) {

        std::string prefix =
            "layer" + std::to_string(i);

        layers[i]->loadParameters(prefix, params);
    }
}
