
#pragma once

#include <memory>
#include <vector>
#include <map>
#include <string>

#include "Tensor.hpp"

class Layer {
public:

    // Pure virtual function
    virtual Tensor<double> forward(
        Tensor<double>& input
    ) = 0;

    virtual void saveParameters(
        const std::string& prefix,
        std::map<std::string, Tensor<double>>& params
    ) const {}

    virtual void loadParameters(
        const std::string& prefix,
        const std::map<std::string, Tensor<double>>& params
    ) {}

    virtual ~Layer() = default;

    virtual void getWeights() const {}
};


class Linear : public Layer {

private:
    Tensor<double> weights;
    Tensor<double> bias;

public:

    Linear(int inputSize, int outputSize);

    Tensor<double> forward(
        Tensor<double>& input
    ) override;

    void getWeights() const override;

    void saveParameters(
        const std::string& prefix,
        std::map<std::string, Tensor<double>>& params
    ) const override;

    void loadParameters(
        const std::string& prefix,
        const std::map<std::string, Tensor<double>>& params
    ) override;

    ~Linear() override = default;
};


class ReLU : public Layer {

public:

    Tensor<double> forward(
        Tensor<double>& input
    ) override;

    ~ReLU() override = default;
};


class MLP {

private:

    std::vector<std::unique_ptr<Layer>> layers;

public:

    void addLayer(std::unique_ptr<Layer> layer);

    Tensor<double> forward(Tensor<double>& input);

    void getWeights() const;

    std::map<std::string, Tensor<double>>
    getParameters() const;

    void setParameters(
        const std::map<std::string, Tensor<double>>& params
    );

};
