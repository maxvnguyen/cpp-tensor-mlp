
#include "ModelIO.h"

#include <fstream>
#include <stdexcept>
#include <iomanip>


void saveModel(
    const MLP& model,
    const std::string& filename
) {

    std::ofstream file(filename);

    if (!file.is_open()) {
        throw std::runtime_error(
            "Could not open file for saving."
        );
    }

    std::map<std::string, Tensor<double>> params =
        model.getParameters();

    file << params.size() << "\n";

    file << std::setprecision(17);

    for (const auto& item : params) {

        file << item.first << "\n";

        const Tensor<double>& tensor = item.second;

        file << tensor.ndim() << "\n";

        for (std::size_t dim : tensor.shape()) {
            file << dim << " ";
        }

        file << "\n";

        file << tensor.size() << "\n";

        for (std::size_t i = 0; i < tensor.size(); i++) {
            file << tensor.flatAt(i) << " ";
        }

        file << "\n";
    }

    if (!file.good()) {
        throw std::runtime_error(
            "Error occurred while saving model."
        );
    }
}




void loadModel(
    MLP& model,
    const std::string& filename
) {

    std::ifstream file(filename);

    if (!file.is_open()) {
        throw std::runtime_error(
            "Could not open model file."
        );
    }

    std::size_t parameterCount;

    if (!(file >> parameterCount)) {
        throw std::runtime_error(
            "Invalid model file."
        );
    }

    std::map<std::string, Tensor<double>> params;

    for (std::size_t p = 0; p < parameterCount; p++) {

        std::string name;

        if (!(file >> name)) {
            throw std::runtime_error(
                "Missing parameter name."
            );
        }

        std::size_t ndim;

        if (!(file >> ndim)) {
            throw std::runtime_error(
                "Invalid tensor dimensions."
            );
        }

        std::vector<std::size_t> shape(ndim);

        for (std::size_t i = 0; i < ndim; i++) {

            if (!(file >> shape[i])) {
                throw std::runtime_error(
                    "Invalid tensor shape."
                );
            }
        }

        Tensor<double> tensor(shape);

        std::size_t dataSize;

        if (!(file >> dataSize) ||
            dataSize != tensor.size()) {

            throw std::runtime_error(
                "Invalid tensor data size."
            );
        }

        for (std::size_t i = 0; i < dataSize; i++) {

            if (!(file >> tensor.flatAt(i))) {
                throw std::runtime_error(
                    "Missing tensor values."
                );
            }
        }

        if (!params.emplace(name, tensor).second) {
            throw std::runtime_error(
                "Duplicate parameter name."
            );
        }
    }


    model.setParameters(params);
}
