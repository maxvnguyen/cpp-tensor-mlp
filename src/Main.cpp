
#include "MLP.h"
#include "ModelIO.h"

#include <iostream>
#include <vector>
#include <random>
#include <stdexcept>
#include <algorithm>
#include <cmath>


Tensor<double> generateImages(std::size_t N) {

    Tensor<double> images({N, 3, 32, 32});

    static std::mt19937 generator(123);

    static std::uniform_real_distribution<double> distribution(
        0.0, 1.0
    );

    for (std::size_t i = 0; i < images.size(); i++) {

        // Access the flattened storage through 4D indices
        std::size_t n = i / (3 * 32 * 32); //number of image
        std::size_t remainder = i % (3 * 32 * 32); 

        std::size_t c = remainder / (32 * 32); //color channel
        remainder %= (32 * 32);  //modding by 1024

        std::size_t h = remainder / 32; //height
        std::size_t w = remainder % 32;  //width
//RGB
        images.at({n, c, h, w}) = distribution(generator);
    }

    return images;
}



std::vector<int> generateLabels(std::size_t N) {

    std::vector<int> labels(N);

    static std::mt19937 generator(456);

    static std::uniform_int_distribution<int> distribution(
        0, 4
    );

    for (std::size_t i = 0; i < N; i++) {
        labels[i] = distribution(generator);
    }

    return labels;
}




Tensor<double> flattenBatch(
    const Tensor<double>& images,
    std::size_t start,
    std::size_t batchSize
) {

    Tensor<double> batch({
        batchSize,
        3072
    });

    for (std::size_t i = 0; i < batchSize; i++) {

        for (std::size_t j = 0; j < 3; j++) {

            for (std::size_t h = 0; h < 32; h++) {

                for (std::size_t w = 0; w < 32; w++) {

                    std::size_t feature =
                        j * 1024 + h * 32 + w;

                    batch.at({i, feature}) =
                        images.at({start + i, j, h, w});
                }
            }
        }
    }

    return batch;
}


int argmax(
    const Tensor<double>& output,
    std::size_t row
) {

    if (output.ndim() != 2 ||
        row >= output.shape()[0] ||
        output.shape()[1] == 0) {
        throw std::invalid_argument("Invalid argmax input.");
    }

    std::size_t bestClass = 0;

    for (std::size_t j = 1;
         j < output.shape()[1]; j++) {

        if (output.at({row, j}) >
            output.at({row, bestClass})) {

            bestClass = j;
        }
    }

    return static_cast<int>(bestClass);
}


int main() {

    try {

        std::size_t N = 100;
        std::size_t B = 16;

        if (N == 0 || B == 0 || B > N) {
            throw std::invalid_argument(
                "Invalid number of images or batch size."
            );
        }

        // Generate data
        Tensor<double> images = generateImages(N);

        std::vector<int> labels = generateLabels(N);

        std::cout << "Generated " << N << " images.\n";

        // Construct MLP
        MLP mlp;

        mlp.addLayer(
            std::make_unique<Linear>(3072, 128)
        );

        mlp.addLayer(
            std::make_unique<ReLU>()
        );

        mlp.addLayer(
            std::make_unique<Linear>(128, 5)
        );

        // Batch inference
        std::size_t correct = 0;

        for (std::size_t start = 0;
             start < N;
             start += B) {

            std::size_t currentBatch =
                std::min(B, N - start);

            // Flatten batch
            Tensor<double> batch =
                flattenBatch(images, start, currentBatch);

            // Forward propagation
            Tensor<double> scores = mlp.forward(batch);

            // Check output shape
            if (scores.shape() !=
                std::vector<std::size_t>{currentBatch, 5}) {

                throw std::runtime_error(
                    "Unexpected output shape."
                );
            }

            // Predictions
            for (std::size_t i = 0; i < currentBatch; i++) {

                int prediction = argmax(scores, i);

                if (prediction == labels[start + i]) {
                    correct++;
                }
            }

            std::cout << "Processed images: "
                      << start + currentBatch
                      << "/" << N << "\n";
        }

        // Calculate accuracy
        double accuracy =
            static_cast<double>(correct) / N * 100.0;

        std::cout << "\nCorrect predictions: "
                  << correct << "/" << N << "\n";

        std::cout << "Accuracy: "
                  << accuracy << "%\n";

        // Save model
        saveModel(mlp, "model.txt");

        std::cout << "\nModel saved successfully.\n";

        // Create another MLP with the SAME architecture
        MLP loadedModel;

        loadedModel.addLayer(
            std::make_unique<Linear>(3072, 128)
        );

        loadedModel.addLayer(
            std::make_unique<ReLU>()
        );

        loadedModel.addLayer(
            std::make_unique<Linear>(128, 5)
        );

        // Load parameters
        loadModel(loadedModel, "model.txt");

        std::cout << "Model loaded successfully.\n";

        // Verify that loaded model gives same output

Tensor<double> testBatch =
    flattenBatch(images, 0, 1);

Tensor<double> originalOutput =
    mlp.forward(testBatch);

Tensor<double> loadedOutput =
    loadedModel.forward(testBatch);

bool same = true;

for (std::size_t i = 0; i < originalOutput.size(); i++) {

    if (std::abs(
        originalOutput.flatAt(i) -
        loadedOutput.flatAt(i)
    ) > 1e-10) {

        same = false;
        break;
    }
}

if (!same) {
    throw std::runtime_error(
        "Model verification failed."
    );
}

std::cout << "Model verification: " << (same ? "PASSED" : "FAILED") << "\n";

    }
    catch (const std::exception& e) {

        std::cerr << "Error: " << e.what() << "\n";

        return 1;
    }

    return 0;
}
