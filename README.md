# C++ Tensor-Based Multi-Layer Perceptron

A C++ project implementing a multidimensional Tensor class and a Multi-Layer Perceptron (MLP) for simulated RGB image classification.

---

## How to Compile and Run

Make sure you have a C++ compiler that supports C++17.

### 1. Compile the Main Program

```bash
g++ -std=c++17 -Iinclude src/Main.cpp src/Tensor.cpp src/MLP.cpp src/ModelIO.cpp -o Main
```

### 2. Run the Main Program

```bash
./Main
```

### 3. Compile the Tests

```bash
g++ -std=c++17 -Iinclude tests/Test.cpp src/Tensor.cpp src/MLP.cpp src/ModelIO.cpp -o Test
```

### 4. Run the Tests

```bash
./Test
```

---

# Project 2: Tensor-Based Multi-Layer Perceptron

## 1. Overall Design and Key Implementation Decisions

For this project, we extended our Tensor class and used it to build a Multi-Layer Perceptron (MLP) for simulated RGB image classification. The main classes work together to pass data through the network, perform calculations, and save or load model parameters.

### Tensor Class

In the Tensor class, we added a matrix multiplication function called `matmul`. This function performs the matrix calculations needed when passing data through each layer. We also added a `broadcastAdd` function to apply the bias to the output of a layer.

### Layer Class

In our MLP implementation, we first created a Layer class that acts as an interface for the Linear and ReLU classes to extend. The Layer class includes several virtual functions:

- `forward` takes an input tensor, processes it through the layer, and returns the output tensor.
- `saveParameters` saves a layer's parameters for model storage.
- `loadParameters` loads previously saved parameters back into the layer.
- `getWeights` returns the weights stored in the layer.

The class also has a virtual destructor so derived layer objects can be safely managed through base-class pointers.

### Linear Layer

The Linear layer is initialized with random weights and zero-valued biases. These parameters can be updated as the model learns. During the forward function, the layer first checks the input for errors. It then performs matrix multiplication using the weights and applies the bias with `broadcastAdd`. Finally, it returns the output tensor.

For `saveParameters`, the layer adds its parameters to a map, identifying each one as a weight or bias. The `loadParameters` function restores those values and includes additional checks for incorrectly formatted data. The `getWeights` function retrieves and displays the layer's weights and biases.

### ReLU Layer

The ReLU layer applies the Rectified Linear Unit activation function. Its forward function starts with the input tensor, flattens it, and checks each value. If a value is less than zero, it is changed to zero; otherwise, it stays the same. The tensor is then reshaped to its original dimensions and returned.

Because the ReLU layer does not contain weights or biases, it does not need to save or load model parameters.

### MLP Class

Finally, we created the MLP class, which manages the layers in the network. Its main functions include:

- `addLayer` adds a layer to the end of the network.
- `forward` checks the input format and then passes the tensor through each layer by calling that layer's forward function.
- `getWeights` calls each layer's `getWeights` function.
- `getParameters` collects the model parameters from the layers.
- `setParameters` restores parameters to the layers and performs additional checks to prevent mismatches.

The MLP stores different layer types through the common Layer interface, allowing Linear and ReLU layers to be used in the same network.

### Batch Processing, Broadcasting, and Model Saving/Loading

For batch processing, inputs are grouped into 2D tensors with the shape `[B, D_in]` using `flattenBatch`. This allows `Linear::forward` to process an entire batch in one `matmul` call and produce an output with the shape `[B, D_out]`.

For broadcasting, `broadcastAdd` adds a 1D bias vector with the shape `[D]` to every row of the 2D output tensor with the shape `[B, D]`. This applies the bias across the batch without creating a separate copy of the bias vector for every row.

For model saving and loading, `MLP::getParameters` collects the layer weights and biases into a map with indexed names, such as `layer0.weight`. `saveModel` writes the parameters to a text file along with each tensor's dimensions and shape. `loadModel` reads the file and calls `MLP::setParameters` to check the parameters' shapes and restore their values.

---

## 2. Test Design

For testing, we created a separate `Test.cpp` file to check the functions in the project. We organized the tests into functions so that we could test individual parts of the program and identify mistakes more easily after making changes.

For example, `testTensor()` checks the Tensor functions, including sizing, dimensions, matrix multiplication, and broadcasting.

To test matrix multiplication, we created two 2 × 2 tensors:

\[
D =
\begin{bmatrix}
1 & 2 \\
3 & 4
\end{bmatrix}
\qquad
E =
\begin{bmatrix}
5 & 6 \\
7 & 8
\end{bmatrix}
\]

We then multiplied the tensors using `matmul`. The expected value at position (0, 0) is 19 because:

\[
(1 \times 5) + (2 \times 7) = 19
\]

The `check()` function compares the calculated result with the expected value. If all the checks pass, the test prints the message associated with that test, such as "Matrix multiplication." Organizing the tests this way makes it easier to run individual test functions and locate errors.

### Image Classification Test

We also created a `Main.cpp` file to run the image-classification portion of the project. The `generateImages(std::size_t N)` function generates random RGB image data. The parameter `N` determines how many images are generated. Each image has three color channels—red, green, and blue—and each channel contains a 32 × 32 grid of pixel values.

For example, setting `N = 100` creates an image tensor with the shape `(100, 3, 32, 32)`. The program also generates random labels from 0 to 4, representing the five possible classes. A loop assigns one label to each image.

The images are then flattened and passed through the neural network. The network produces five output values for each image, one for each class. The program selects the largest output value and uses its index as the predicted class. It compares that prediction with the randomly assigned label to calculate the model's accuracy.

For example, if 10 out of 100 predictions are correct, the accuracy is 10%.

---

## 3. Group Work Distribution

The project was completed collaboratively by Max Van Nguyen and Jari Chen. We divided the main implementation responsibilities while both contributing to code review, editing, and the written report.

- **Max Van Nguyen:** Worked mainly on `Main.cpp`, `Test.cpp`, `ModelIO.h`, `ModelIO.cpp`, and revisions to `Tensor.hpp`. This included work on the image-generation and classification workflow, testing, and model input/output functionality.
- **Jari Chen:** Worked mainly on `MLP.h` and `MLP.cpp`. This included work on the MLP structure and the implementation of its layer-management and parameter-related functionality.
- **Both members:** Worked together to edit and review the code, write the report, and record the project video.
- **Jari Chen:** Also completed the video editing.

---

## 4. Challenges and Solutions

One of the main challenges was designing a Tensor class that could handle arbitrary dimensions, flattening, and reshaping without copying large amounts of data or making indexing overly complicated. We addressed this by storing the tensor data in a single flat `std::vector<T>` and keeping its dimensions in a separate `shape_` vector. We also wrote a row-major `linearIndex` helper to translate multidimensional coordinates into positions in the flat vector. This design allows operations such as `flatten()` and `reshape()` to update the shape information without rearranging the underlying data.

Another challenge was applying a 1D bias vector to a 2D batch output during the forward pass. Standard element-wise addition requires the tensors to have matching shapes. Instead of duplicating the bias vector for every row in the batch, we implemented `broadcastAdd`. This function takes a `[B, D]` matrix and a `[D]` vector and adds each bias value across every row of the batch.

We also had to decide how to store different layer types in the same MLP network and how to save only the layers that contain parameters. We used a base Layer interface and `std::unique_ptr<Layer>` to store Linear and ReLU layers together. This lets the network manage the layer objects without manually managing their memory. We also gave the base Layer class default no-op implementations of `saveParameters` and `loadParameters`, so layers such as ReLU that do not contain weights or biases do not need to save or load parameters.

Finally, we wanted to prevent errors caused by corrupted save files, mismatched network architectures, or changes in parameter values due to floating-point formatting. We configured `saveModel` to write floating-point values with 17 digits of precision and include tensor dimensions. We also added checks for parameter shapes, keys, and counts in `loadModel` and `setParameters`. These checks help detect problems before invalid parameters are restored to the model.
