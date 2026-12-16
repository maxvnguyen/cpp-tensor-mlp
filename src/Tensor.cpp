#include <iostream> 
#include <vector>
#include <stdexcept>

template <typename T>
class Tensor {
    private:
        std::vector<std::size_t> shape_;
        std::vector<T> data_;

    public:
        Tensor(){
            shape_ = {};
            data_ = {};
        }

        Tensor(const std::vector<std::size_t>& shape){
            shape_ = shape;
            
            std::size_t total = 1;

            for (std::size_t i = 0; i < shape_.size(); i++){
                total = total * shape_[i];
            }

            data_.resize(total, T{});
        }

        std::size_t ndim() const{
            return shape_.size();
        }

        std::size_t size() const{
            return data_.size();
        }

        const std::vector<std::size_t>& shape() const{
            return shape_;
        }

        T& at(const std::vector<std::size_t>& indices){
            if (indices.size() != shape_.size()){
                throw std::out_of_range ("invalid indices.");
            }

            std::size_t index = 0;

            for (std::size_t i = 0; i < indices.size(); i++){

                if (indices[i] >= shape_[i]){
                    throw std::out_of_range("Index out of range");
                }
                index = index * shape_[i] + indices[i];
            }

            return data_.at(index);
        }

        const T& at(const std::vector<std::size_t>& indices) const{
            if (indices.size() != shape_.size()){
                throw std::out_of_range ("invalid indices.");
            }
            
            std::size_t index = 0;

            for (std::size_t i = 0; i < indices.size(); i++){

                if (indices[i] >= shape_[i]){
                    throw std::out_of_range("Index out of range");
                }

                index = index * shape_[i] + indices[i];
            }

            return data_.at(index);
        }

        void reshape(const std::vector<std::size_t>& newShape) {
            std::size_t newSize = 1;

            for (std::size_t i = 0; i < newShape.size(); i++){
                newSize = newSize * newShape[i];
            }

            if (newSize != data_.size()){
                throw std::invalid_argument("Invalid reshape.");
            }

            shape_ = newShape;
        }

        void flatten(){
            shape_ = {data_.size()};
        }


        Tensor <T> operator +(const Tensor<T>& other) const {
           if (this->shape_ != other.shape_) {
               throw std::invalid_argument("Tensors must have identical shapes for addition.");
           }


           Tensor<T> result(this->shape_);
           for (std::size_t i = 0; i < this->data_.size(); ++i) {
               result.data_[i] = this->data_[i] + other.data_[i];
           }
           return result;
       }


       Tensor <T> operator -( const Tensor <T>& other) const{
           if (this->shape_ != other.shape_) {
               throw std::invalid_argument("Tensors must have identical shapes for addition.");
           }


           Tensor<T> result(this->shape_);
           for (std::size_t i = 0; i < this->data_.size(); ++i) {
               result.data_[i] = this->data_[i] - other.data_[i];
           }
           return result;
       }


       Tensor <T> operator *( const Tensor <T>& other) const{
           if (this->shape_ != other.shape_) {
               throw std::invalid_argument("Tensors must have identical shapes for addition.");
           }


           Tensor<T> result(this->shape_);
           for (std::size_t i = 0; i < this->data_.size(); ++i) {
               result.data_[i] = this->data_[i] * other.data_[i];
           }
           return result;


       }
      
       T sum () const{
           T result=0;
           for (std::size_t i = 0; i < this->data_.size(); ++i) {
               result= this->data_[i] +result;
           }
           return result;
       }
          


       double mean () const{
           if (this->data_.empty()) {
           throw std::runtime_error("Cannot compute mean of an empty tensor.");
           }
           return static_cast<double>(this->sum()) / static_cast<double>(this->size());
       }


       void printInfo() const {

       std::cout << "Shape: (";

       for (std::size_t i = 0; i < shape_.size(); ++i) {
           std::cout << shape_[i] << (i + 1 < shape_.size() ? ", " : "");
       }

       std::cout << ")\n";

       std::cout << "Dimensions: " << ndim() << "\n";

       std::cout << "Elements: " << size() << "\n";
   }

};


int main(){
    //Testing default constructor
    std::cout << "Constructor: ";
    Tensor<int> A;
    std::cout << A.size() << std::endl;

    //Testing different value types
    std::cout << "Float type Constructor: ";
    Tensor<float> I({2,3});
    I.at({0,0}) = 2.6;
    I.at({0,1}) = 8.6;

    std::cout << "\nAt I(0,0): " << I.at({0,0}) << '\n';
    std::cout << "At I(0,1): " << I.at({0,1}) << '\n';

    //Testing shape constructor
    std::cout << "Shape Constructor: ";
    Tensor<int> B({2,3});
    std::cout << B.size() << std::endl;



    //Testing ndim() and size()
    std::cout << "Dimension: " << B.ndim() << "\n" << "Size: " << B.size() << std::endl;

    //Testing Shape
    std::cout << "Shape of B: " << B.shape()[0] << " " << B.shape()[1] << std::endl;

    //Testing at()
    B.at({0,0}) = 10;
    B.at({0,1}) = 25;
    B.at({1,0}) = 50;
    std::cout << "At B(0,0): " << B.at({0,0}) << '\n';
    std::cout << "At B(0,1): " << B.at({0,1}) << '\n';
    std::cout << "At B(1,0): " << B.at({1,0}) << '\n';


    //Testing const at()
    std::cout << "Const At (0,0): ";
    const Tensor<int>& C = B;
    std::cout << C.at({0,0}) << std::endl;

    //Testing reshape()
    B.reshape({3,2});
    std::cout << "Reshape of B: " << B.shape()[0] << " " << B.shape()[1] << std::endl;

    //Testing flatten()
    B.flatten();
    std::cout << "Flattened of B: ";
    B.printInfo();

    //Building 2 Tensor to do operation
    Tensor<int> D({2});
    D.at({0}) = 3;
    D.at({1}) = 5;

    Tensor<int> E({2});
    E.at({0}) = 2;
    E.at({1}) = 10;

    std::cout << "D At (0) and (1): (" << D.at({0}) << ", " << D.at({1}) <<")\n";
    std::cout << "E At (0) and (1): (" << E.at({0}) << ", " << E.at({1}) <<")\n";
    //Testing Addition
    Tensor<int> F = D + E;
    std::cout << "Addition of D and E: (" << F.at({0}) << ", " << F.at({1}) << ")\n";

    //Testing subtraction
    Tensor<int> G = D - E;
    std::cout << "Subtraction of D and E: (" << G.at({0}) << ", " << G.at({1}) << ")\n";

    //Testing Multiplication
    Tensor<int> H = D * E;
    std::cout << "Multiplication of D and E: (" << H.at({0}) << ", " << H.at({1}) << ")\n";

    //Testing sum()
    std::cout << "Sum of D: " << D.sum();

    //Testing mean()
    std::cout << "\nMean of D: " << D.mean();

    //Testing printInfo()
    std::cout << "\nPrinting info of D: \n";
    D.printInfo();

    //Testing invalid Number of indices
    std::cout << "\nTesting invalid indices: ";
    try{
        B.at({100});
    }
    catch (const std::out_of_range&){
        std::cout << ("Test passed: Invalid number of indices.\n");
    }

    //Testing Index out of range
    std::cout << "\nTesting invalid index out of range: ";
    try{
        B.at({10,10});
    }
    catch (const std::out_of_range&){
        std::cout << ("Test passed: Index out of range.\n");
    }

    //Testing Reshaping
    std::cout << "\nTesting invalid Reshaping: ";
    try{
        B.reshape({40,10});
    }
    catch (const std::invalid_argument&){
        std::cout << ("Test passed: invalid reshape.\n");
    }
}
