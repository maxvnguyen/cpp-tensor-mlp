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

