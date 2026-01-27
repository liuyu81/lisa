#pragma once
#include <cstdlib>
#include "npx_apis/tensor_api/tensor_buffer.hpp"

template<typename T, int alignment = 16> 
inline void align_malloc(T* &p) {
    size_t bytes = alignment * ((sizeof(T) + alignment - 1) / alignment);

    p = (T*)std::malloc(bytes);
}

template<typename T, int alignment = 16> 
inline void align_malloc(T* &p, size_t size) {
    size_t bytes = alignment * ((size + alignment - 1) / alignment);

    p = (T*)std::malloc(bytes);
}

template<typename T, int alignment = 16> 
inline void align_malloc(tensor::v200::xbuffer_t<T> &b, size_t size){
    size_t bytes = alignment * ((size + alignment - 1) / alignment);
    b.set_base((T*)std::malloc(bytes));
    b.set_size(bytes);
}

template<typename T>
inline void align_free(T* p) {
    if (p){
        std::free(p);
        p = nullptr;
    }
}

template<typename T>
inline void align_free(tensor::v200::xbuffer_t<T> &b) {
    if (b.get_base()){
        std::free(b.get_base());
        b.set_base(nullptr);
        b.set_size(0);
    }
}