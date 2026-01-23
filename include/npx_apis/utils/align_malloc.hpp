#include <cstdlib>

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

template<typename T>
inline void align_free(T* p) {
    if (p){
        std::free(p);
        p = nullptr;
    }
}