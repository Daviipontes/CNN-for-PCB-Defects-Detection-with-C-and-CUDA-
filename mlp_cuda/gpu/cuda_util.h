#ifndef GPU_CUDA_UTIL_H
#define GPU_CUDA_UTIL_H

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

inline void verificarCUDA(cudaError_t erro, const char* etapa) {
    if (erro != cudaSuccess)
        throw std::runtime_error(std::string(etapa) + ": " + cudaGetErrorString(erro));
}

// RAII sobre cudaMalloc/cudaFree: nenhum buffer vaza quando uma excecao interrompe o treino.
template <typename T>
class MemoriaGPU {
public:
    MemoriaGPU(size_t quantidade, const char* etapa) {
        verificarCUDA(cudaMalloc(&ptr, quantidade * sizeof(T)), etapa);
    }
    ~MemoriaGPU() { if (ptr) cudaFree(ptr); }
    MemoriaGPU(MemoriaGPU&& outro) noexcept : ptr(outro.ptr) { outro.ptr = nullptr; }
    MemoriaGPU(const MemoriaGPU&) = delete;
    MemoriaGPU& operator=(const MemoriaGPU&) = delete;
    T* get() const { return ptr; }
private:
    T* ptr = nullptr;
};

#endif
