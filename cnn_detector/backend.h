#pragma once
#include <cstddef>
#include <memory>

namespace pcb {
enum class ConvolutionBackend { Manual, CuDNN };
// Buffers usam memoria unificada no CUDA e heap no backend de verificacao CPU.
struct Buffer {
    size_t n;   // Quantidade de floats.
    float* p;   // Endereco acessivel ao backend selecionado.
    explicit Buffer(size_t count);
    ~Buffer();
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};
using BufferPtr = std::shared_ptr<Buffer>;
BufferPtr zeros(size_t n);
struct BufferTimings {
    double allocationSeconds = 0;
    double releaseSeconds = 0;
    size_t allocations = 0;
    size_t releases = 0;
};
void enableBufferProfiling(bool enabled);
BufferTimings bufferTimings();
void sync();
const char* backendName();
void setConvolutionBackend(ConvolutionBackend backend);
bool cuDNNAvailable();
void fill(float* p, size_t n, float value);
// NCHW; convolucao com padding K/2, stride S e K impar.
void convForward(const float* x, const float* w, const float* b, float* y,
                 int B, int C, int H, int W, int O, int K, int S);
void convBackward(const float* x, const float* w, const float* dy,
                  float* dx, float* dw, float* db,
                  int B, int C, int H, int W, int O, int K, int S);
void reluForward(const float* x, float* y, size_t n);
void reluBackward(const float* y, const float* dy, float* dx, size_t n);
void addForward(const float* a, const float* b, float* y, size_t n);
void addBackward(const float* dy, float* da, float* db, size_t n);
void upForward(const float* x, float* y, int B, int C, int H, int W);
void upBackward(const float* dy, float* dx, int B, int C, int H, int W);
void adam(float* w, const float* g, float* m, float* v, size_t n,
          float lr, int step, float scale);
}
