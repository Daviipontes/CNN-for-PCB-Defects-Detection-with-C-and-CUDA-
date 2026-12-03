#include "backend.h"
#include <array>
#include <cstdint>
#include <map>
#include <vector>
#include <cmath>
#include <chrono>
#include <cstdlib>
#include <stdexcept>
#include <string>

// O mesmo arquivo gera os dois backends: com nvcc, KERNEL e um __global__ com uma thread por
// elemento; com g++, o mesmo corpo roda num laco sequencial, para verificacao sem GPU.
#ifdef __CUDACC__
#include <cuda_runtime.h>
#ifdef PCB_USE_CUDNN
#include <cudnn.h>
#endif
#define KERNEL __global__
#define INDEX size_t i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
// *INDENT-OFF*
#define LAUNCH(fn, n, ...) fn<<<((n) + 255) / 256, 256>>>(n, __VA_ARGS__); check(cudaGetLastError())
// *INDENT-ON*
#else
#define KERNEL
#define INDEX for (size_t i = 0; i < n; ++i)
#define LAUNCH(fn, n, ...) fn(n, __VA_ARGS__)
#endif

namespace pcb {
namespace {
ConvolutionBackend activeConvolutionBackend = ConvolutionBackend::Manual;
#ifdef PCB_USE_CUDNN
cudnnHandle_t cudnnHandle = nullptr;

void checkCuDNN(cudnnStatus_t status) {
    if (status != CUDNN_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("cuDNN: ") + cudnnGetErrorString(status));
    }
}

void ensureCuDNN() {
    if (!cudnnHandle) {
        checkCuDNN(cudnnCreate(&cudnnHandle));
    }
}

struct GraphDescriptor {
    cudnnBackendDescriptor_t raw = nullptr;
    explicit GraphDescriptor(cudnnBackendDescriptorType_t type) {
        checkCuDNN(cudnnBackendCreateDescriptor(type, &raw));
    }
    ~GraphDescriptor() { cudnnBackendDestroyDescriptor(raw); }
    GraphDescriptor(const GraphDescriptor&) = delete;
    GraphDescriptor& operator=(const GraphDescriptor&) = delete;

    template<class T>
    void set(cudnnBackendAttributeName_t name, cudnnBackendAttributeType_t type,
             const T& value) {
        checkCuDNN(cudnnBackendSetAttribute(raw, name, type, 1, &value));
    }
    void finish() { checkCuDNN(cudnnBackendFinalize(raw)); }
};

void graphTensor(GraphDescriptor& tensor, int64_t id, int64_t n,
                 int64_t c, int64_t h, int64_t w) {
    const int64_t dims[] = {n, c, h, w};
    const int64_t strides[] = {c*h*w, h*w, w, 1};
    tensor.set(CUDNN_ATTR_TENSOR_UNIQUE_ID, CUDNN_TYPE_INT64, id);
    tensor.set(CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, CUDNN_TYPE_INT64, int64_t{16});
    tensor.set(CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_DATA_TYPE, CUDNN_DATA_FLOAT);
    checkCuDNN(cudnnBackendSetAttribute(tensor.raw, CUDNN_ATTR_TENSOR_DIMENSIONS,
                                       CUDNN_TYPE_INT64, 4, dims));
    checkCuDNN(cudnnBackendSetAttribute(tensor.raw, CUDNN_ATTR_TENSOR_STRIDES,
                                       CUDNN_TYPE_INT64, 4, strides));
    tensor.finish();
}

enum Direction { Forward, DataGradient, FilterGradient };

struct GraphPlan {
    GraphDescriptor x{CUDNN_BACKEND_TENSOR_DESCRIPTOR};
    GraphDescriptor w{CUDNN_BACKEND_TENSOR_DESCRIPTOR};
    GraphDescriptor y{CUDNN_BACKEND_TENSOR_DESCRIPTOR};
    GraphDescriptor conv{CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR};
    std::unique_ptr<GraphDescriptor> operation;
    GraphDescriptor graph{CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR};
    std::unique_ptr<GraphDescriptor> config, plan;
    int64_t bytes = 0;
};

void graphConvolution(Direction direction, const float* x, const float* w, const float* y,
                      int B, int C, int H, int W, int O, int K, int S) {
    // Montar e finalizar um plano cuDNN custa caro: um plano por forma e direcao, reutilizado.
    static std::map<std::array<int, 8>, std::unique_ptr<GraphPlan>> cache;
    struct Workspace {
        void* pointer = nullptr;
        int64_t capacity = 0;
        ~Workspace() { if (pointer) cudaFree(pointer); }
    };
    static Workspace workspace;

    const std::array<int, 8> key{direction, B, C, H, W, O, K, S};
    auto it = cache.find(key);
    if (it == cache.end()) {
        auto p = std::make_unique<GraphPlan>();
        graphTensor(p->x, 1, B, C, H, W);
        graphTensor(p->w, 2, O, C, K, K);
        graphTensor(p->y, 3, B, O, (H + S - 1)/S, (W + S - 1)/S);
        p->conv.set(CUDNN_ATTR_CONVOLUTION_COMP_TYPE, CUDNN_TYPE_DATA_TYPE, CUDNN_DATA_FLOAT);
        p->conv.set(CUDNN_ATTR_CONVOLUTION_CONV_MODE, CUDNN_TYPE_CONVOLUTION_MODE, CUDNN_CROSS_CORRELATION);
        p->conv.set(CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS, CUDNN_TYPE_INT64, int64_t{2});
        const int64_t pad[]{K/2, K/2}, stride[]{S, S}, dilation[]{1, 1};
        auto setSpatial = [&](auto name, const int64_t* values) {
            checkCuDNN(cudnnBackendSetAttribute(p->conv.raw, name, CUDNN_TYPE_INT64, 2, values));
        };
        setSpatial(CUDNN_ATTR_CONVOLUTION_PRE_PADDINGS, pad);
        setSpatial(CUDNN_ATTR_CONVOLUTION_POST_PADDINGS, pad);
        setSpatial(CUDNN_ATTR_CONVOLUTION_FILTER_STRIDES, stride);
        setSpatial(CUDNN_ATTR_CONVOLUTION_DILATIONS, dilation);
        p->conv.finish();

        struct OperationAttributes {
            cudnnBackendDescriptorType_t descriptor;
            cudnnBackendAttributeName_t x, w, y, conv, alpha, beta;
        };
        const OperationAttributes attrs[] = {
            {CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR,
             CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_X, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_W,
             CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_Y, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_CONV_DESC,
             CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_ALPHA, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_BETA},
            {CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_DATA_DESCRIPTOR,
             CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_DX, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_W,
             CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_DY, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_CONV_DESC,
             CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_ALPHA, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_BETA},
            {CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_FILTER_DESCRIPTOR,
             CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_X, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_DW,
             CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_DY, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_CONV_DESC,
             CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_ALPHA, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_BETA},
        };
        const auto& a = attrs[direction];
        p->operation = std::make_unique<GraphDescriptor>(a.descriptor);
        auto& op = *p->operation;
        op.set(a.x, CUDNN_TYPE_BACKEND_DESCRIPTOR, p->x.raw);
        op.set(a.w, CUDNN_TYPE_BACKEND_DESCRIPTOR, p->w.raw);
        op.set(a.y, CUDNN_TYPE_BACKEND_DESCRIPTOR, p->y.raw);
        op.set(a.conv, CUDNN_TYPE_BACKEND_DESCRIPTOR, p->conv.raw);
        op.set(a.alpha, CUDNN_TYPE_FLOAT, 1.0f);
        // beta=1 no backward: acumula sobre gradientes de outros ramos da FPN, como os kernels manuais.
        op.set(a.beta, CUDNN_TYPE_FLOAT, direction == Forward ? 0.0f : 1.0f);
        op.finish();

        p->graph.set(CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE, cudnnHandle);
        p->graph.set(CUDNN_ATTR_OPERATIONGRAPH_OPS, CUDNN_TYPE_BACKEND_DESCRIPTOR, op.raw);
        p->graph.finish();
        for (auto mode : {CUDNN_HEUR_MODE_A, CUDNN_HEUR_MODE_FALLBACK}) {
            GraphDescriptor heur(CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR);
            heur.set(CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH, CUDNN_TYPE_BACKEND_DESCRIPTOR, p->graph.raw);
            heur.set(CUDNN_ATTR_ENGINEHEUR_MODE, CUDNN_TYPE_HEUR_MODE, mode);
            if (cudnnBackendFinalize(heur.raw) != CUDNN_STATUS_SUCCESS) continue;
            int64_t count = 0;
            checkCuDNN(cudnnBackendGetAttribute(heur.raw, CUDNN_ATTR_ENGINEHEUR_RESULTS,
                                               CUDNN_TYPE_BACKEND_DESCRIPTOR, 0, &count, nullptr));
            if (!count) continue;
            std::vector<std::unique_ptr<GraphDescriptor>> configs;
            std::vector<cudnnBackendDescriptor_t> descriptors;
            for (int64_t i = 0; i < count; ++i) {
                configs.push_back(std::make_unique<GraphDescriptor>(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR));
                descriptors.push_back(configs.back()->raw);
            }
            checkCuDNN(cudnnBackendGetAttribute(heur.raw, CUDNN_ATTR_ENGINEHEUR_RESULTS,
                                               CUDNN_TYPE_BACKEND_DESCRIPTOR, count, &count, descriptors.data()));
            for (int64_t i = 0; i < count; ++i) {
                auto plan = std::make_unique<GraphDescriptor>(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR);
                plan->set(CUDNN_ATTR_EXECUTION_PLAN_HANDLE, CUDNN_TYPE_HANDLE, cudnnHandle);
                plan->set(CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG, CUDNN_TYPE_BACKEND_DESCRIPTOR, configs[i]->raw);
                if (cudnnBackendFinalize(plan->raw) != CUDNN_STATUS_SUCCESS) continue;
                checkCuDNN(cudnnBackendGetAttribute(plan->raw, CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE,
                                                   CUDNN_TYPE_INT64, 1, nullptr, &p->bytes));
                p->config = std::move(configs[i]);
                p->plan = std::move(plan);
                break;
            }
            if (p->plan) break;
        }
        if (!p->plan) throw std::runtime_error("cuDNN Graph: nenhuma configuracao compativel");
        it = cache.emplace(key, std::move(p)).first;
    }

    const auto& p = *it->second;
    if (p.bytes > workspace.capacity) {
        void* next = nullptr;
        auto status = cudaMalloc(&next, p.bytes);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        if (workspace.pointer) cudaFree(workspace.pointer);
        workspace.pointer = next;
        workspace.capacity = p.bytes;
    }
    GraphDescriptor pack(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
    const int64_t ids[]{1, 2, 3};
    const void* buffers[]{x, w, y};
    checkCuDNN(cudnnBackendSetAttribute(pack.raw, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64, 3, ids));
    checkCuDNN(cudnnBackendSetAttribute(pack.raw, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR, 3, buffers));
    pack.set(CUDNN_ATTR_VARIANT_PACK_WORKSPACE, CUDNN_TYPE_VOID_PTR, workspace.pointer);
    pack.finish();
    checkCuDNN(cudnnBackendExecute(cudnnHandle, p.plan->raw, pack.raw));
}

#endif
}  // namespace

void setConvolutionBackend(ConvolutionBackend backend) {
    if (backend == ConvolutionBackend::CuDNN) {
#ifndef PCB_USE_CUDNN
        throw std::runtime_error(
            "Este executavel foi compilado sem cuDNN. Compile com make detector_cudnn e use ./detector_cudnn.");
#else
#ifndef __CUDACC__
        throw std::runtime_error("cuDNN exige o executavel CUDA.");
#else
        ensureCuDNN();
#endif
#endif
    }
    activeConvolutionBackend = backend;
}

bool cuDNNAvailable() {
#if defined(PCB_USE_CUDNN) && defined(__CUDACC__)
    return true;
#else
    return false;
#endif
}

#ifdef __CUDACC__
static void check(cudaError_t e) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(e));
    }
}

#endif
namespace {
using ProfileClock = std::chrono::steady_clock;
bool profileBuffers = false;
BufferTimings bufferStats;
}  // namespace

void enableBufferProfiling(bool enabled) {
    profileBuffers = enabled;
    bufferStats = {};
}

BufferTimings bufferTimings() { return bufferStats; }

Buffer::Buffer(size_t count) : n(count), p(nullptr) {
    if (!n) {
        throw std::runtime_error("Buffer vazio");
    }
    const auto start = profileBuffers ? ProfileClock::now() : ProfileClock::time_point{};
#ifdef __CUDACC__
    check(cudaMallocManaged(&p, n * sizeof(float)));
#else
    p = static_cast<float*> (std::malloc(n * sizeof(float)));
    if (!p) {
        throw std::bad_alloc();
    }
#endif
    if (profileBuffers) {
        ++bufferStats.allocations;
        bufferStats.allocationSeconds +=
            std::chrono::duration<double>(ProfileClock::now() - start).count();
    }
}

Buffer::~Buffer() {
    const auto start = profileBuffers ? ProfileClock::now() : ProfileClock::time_point{};
#ifdef __CUDACC__
    cudaFree(p);
#else
    std::free(p);
#endif
    if (profileBuffers) {
        ++bufferStats.releases;
        bufferStats.releaseSeconds +=
            std::chrono::duration<double>(ProfileClock::now() - start).count();
    }
}

void sync() {
#ifdef __CUDACC__
    check(cudaDeviceSynchronize());
#endif
}

const char* backendName() {
#ifdef __CUDACC__
#ifdef PCB_USE_CUDNN
    return activeConvolutionBackend == ConvolutionBackend::CuDNN
        ? "CUDA + cuDNN" : "CUDA manual";
#else
    return "CUDA (kernels proprios, memoria unificada)";
#endif
#else
    return "CPU (verificacao funcional; lento para treinamento)";
#endif
}

KERNEL void kFill(size_t n, float* p, float v) {
    INDEX {
        p[i] = v;
    }
}

void fill(float* p, size_t n, float v) {
    LAUNCH(kFill, n, p, v);
}

BufferPtr zeros(size_t n) {
    auto b = std::make_shared<Buffer> (n);
    fill(b->p, n, 0);
    return b;
}

// Convolucao direta: uma thread por elemento de saida, sem memoria compartilhada.
KERNEL void kConv(size_t n, const float* x, const float* w, const float* b, float* y,
                  int C, int H, int W, int O, int K, int S, int OH, int OW) {
    INDEX {
        int ox = i % OW, oy = (i / OW) % OH, o = (i / (OW * OH)) % O, batch = i / (OW * OH * O);
        float sum = b[o];
        for (int c = 0; c < C; ++c) {
            for (int ky = 0; ky < K; ++ky) {
                for (int kx = 0; kx < K; ++kx) {
                    int iy = oy * S + ky - K / 2, ix = ox * S + kx - K / 2;
                    if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
                        sum += x[((batch * C + c) * H + iy) * W + ix] * w[((o * C + c) * K + ky) * K + kx];
                    }
                }
            }
        }
        y[i] = sum;
    }
}

// Uma thread por elemento de entrada soma as contribuicoes de todos os filtros: sem atomicas.
KERNEL void kDx(size_t n, const float* w, const float* dy, float* dx,
                int C, int H, int W, int O, int K, int S, int OH, int OW) {
    INDEX {
        int ix = i % W, iy = (i / W) % H, c = (i / (W * H)) % C, batch = i / (W * H * C);
        float sum = 0;
        for (int o = 0; o < O; ++o) {
            for (int ky = 0; ky < K; ++ky) {
                for (int kx = 0; kx < K; ++kx) {
                    int yy = iy + K / 2 - ky, xx = ix + K / 2 - kx;
                    if (yy < 0 || xx < 0 || yy % S || xx % S) {
                        continue;
                    }
                    int oy = yy / S, ox = xx / S;
                    if (oy < OH && ox < OW) {
                        sum += dy[((batch * O + o) * OH + oy) * OW + ox] * w[((o * C + c) * K + ky) * K + kx];
                    }
                }
            }
        }
        dx[i] += sum;
    }
}

#ifdef __CUDACC__
constexpr int ReductionThreads = 128;

// Um bloco por peso ou vies: cada thread acumula uma parte do lote e a reducao em arvore
// na memoria compartilhada combina as somas sem atomicas.
__device__ float blockSum(float partial) {
    __shared__ float sums[ReductionThreads];
    sums[threadIdx.x] = partial;
    __syncthreads();
    for (int stride = ReductionThreads / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            sums[threadIdx.x] += sums[threadIdx.x + stride];
        }
        __syncthreads();
    }
    return sums[0];
}

__global__ void reduceWeights(const float* input, const float* outputGrad, float* weightGrad,
                              int batchSize, int channels, int height, int width,
                              int filters, int kernel, int stride, int outHeight, int outWidth) {
    const int weight = blockIdx.x;
    const int kernelX = weight % kernel;
    const int kernelY = (weight / kernel) % kernel;
    const int channel = (weight / (kernel * kernel)) % channels;
    const int filter = weight / (kernel * kernel * channels);
    const int spatial = outHeight * outWidth;

    float partial = 0;
    for (int index = threadIdx.x; index < batchSize * spatial; index += blockDim.x) {
        const int batch = index / spatial;
        const int position = index % spatial;
        const int y = (position / outWidth) * stride + kernelY - kernel / 2;
        const int x = (position % outWidth) * stride + kernelX - kernel / 2;
        if (y >= 0 && y < height && x >= 0 && x < width) {
            const int inputIndex = ((batch * channels + channel) * height + y) * width + x;
            const int gradIndex = (batch * filters + filter) * spatial + position;
            partial += input[inputIndex] * outputGrad[gradIndex];
        }
    }
    const float sum = blockSum(partial);
    if (threadIdx.x == 0) {
        weightGrad[weight] += sum;
    }
}

__global__ void reduceBias(const float* outputGrad, float* biasGrad,
                           int batchSize, int filters, int spatial) {
    const int filter = blockIdx.x;
    float partial = 0;
    for (int index = threadIdx.x; index < batchSize * spatial; index += blockDim.x) {
        const int batch = index / spatial;
        partial += outputGrad[(batch * filters + filter) * spatial + index % spatial];
    }
    const float sum = blockSum(partial);
    if (threadIdx.x == 0) {
        biasGrad[filter] += sum;
    }
}
#else
// Referencia sequencial usada pelo backend CPU.
KERNEL void kDw(size_t n, const float* x, const float* dy, float* dw,
                int B, int C, int H, int W, int O, int K, int S, int OH, int OW) {
    INDEX {
        int kx = i % K, ky = (i / K) % K, c = (i / (K * K)) % C, o = i / (K * K * C);
        float sum = 0;
        for (int batch = 0; batch < B; ++batch) {
            for (int oy = 0; oy < OH; ++oy) {
                for (int ox = 0; ox < OW; ++ox) {
                    int iy = oy * S + ky - K / 2, ix = ox * S + kx - K / 2;
                    if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
                        sum += x[((batch * C + c) * H + iy) * W + ix] * dy[((batch * O + o) * OH + oy) * OW + ox];
                    }
                }
            }
        }
        dw[i] += sum;
    }
}

KERNEL void kDb(size_t n, const float* dy, float* db, int B, int OH, int OW) {
    INDEX {
        float sum = 0;
        for (int b = 0; b < B; ++b) {
            for (int j = 0; j < OH * OW; ++j) {
                sum += dy[(b * n + i) * OH * OW + j];
            }
        }
        db[i] += sum;
    }
}
#endif

#ifdef PCB_USE_CUDNN
// O grafo cuDNN executa so a convolucao; o vies e somado a parte.
KERNEL void addConvBias(size_t n, const float* bias, float* output, int filters, int spatial) {
    INDEX { output[i] += bias[(i / spatial) % filters]; }
}
#endif

void convForward(const float* x, const float* w, const float* b, float* y, int B, int C, int H, int W, int O, int K, int S) {
    int oh = (H + S - 1) / S, ow = (W + S - 1) / S;
#if defined(PCB_USE_CUDNN) && defined(__CUDACC__)
    if (activeConvolutionBackend == ConvolutionBackend::CuDNN) {
        graphConvolution(Forward, x, w, y, B, C, H, W, O, K, S);
        LAUNCH(addConvBias, size_t(B) * O * oh * ow, b, y, O, oh * ow);
        return;
    }
#endif
    size_t n = size_t(B) * O * oh * ow;
    LAUNCH(kConv, n, x, w, b, y, C, H, W, O, K, S, oh, ow);
}

void convBackward(const float* x, const float* w, const float* dy, float* dx, float* dw, float* db, int B, int C, int H, int W, int O, int K, int S) {
    int oh = (H + S - 1) / S, ow = (W + S - 1) / S;
#if defined(PCB_USE_CUDNN) && defined(__CUDACC__)
    if (activeConvolutionBackend == ConvolutionBackend::CuDNN) {
        graphConvolution(DataGradient, dx, w, dy, B, C, H, W, O, K, S);
        graphConvolution(FilterGradient, x, dw, dy, B, C, H, W, O, K, S);
        reduceBias<<<O, ReductionThreads>>>(dy, db, B, O, oh * ow);
        check(cudaGetLastError());
        return;
    }
#endif
    LAUNCH(kDx, size_t(B) * C * H * W, w, dy, dx, C, H, W, O, K, S, oh, ow);
#ifdef __CUDACC__
    reduceWeights<<<O * C * K * K, ReductionThreads>>>(x, dy, dw, B, C, H, W, O, K, S, oh, ow);
    check(cudaGetLastError());
    reduceBias<<<O, ReductionThreads>>>(dy, db, B, O, oh * ow);
    check(cudaGetLastError());
#else
    LAUNCH(kDw, size_t(O) * C * K * K, x, dy, dw, B, C, H, W, O, K, S, oh, ow);
    LAUNCH(kDb, size_t(O), dy, db, B, oh, ow);
#endif
}

KERNEL void kRelu(size_t n, const float* x, float* y) {
    INDEX {
        y[i] = fmaxf(x[i], 0);
    }
}

KERNEL void kReluBack(size_t n, const float* y, const float* dy, float* dx) {
    INDEX {
        dx[i] += y[i] > 0 ? dy[i] : 0;
    }
}

KERNEL void kAdd(size_t n, const float* a, const float* b, float* y) {
    INDEX {
        y[i] = a[i] + b[i];
    }
}

KERNEL void kAddBack(size_t n, const float* dy, float* da, float* db) {
    INDEX {
        da[i] += dy[i];
        db[i] += dy[i];
    }
}

void reluForward(const float* x, float* y, size_t n) {
    LAUNCH(kRelu, n, x, y);
}

void reluBackward(const float* y, const float* dy, float* dx, size_t n) {
    LAUNCH(kReluBack, n, y, dy, dx);
}

void addForward(const float* a, const float* b, float* y, size_t n) {
    LAUNCH(kAdd, n, a, b, y);
}

void addBackward(const float* dy, float* da, float* db, size_t n) {
    LAUNCH(kAddBack, n, dy, da, db);
}

KERNEL void kUp(size_t n, const float* x, float* y, int H, int W) {
    INDEX {
        int ox = i % (W * 2), oy = (i / (W * 2)) % (H * 2), bc = i / (W * H * 4);
        y[i] = x[(bc * H + oy / 2) * W + ox / 2];
    }
}

// Upsampling por vizinho mais proximo: o backward soma os quatro gradientes de cada pixel.
KERNEL void kUpBack(size_t n, const float* dy, float* dx, int H, int W) {
    INDEX {
        int x = i % W, y = (i / W) % H, bc = i / (W * H);
        float sum = 0;
        for (int yy = 0; yy < 2; ++yy) {
            for (int xx = 0; xx < 2; ++xx) {
                sum += dy[(bc * H * 2 + y * 2 + yy) * W * 2 + x * 2 + xx];
            }
        }
        dx[i] += sum;
    }
}

void upForward(const float* x, float* y, int B, int C, int H, int W) {
    LAUNCH(kUp, size_t(B) * C * H * W * 4, x, y, H, W);
}

void upBackward(const float* dy, float* dx, int B, int C, int H, int W) {
    LAUNCH(kUpBack, size_t(B) * C * H * W, dy, dx, H, W);
}

KERNEL void kAdam(size_t n, float* w, const float* g, float* m, float* v, float lr, float c1, float c2, float scale) {
    INDEX {
        float grad = g[i] * scale;
        m[i] = 0.9f * m[i] + 0.1f * grad;
        v[i] = 0.999f * v[i] + 0.001f * grad * grad;
        w[i] -= lr * (m[i] / c1) / (sqrtf(v[i] / c2) + 1e-8f);
    }
}

void adam(float* w, const float* g, float* m, float* v, size_t n, float lr, int step, float scale) {
    float c1 = 1 - std::pow(0.9f, step), c2 = 1 - std::pow(0.999f, step);
    LAUNCH(kAdam, n, w, g, m, v, lr, c1, c2, scale);
}

}  // namespace pcb
