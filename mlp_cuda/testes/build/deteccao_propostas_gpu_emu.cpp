#line 1 "/tmp/claude-1000/-home-luccadallolio-estudos/4dc9c261-eee7-45ab-88ce-745da8263015/scratchpad/fix/mlp_cuda/deteccao/propostas_gpu.cu"
#include "deteccao/propostas.h"

#include "gpu/cuda_util.h"

#include <stdexcept>

namespace {

// uma thread por pixel nos 3 kernels
__global__ void diferencaLimiar(const unsigned char* placa, const unsigned char* ref,
                                unsigned char* saida, int n, int limiar) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) saida[i] = abs(int(placa[i]) - int(ref[i])) > limiar;
}

__global__ void dilatarLinhas(const unsigned char* entrada, unsigned char* saida,
                              int largura, int altura, int raio) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= largura || y >= altura) return;
    unsigned char m = 0;
    for (int k = max(0, x - raio); k <= min(largura - 1, x + raio) && !m; ++k)
        m = entrada[y * largura + k];
    saida[y * largura + x] = m;
}

__global__ void dilatarColunas(const unsigned char* entrada, unsigned char* saida,
                               int largura, int altura, int raio) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= largura || y >= altura) return;
    unsigned char m = 0;
    for (int k = max(0, y - raio); k <= min(altura - 1, y + raio) && !m; ++k)
        m = entrada[k * largura + x];
    saida[y * largura + x] = m;
}

// evento cuda que se destroi sozinho ao sair do escopo, ate se der excecao
struct Evento {
    cudaEvent_t e;
    Evento() { verificarCUDA(cudaEventCreate(&e), "cudaEventCreate"); }
    ~Evento() { cudaEventDestroy(e); }
    Evento(const Evento&) = delete;
    Evento& operator=(const Evento&) = delete;
};

}  // namespace

std::vector<std::uint8_t> mascaraGPU(const ImagemCinza& placa, const ImagemCinza& referencia,
                                     const ParametrosPropostas& p, TemposGPU* tempos) {
    if (placa.largura != referencia.largura || placa.altura != referencia.altura)
        throw std::runtime_error("Placa e referencia com tamanhos diferentes");
    const int L = placa.largura, A = placa.altura, n = L * A;

    Evento inicio, antesKernels, depoisKernels, fim;
    verificarCUDA(cudaEventRecord(inicio.e), "cudaEventRecord");

    MemoriaGPU<unsigned char> dPlaca(n, "cudaMalloc placa"), dRef(n, "cudaMalloc referencia");
    MemoriaGPU<unsigned char> dA(n, "cudaMalloc mascara"), dB(n, "cudaMalloc mascara");
    verificarCUDA(cudaMemcpy(dPlaca.get(), placa.pixels.data(), n, cudaMemcpyHostToDevice), "copia placa");
    verificarCUDA(cudaMemcpy(dRef.get(), referencia.pixels.data(), n, cudaMemcpyHostToDevice), "copia referencia");

    verificarCUDA(cudaEventRecord(antesKernels.e), "cudaEventRecord");
    emu::launch(dim3((n + 255) / 256), dim3(256), [&]{ diferencaLimiar(dPlaca.get(), dRef.get(), dA.get(), n, p.limiar); });
    verificarCUDA(cudaGetLastError(), "diferencaLimiar");
    const dim3 bloco(16, 16), grade((L + 15) / 16, (A + 15) / 16);
    emu::launch(dim3(grade), dim3(bloco), [&]{ dilatarLinhas(dA.get(), dB.get(), L, A, p.raio); });
    verificarCUDA(cudaGetLastError(), "dilatarLinhas");
    emu::launch(dim3(grade), dim3(bloco), [&]{ dilatarColunas(dB.get(), dA.get(), L, A, p.raio); });
    verificarCUDA(cudaGetLastError(), "dilatarColunas");
    verificarCUDA(cudaEventRecord(depoisKernels.e), "cudaEventRecord");

    std::vector<std::uint8_t> mascara(n);
    verificarCUDA(cudaMemcpy(mascara.data(), dA.get(), n, cudaMemcpyDeviceToHost), "copia mascara");
    verificarCUDA(cudaEventRecord(fim.e), "cudaEventRecord");
    verificarCUDA(cudaEventSynchronize(fim.e), "cudaEventSynchronize");

    if (tempos) {
        verificarCUDA(cudaEventElapsedTime(&tempos->kernelsMs, antesKernels.e, depoisKernels.e), "tempo");
        verificarCUDA(cudaEventElapsedTime(&tempos->totalMs, inicio.e, fim.e), "tempo");
    }
    return mascara;
}
