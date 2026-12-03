#ifndef GPU_ATIVACOES_CUH
#define GPU_ATIVACOES_CUH

// Codigo de dispositivo: inclua apenas em arquivos .cu.

#include "processamento.h"

#include <cuda_runtime.h>

__device__ __forceinline__ float ativar(float x, Ativacao a) {
    switch (a) {
        case Ativacao::Sigmoide: return 1.0f / (1.0f + expf(-x));
        case Ativacao::Tanh:     return tanhf(x);
        case Ativacao::ReLU:     return x > 0.0f ? x : 0.0f;
        default:                 return x;
    }
}

// Derivada em funcao da saida y = f(z): o backward so precisa das ativacoes ja guardadas,
// sem um buffer extra para z.
__device__ __forceinline__ float derivadaPelaSaida(float y, Ativacao a) {
    switch (a) {
        case Ativacao::Sigmoide: return y * (1.0f - y);
        case Ativacao::Tanh:     return 1.0f - y * y;
        case Ativacao::ReLU:     return y > 0.0f ? 1.0f : 0.0f;
        default:                 return 1.0f;
    }
}

#endif
