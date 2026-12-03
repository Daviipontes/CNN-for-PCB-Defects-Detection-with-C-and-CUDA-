#ifndef GPU_REDE_H
#define GPU_REDE_H

#include "gpu/cuda_util.h"
#include "processamento.h"

#include <vector>

// posicao de cada w e b no vetor unico de parametros [w0 b0 w1 b1 ...]
struct Deslocamentos {
    std::vector<size_t> W, b;
    size_t total = 0;
};

Deslocamentos calcularDeslocamentos(const std::vector<int>& camadas);

// buffers de ativacao pra lotes de ate 'lote' amostras.
// ativacoes[l] = saida da camada l, [lote x camadas[l]]; ativacoes[0] é a entrada
struct AtivacoesGPU {
    std::vector<MemoriaGPU<float>> ativacoes;
    AtivacoesGPU(const std::vector<int>& camadas, int lote);
};

// forward pra 'linhas' amostras ja copiadas em ativacoes[0]:
//   a[l+1] = f(a[l] * w[l] + b[l])   -> um gemm por camada
// 'parametros' ta na gpu, a ultima camada é sempre linear
void propagar(const std::vector<int>& camadas, Ativacao ativacao, const Deslocamentos& d,
              const float* parametros, AtivacoesGPU& rede, int linhas);

// lancam runtime_error com a causa
void validarModelo(const ModeloMLP& modelo);
int contarAmostras(const std::vector<float>& dados, int porAmostra, const char* nome);

#endif
