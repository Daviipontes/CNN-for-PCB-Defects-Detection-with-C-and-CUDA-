#ifndef GPU_GEMM_H
#define GPU_GEMM_H

#include "processamento.h"

// o q fazer com cada elemento de c depois da multiplicacao (epilogo)
enum class Epilogo {
    Nenhum,             // c = soma
    ViesAtivacao,       // c = f(soma + vies[coluna])          -> forward
    GradienteAtivacao   // c = soma * f'(aux[linha, coluna])   -> backward (aux = saida da camada)
};

// c[m x n] = op(a) * op(b) na gpu (ponteiros ja na gpu), matrizes linha a linha:
//   sem transpor a: a guardada m x k     transpondo a: a guardada k x m
//   sem transpor b: b guardada k x n     transpondo b: b guardada n x k
// as versoes transpostas fazem a^t * dz e dz * w^t sem copiar matriz nenhuma.
// 'vies' so é usado no epilogo de ativacao e 'aux' so no de gradiente. lanca runtime_error se o kernel falhar
void gemm(const float* A, const float* B, float* C, int M, int N, int K,
          bool transpA, bool transpB, Epilogo epilogo,
          const float* vies, const float* aux, Ativacao ativacao);

#endif
