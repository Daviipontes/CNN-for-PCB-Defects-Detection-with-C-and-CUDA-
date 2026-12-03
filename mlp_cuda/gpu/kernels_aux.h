#ifndef GPU_KERNELS_AUX_H
#define GPU_KERNELS_AUX_H

// kernels auxiliares do treino. ponteiros todos na gpu e tudo lanca runtime_error se o kernel falhar

// saida[c] = soma das linhas de x na coluna c (gradiente do vies). x: [linhas x colunas]
void somaColunas(const float* X, float* saida, int linhas, int colunas);

// perda mse junto com o gradeinte da saida (saida linear):
//   delta = 2 * (previsto - alvo) / n
// e soma os erros quadraticos em *somaerros (zera antes da 1a chamada)
void perdaMSE(const float* previsto, const float* alvo, float* delta, int n, float* somaErros);

// destino[r, :] = origem[indices[r], :] (monta o lote embaralhado direto na gpu)
void reunirLinhas(const float* origem, const int* indices, float* destino, int linhas, int colunas);

#endif
