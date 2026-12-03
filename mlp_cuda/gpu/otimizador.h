#ifndef GPU_OTIMIZADOR_H
#define GPU_OTIMIZADOR_H

#include "processamento.h"

// um passo do otimizador na gpu nos 'n' parametros, todos num buffer so entao um lancamento atualiza a rede toda.
// 'p' = parametros, 'g' = gradientes, 'm' e 'v' = estado (sgd so usa 'm' como velocidade).
// 'passo' comeca em 1 (correcao de vies do adam). lanca runtime_error se o kernel falhar
void passoOtimizador(Otimizador tipo, float* p, float* m, float* v, const float* g,
                     int n, float taxa, int passo);

#endif
