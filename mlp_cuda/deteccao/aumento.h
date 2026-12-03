#ifndef DETECCAO_AUMENTO_H
#define DETECCAO_AUMENTO_H

#include "deteccao/arquivos.h"

// aumento de dados: cada amostra vira 8 (simetrias do quadrado: transpor e espelhar h/v). a caixa do alvo
// transforma junto, p e classe nao mudam. defeito nao tem orientacao preferida e sem aumento o treino decorava as amostras
Amostras aumentarSimetrias(const Amostras& a);

#endif
