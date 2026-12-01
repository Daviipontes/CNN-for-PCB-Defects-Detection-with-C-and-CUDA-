#ifndef DETECCAO_AUMENTO_H
#define DETECCAO_AUMENTO_H

#include "deteccao/arquivos.h"

// Aumento de dados para o treino: cada amostra vira 8 (as simetrias do quadrado: transpor e
// espelhar na horizontal/vertical). A caixa do alvo e transformada junto; p e a classe nao mudam.
// Os defeitos nao tem orientacao preferida, e o treino sem aumento decorava as amostras.
Amostras aumentarSimetrias(const Amostras& a);

#endif
