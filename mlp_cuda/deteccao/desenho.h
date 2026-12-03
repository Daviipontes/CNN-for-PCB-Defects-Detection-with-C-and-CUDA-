#ifndef DETECCAO_DESENHO_H
#define DETECCAO_DESENHO_H

#include "deteccao/posprocessamento.h"

#include <string>
#include <vector>

// Desenha cada deteccao (retangulo + "classe confianca", uma cor por classe) sobre a imagem
// colorida e grava em 'saida'. Unico modulo que usa OpenCV.
void desenharDeteccoes(const std::string& imagem, const std::vector<Deteccao>& deteccoes,
                       const std::string& saida);

#endif
