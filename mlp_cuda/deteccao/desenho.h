#ifndef DETECCAO_DESENHO_H
#define DETECCAO_DESENHO_H

#include "deteccao/posprocessamento.h"

#include <string>
#include <vector>

// desenha cada deteccao (retangulo + "classe confianca", uma cor por classe) na imagem colorida e grava em 'saida'.
// unico modulo q usa opencv
void desenharDeteccoes(const std::string& imagem, const std::vector<Deteccao>& deteccoes,
                       const std::string& saida);

#endif
