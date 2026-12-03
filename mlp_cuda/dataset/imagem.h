#ifndef DATASET_IMAGEM_H
#define DATASET_IMAGEM_H

#include "dataset/xml_pcb.h"

#include <cstdint>
#include <string>
#include <vector>

// decodifica jpeg/png da memoria em cinza e devolve um recorte por caixa: janela quadrada centrada com o dobro
// do tamanho (pra ter contexto), reduzida pra lado x lado e padronizada (media 0, desvio 1).
// 'nome' so aparece na msg de erro, lanca runtime_error se nao decodificar
std::vector<std::vector<float>> recortesDaImagem(const std::vector<std::uint8_t>& arquivo,
                                                 const std::vector<Caixa>& caixas, int lado,
                                                 const std::string& nome);

#endif
