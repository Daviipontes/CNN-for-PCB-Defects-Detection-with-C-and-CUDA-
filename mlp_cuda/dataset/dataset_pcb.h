#ifndef DATASET_DATASET_PCB_H
#define DATASET_DATASET_PCB_H

#include "dataset/dados.h"

#include <string>
#include <vector>

// le o archive.zip sem extrair (ou a pasta ja extraida). cada <bndbox> vira uma amostra e a classe é a pasta.
// divisao treino/teste por imagem e estratificada por classe, defeitos da mesma foto nunca caem nos dois conjuntos
struct DatasetPCB {
    Dados treino, teste;
    std::vector<std::string> classes;  // nome de cada classe (indice = rotulo)
};

DatasetPCB carregarPCB(const std::string& caminhoZip, int lado = 32,
                       float fracaoTeste = 0.2f, unsigned semente = 42);

#endif
