#ifndef DATASET_DATASET_PCB_H
#define DATASET_DATASET_PCB_H

#include "dataset/dados.h"

#include <string>
#include <vector>

// Le o archive.zip sem extrair (ou a pasta ja extraida). Cada <bndbox> vira uma amostra (ver
// recortesDaImagem) e a classe e a pasta em Annotations/. A divisao treino/teste e por imagem,
// estratificada por classe: defeitos da mesma foto nunca aparecem nos dois conjuntos.
struct DatasetPCB {
    Dados treino, teste;
    std::vector<std::string> classes;  // nome de cada classe (indice = rotulo)
};

DatasetPCB carregarPCB(const std::string& caminhoZip, int lado = 32,
                       float fracaoTeste = 0.2f, unsigned semente = 42);

#endif
