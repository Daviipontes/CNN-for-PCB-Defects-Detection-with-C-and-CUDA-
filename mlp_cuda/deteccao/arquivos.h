#ifndef DETECCAO_ARQUIVOS_H
#define DETECCAO_ARQUIVOS_H

#include "processamento.h"

#include <cstdint>
#include <string>
#include <vector>

// Amostras de treino do detector: recortes reduzidos (bytes) e alvos [n x SAIDAS].
// Geradas na CPU a partir do archive.zip (gerar_amostras); o treino so precisa deste arquivo.
struct Amostras {
    int n = 0;
    std::vector<std::uint8_t> recortes;  // [n x LADO_RECORTE^2]
    std::vector<float> alvos;            // [n x SAIDAS]
};

void salvarAmostras(const std::string& caminho, const Amostras& a);
Amostras carregarAmostras(const std::string& caminho);

// Entradas da rede (padronizadas) a partir dos recortes.
std::vector<float> entradasDaRede(const Amostras& a);

void salvarModelo(const std::string& caminho, const ModeloMLP& m);
ModeloMLP carregarModelo(const std::string& caminho);

#endif
