#ifndef DETECCAO_ARQUIVOS_H
#define DETECCAO_ARQUIVOS_H

#include "processamento.h"

#include <cstdint>
#include <string>
#include <vector>

// gerado na cpu pelo gerar_amostras, a maquina com gpu so precisa disso pra treinar
struct Amostras {
    int n = 0;
    std::vector<std::uint8_t> recortes;  // [n x lado_recorte^2]
    std::vector<float> alvos;            // [n x saidas]
};

void salvarAmostras(const std::string& caminho, const Amostras& a);
Amostras carregarAmostras(const std::string& caminho);

std::vector<float> entradasDaRede(const Amostras& a);

void salvarModelo(const std::string& caminho, const ModeloMLP& m);
ModeloMLP carregarModelo(const std::string& caminho);

#endif
