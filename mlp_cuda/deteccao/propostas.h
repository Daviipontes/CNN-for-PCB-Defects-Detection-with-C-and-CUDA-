#ifndef DETECCAO_PROPOSTAS_H
#define DETECCAO_PROPOSTAS_H

#include "dataset/xml_pcb.h"
#include "deteccao/janela.h"

#include <cstdint>
#include <vector>

// Candidatos a defeito: pixels em que a placa difere da referencia sem defeito (PCB_USED).
// As placas do dataset estao alinhadas pixel a pixel com a referencia.
// 1) |placa - referencia| > limiar   2) dilatacao quadrada (junta pedacos do mesmo defeito)
// 3) componentes conectados com area >= areaMinima viram caixas.
// Valores medidos no dataset: cobrem 98% dos defeitos com ~0,3 candidato falso por placa.
struct ParametrosPropostas {
    int limiar = 18;
    int raio = 10;  // dilatacao de (2*raio+1) x (2*raio+1)
    // Um pixel isolado vira exatamente (2*raio+1)^2 pixels: o filtro descarta pixels soltos.
    // Calculado com o raio padrao; ajuste junto se mudar o raio.
    int areaMinima = (2 * raio + 1) * (2 * raio + 1) + 20;
};

// Mascara 0/1 [altura x largura]. As duas imagens precisam ter o mesmo tamanho.
std::vector<std::uint8_t> mascaraCPU(const ImagemCinza& placa, const ImagemCinza& referencia,
                                     const ParametrosPropostas& p);

// Mesma mascara calculada na GPU (deteccao/propostas_gpu.cu).
struct TemposGPU { float kernelsMs = 0, totalMs = 0; };  // total inclui alocacao e copias
std::vector<std::uint8_t> mascaraGPU(const ImagemCinza& placa, const ImagemCinza& referencia,
                                     const ParametrosPropostas& p, TemposGPU* tempos = nullptr);

// Caixas dos componentes conectados (vizinhanca 8) com area >= areaMinima.
std::vector<Caixa> componentes(const std::vector<std::uint8_t>& mascara, int largura, int altura,
                               int areaMinima);

#endif
