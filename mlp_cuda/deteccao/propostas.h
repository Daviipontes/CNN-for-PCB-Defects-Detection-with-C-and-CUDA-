#ifndef DETECCAO_PROPOSTAS_H
#define DETECCAO_PROPOSTAS_H

#include "dataset/xml_pcb.h"
#include "deteccao/janela.h"

#include <cstdint>
#include <vector>

// candidatos: pixels onde a placa difere da referencia sem defeito (pcb_used), as placas ja tao alinhadas pixel a pixel
// 1) |placa - referencia| > limiar  2) dilatacao quadrada (junta pedacos do mesmo defeito)
// 3) componentes conectados com area >= minima viram caixa. no dataset pega 98% dos defeitos com ~0,3 candidato falso por placa
struct ParametrosPropostas {
    int limiar = 18;
    int raio = 10;  // dilatacao de (2*raio+1) x (2*raio+1)
    // um pixel isolado vira exatamente (2*raio+1)^2 pixels, entao o filtro joga fora pixel solto.
    // calculado pro raio padrao, se mudar o raio ajusta junto
    int areaMinima = (2 * raio + 1) * (2 * raio + 1) + 20;
};

// mascara 0/1 [altura x largura], as duas imagens tem q ter o mesmo tamanho
std::vector<std::uint8_t> mascaraCPU(const ImagemCinza& placa, const ImagemCinza& referencia,
                                     const ParametrosPropostas& p);

// mesma mascara so q na gpu (propostas_gpu.cu)
struct TemposGPU { float kernelsMs = 0, totalMs = 0; };  // total conta alocacao e copias
std::vector<std::uint8_t> mascaraGPU(const ImagemCinza& placa, const ImagemCinza& referencia,
                                     const ParametrosPropostas& p, TemposGPU* tempos = nullptr);

// caixas dos componentes conectados (vizinhanca 8) com area >= minima
std::vector<Caixa> componentes(const std::vector<std::uint8_t>& mascara, int largura, int altura,
                               int areaMinima);

#endif
