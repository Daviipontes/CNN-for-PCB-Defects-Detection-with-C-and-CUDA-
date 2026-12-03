#ifndef DETECCAO_JANELA_H
#define DETECCAO_JANELA_H

#include "dataset/xml_pcb.h"

#include <cstdint>
#include <string>
#include <vector>

// imagem em cinza, 1 byte por pixel, linha a linha
struct ImagemCinza {
    int largura = 0, altura = 0;
    std::vector<std::uint8_t> pixels;
};

// decodifica jpeg/png da memoria, 'nome' so aparece no erro
ImagemCinza decodificarCinza(const std::vector<std::uint8_t>& arquivo, const std::string& nome);

std::vector<std::uint8_t> lerArquivo(const std::string& caminho);

// janela quadrada [x0, x0+lado) x [y0, y0+lado) da imagem
struct Janela { int x0, y0, lado; };

// mesma regra do classificador: lado = max(2 x maior lado da caixa, 64), centrada na caixa e empurrada pra
// caber na imagem. usada no treino e na deteccao
Janela janelaDaCaixa(const Caixa& c, int largura, int altura);

// reduz a janela pra lado x lado pela media dos blocos (0..255). em bytes o arquivo de amostras fica 4x menor
// e a deteccao usa a mesma funcao
void reduzirJanela(const ImagemCinza& img, const Janela& j, int lado, std::uint8_t* saida);

// converte n bytes em floats com media 0 e desvio 1 (entrada da rede)
void padronizar(const std::uint8_t* recorte, int n, float* saida);

// saida da rede por janela: [p, pontuacao de cada classe..., xc, yc, w, h]. p = tem defeito,
// caixa relativa a janela: centro e tamanho em fracoes do lado
constexpr int CLASSES = 6;
constexpr int SAIDAS = 1 + CLASSES + 4;
constexpr int LADO_RECORTE = 32;

// mesma ordem do classificador: pastas de anotacao em ordem alfabetica
inline const char* const NOMES_CLASSES[CLASSES] = {"Missing_hole", "Mouse_bite", "Open_circuit",
                                                   "Short", "Spur", "Spurious_copper"};

void codificarCaixa(const Caixa& c, const Janela& j, float* xcYcWh);
Caixa decodificarCaixa(const float* xcYcWh, const Janela& j, int largura, int altura);

#endif
