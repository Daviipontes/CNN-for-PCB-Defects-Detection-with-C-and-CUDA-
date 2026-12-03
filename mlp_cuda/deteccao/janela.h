#ifndef DETECCAO_JANELA_H
#define DETECCAO_JANELA_H

#include "dataset/xml_pcb.h"

#include <cstdint>
#include <string>
#include <vector>

// Imagem em tons de cinza, 1 byte por pixel, linha a linha.
struct ImagemCinza {
    int largura = 0, altura = 0;
    std::vector<std::uint8_t> pixels;
};

// Decodifica JPEG/PNG da memoria. 'nome' so aparece na mensagem de erro.
ImagemCinza decodificarCinza(const std::vector<std::uint8_t>& arquivo, const std::string& nome);

std::vector<std::uint8_t> lerArquivo(const std::string& caminho);

// Janela quadrada [x0, x0+lado) x [y0, y0+lado) da imagem.
struct Janela { int x0, y0, lado; };

// Mesma regra do classificador (dataset/imagem.cpp): lado = max(2 x maior lado da caixa, 64),
// centrada na caixa e deslocada para caber na imagem. Usada no treino e na deteccao.
Janela janelaDaCaixa(const Caixa& c, int largura, int altura);

// Reduz a janela para lado x lado pela media dos blocos (arredondada para 0..255).
// Guardar em bytes deixa o arquivo de amostras 4x menor; a deteccao usa a mesma funcao.
void reduzirJanela(const ImagemCinza& img, const Janela& j, int lado, std::uint8_t* saida);

// Converte n bytes em floats com media 0 e desvio 1 (entrada da rede).
void padronizar(const std::uint8_t* recorte, int n, float* saida);

// Saida da rede para cada janela: [p, pontuacao de cada classe..., xc, yc, w, h].
// p = existe defeito; caixa relativa a janela: centro (xc, yc) e tamanho (w, h) em fracoes do lado.
constexpr int CLASSES = 6;
constexpr int SAIDAS = 1 + CLASSES + 4;
constexpr int LADO_RECORTE = 32;

// Mesma ordem do classificador: pastas de Annotations/ em ordem alfabetica.
inline const char* const NOMES_CLASSES[CLASSES] = {"Missing_hole", "Mouse_bite", "Open_circuit",
                                                   "Short", "Spur", "Spurious_copper"};

void codificarCaixa(const Caixa& c, const Janela& j, float* xcYcWh);
Caixa decodificarCaixa(const float* xcYcWh, const Janela& j, int largura, int altura);

#endif
