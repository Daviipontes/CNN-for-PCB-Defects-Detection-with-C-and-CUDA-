#ifndef DETECCAO_POSPROCESSAMENTO_H
#define DETECCAO_POSPROCESSAMENTO_H

#include "dataset/xml_pcb.h"
#include "deteccao/janela.h"

#include <vector>

struct Deteccao {
    Caixa caixa;      // pixels da placa
    int classe;
    float confianca;  // p x probabilidade da classe, como no YOLO
};

float iou(const Caixa& a, const Caixa& b);

// Converte a saida da rede ([janelas x SAIDAS], ver janela.h) em deteccoes na placa.
// A rede e treinada com MSE (saida linear): p e cortado em [0, 1] e as pontuacoes negativas
// das classes viram 0 antes de normalizar.
std::vector<Deteccao> decodificarSaidas(const std::vector<float>& saidas, const std::vector<Janela>& janelas,
                                        int largura, int altura);

std::vector<Deteccao> filtrarConfianca(const std::vector<Deteccao>& d, float minima);

// Supressao de nao maximos sem separar por classe: a dilatacao pode dividir um defeito em
// candidatos vizinhos que a rede classifica de forma diferente.
std::vector<Deteccao> nms(std::vector<Deteccao> d, float iouMaximo);

// Casamento guloso (maior confianca primeiro) com as caixas anotadas, IoU >= iouMinimo.
struct Avaliacao {
    int anotados = 0, detectados = 0;
    int localizados = 0;        // deteccoes casadas com uma caixa anotada
    int classeCorreta = 0;      // ... e com a classe certa
    void somar(const Avaliacao& o);
};
Avaliacao avaliar(const std::vector<Deteccao>& d, const std::vector<Caixa>& anotadas, int classeAnotada,
                  float iouMinimo);

#endif
