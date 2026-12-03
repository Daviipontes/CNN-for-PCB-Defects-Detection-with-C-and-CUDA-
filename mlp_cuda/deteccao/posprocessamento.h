#ifndef DETECCAO_POSPROCESSAMENTO_H
#define DETECCAO_POSPROCESSAMENTO_H

#include "dataset/xml_pcb.h"
#include "deteccao/janela.h"

#include <vector>

struct Deteccao {
    Caixa caixa;      // pixels da placa
    int classe;
    float confianca;  // p x prob da classe, igual o yolo
};

float iou(const Caixa& a, const Caixa& b);

// converte a saida da rede ([janelas x saidas]) em deteccoes na placa. a rede é treinada com mse (saida linear),
// entao p é cortado em [0, 1] e pontuacao negativa de classe vira 0 antes de normalizar
std::vector<Deteccao> decodificarSaidas(const std::vector<float>& saidas, const std::vector<Janela>& janelas,
                                        int largura, int altura);

std::vector<Deteccao> filtrarConfianca(const std::vector<Deteccao>& d, float minima);

// nms sem separar classe: a dilatacao pode quebrar um defeito em candidatos vizinhos q a rede classifica diferente
std::vector<Deteccao> nms(std::vector<Deteccao> d, float iouMaximo);

// casamento guloso (maior confianca primeiro) com as caixas anotadas, iou >= minimo
struct Avaliacao {
    int anotados = 0, detectados = 0;
    int localizados = 0;        // deteccoes casadas com caixa anotada
    int classeCorreta = 0;      // ... e com a classe certa
    void somar(const Avaliacao& o);
};
Avaliacao avaliar(const std::vector<Deteccao>& d, const std::vector<Caixa>& anotadas, int classeAnotada,
                  float iouMinimo);

#endif
