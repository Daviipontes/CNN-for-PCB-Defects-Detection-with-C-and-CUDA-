#ifndef PROCESSAMENTO_H
#define PROCESSAMENTO_H

#include <vector>

// fronteira cpu/gpu: nenhum tipo cuda aparece aqui entao o main.cpp compila com g++.
// matrizes linha a linha em std::vector<float>:
//   entradas: [amostras x camadas.front()]
//   alvos:    [amostras x camadas.back()]

// ativacao das camadas ocultas, a saida é sempre linear (identidade), bom pra regressao
enum class Ativacao { Identidade, Sigmoide, Tanh, ReLU };

enum class Otimizador { SGD, Adam };

// parametros ficam na cpu entre as chamadas, o treino e a previsao copiam pra gpu
struct ModeloMLP {
    std::vector<int> camadas;       // unidades por camada, ex: {1, 8, 8, 8, 1}
    Ativacao ativacao;
    std::vector<float> parametros;  // [w0 b0 w1 b1 ...], cada w é [entradas x saidas]
};

struct ConfiguracaoTreino {
    int epocas = 300;
    int tamanhoLote = 16;
    float taxaAprendizado = 0.01f;
    Otimizador otimizador = Otimizador::Adam;
    unsigned semente = 42;  // so a ordem dos lotes, os pesos iniciais vem da criacao da rede
};

// cria o contexto cuda (1o acesso a gpu demora), chama antes de medir tempo
void inicializarCUDA();

// cria a rede com pesos aleatorios (he/lecun) e vies zerado
ModeloMLP criarMLP(const std::vector<int>& camadas, Ativacao ativacao, unsigned semente);

// treina na gpu (mse) e devolve a perda media de cada epoca
std::vector<float> treinarMLP(ModeloMLP& modelo,
                              const std::vector<float>& entradas,
                              const std::vector<float>& alvos,
                              const ConfiguracaoTreino& config);

// saidas da rede pra cada amostra: [amostras x camadas.back()]
std::vector<float> preverMLP(const ModeloMLP& modelo,
                             const std::vector<float>& entradas);

#endif
