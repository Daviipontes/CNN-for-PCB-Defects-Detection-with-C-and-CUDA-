#ifndef PROCESSAMENTO_H
#define PROCESSAMENTO_H

#include <vector>

// Fronteira entre o codigo da CPU e o da GPU: nenhum tipo CUDA aparece aqui, entao main.cpp
// compila com g++. Matrizes sao guardadas linha a linha em std::vector<float>.
//   entradas: [amostras x camadas.front()]
//   alvos:    [amostras x camadas.back()]

// Funcao de ativacao das camadas ocultas. A camada de saida e sempre linear
// (identidade), o adequado para regressao.
enum class Ativacao { Identidade, Sigmoide, Tanh, ReLU };

enum class Otimizador { SGD, Adam };

// Os parametros ficam na CPU entre as chamadas; treinarMLP e preverMLP copiam para a GPU.
struct ModeloMLP {
    std::vector<int> camadas;       // unidades por camada, ex.: {1, 8, 8, 8, 1}
    Ativacao ativacao;
    std::vector<float> parametros;  // [W0 b0 W1 b1 ...]; cada W e [entradas x saidas]
};

struct ConfiguracaoTreino {
    int epocas = 300;
    int tamanhoLote = 16;
    float taxaAprendizado = 0.01f;
    Otimizador otimizador = Otimizador::Adam;
    unsigned semente = 42;  // so a ordem dos lotes; os pesos iniciais vem de criarMLP
};

// Cria o contexto CUDA (o primeiro acesso a GPU e lento). Chamar antes de medir tempos.
void inicializarCUDA();

// Cria a rede com pesos aleatorios (inicializacao He/LeCun) e vieses zerados.
ModeloMLP criarMLP(const std::vector<int>& camadas, Ativacao ativacao, unsigned semente);

// Treina o modelo na GPU (MSE). Devolve a perda media de cada epoca.
std::vector<float> treinarMLP(ModeloMLP& modelo,
                              const std::vector<float>& entradas,
                              const std::vector<float>& alvos,
                              const ConfiguracaoTreino& config);

// Calcula as saidas da rede para cada amostra: [amostras x camadas.back()].
std::vector<float> preverMLP(const ModeloMLP& modelo,
                             const std::vector<float>& entradas);

#endif
