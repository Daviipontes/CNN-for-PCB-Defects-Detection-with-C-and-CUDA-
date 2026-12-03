#ifndef AVALIACAO_H
#define AVALIACAO_H

#include "dataset/dados.h"

#include <iosfwd>
#include <string>
#include <vector>

// argmax de cada linha das saidas [amostras x classes]
std::vector<int> classesPrevistas(const std::vector<float>& saidas, int classes);

// entre 0 e 1
double acuracia(const std::vector<int>& previstas, const std::vector<int>& reais);

// matriz de confusao [classes x classes], linha = real, coluna = prevista
std::vector<int> matrizConfusao(const std::vector<int>& previstas, const std::vector<int>& reais, int classes);

// imprime a matriz com o nome das classes e o recall de cada uma
void imprimirMatrizConfusao(std::ostream& saida, const std::vector<int>& confusao,
                            const std::vector<std::string>& nomes);

// grava "indice,classe_real,classe_prevista" por amostra, lanca runtime_error se der ruim
void gravarPrevisoes(const std::string& caminho, const std::vector<int>& previstas,
                     const std::vector<int>& reais, const std::vector<std::string>& nomes);

#endif
