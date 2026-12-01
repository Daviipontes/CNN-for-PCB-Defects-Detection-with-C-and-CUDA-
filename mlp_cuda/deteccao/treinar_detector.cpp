#include "deteccao/arquivos.h"
#include "deteccao/aumento.h"
#include "deteccao/janela.h"
#include "deteccao/posprocessamento.h"
#include "processamento.h"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

// Treina o MLP do detector na GPU com as amostras de gerar_amostras e grava modelo_detector.bin.
// Uso: ./treinar_detector [pasta_amostras=.] [epocas=30] [tamanho_lote=32]
// Mesma rede e mesmo treino do classificador; so a saida muda: 6 classes -> 11 valores (janela.h).

namespace {

int lerInteiro(const char* texto, const char* nome) {
    try {
        size_t lidos = 0;
        const int valor = std::stoi(texto, &lidos);
        if (lidos == std::string(texto).size()) return valor;
    } catch (const std::exception&) {}
    throw std::runtime_error(std::string(nome) + " deve ser um numero inteiro: " + texto);
}

// IoU entre caixas (xc, yc, w, h) relativas a janela, sem cortar nas bordas da janela.
float iouRelativo(const float* a, const float* b) {
    const float iw = std::min(a[0] + a[2] / 2, b[0] + b[2] / 2) - std::max(a[0] - a[2] / 2, b[0] - b[2] / 2);
    const float ih = std::min(a[1] + a[3] / 2, b[1] + b[3] / 2) - std::max(a[1] - a[3] / 2, b[1] - b[3] / 2);
    if (iw <= 0 || ih <= 0 || a[2] <= 0 || a[3] <= 0) return 0.0f;
    const float inter = iw * ih;
    return inter / (a[2] * a[3] + b[2] * b[3] - inter);
}

void avaliarAmostras(const char* nome, const std::vector<float>& saidas, const Amostras& a) {
    int positivas = 0, acertosP = 0, acertosClasse = 0;
    double somaIou = 0.0;
    for (int i = 0; i < a.n; ++i) {
        const float* s = &saidas[static_cast<size_t>(i) * SAIDAS];
        const float* y = &a.alvos[static_cast<size_t>(i) * SAIDAS];
        const bool defeito = y[0] > 0.5f;
        acertosP += (s[0] > 0.5f) == defeito;
        if (!defeito) continue;
        ++positivas;
        int prevista = 0, real = 0;
        for (int c = 1; c < CLASSES; ++c) {
            if (s[1 + c] > s[1 + prevista]) prevista = c;
            if (y[1 + c] > y[1 + real]) real = c;
        }
        acertosClasse += prevista == real;
        somaIou += iouRelativo(s + 1 + CLASSES, y + 1 + CLASSES);
    }
    if (a.n == 0 || positivas == 0) {
        std::cout << nome << ": sem amostras com defeito para avaliar\n";
        return;
    }
    std::cout << std::fixed << std::setprecision(2) << nome << ": "
              << "acerto de p " << 100.0 * acertosP / a.n << "% | "
              << "classe " << 100.0 * acertosClasse / positivas << "% | "
              << "IoU medio da caixa " << somaIou / positivas << " (" << positivas << " defeitos)\n"
              << std::defaultfloat;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 4) {
        std::cerr << "Uso: " << argv[0] << " [pasta_amostras] [epocas] [tamanho_lote]\n";
        return 1;
    }
    try {
        const std::string pasta = argc >= 2 ? std::string(argv[1]) + "/" : "";
        ConfiguracaoTreino config;
        config.epocas = argc >= 3 ? lerInteiro(argv[2], "epocas") : 30;
        config.tamanhoLote = argc >= 4 ? lerInteiro(argv[3], "tamanho_lote") : 32;
        config.taxaAprendizado = 0.001f;
        if (config.epocas < 1 || config.tamanhoLote < 1) throw std::runtime_error("Epocas e lote devem ser >= 1");

        const Amostras treino = carregarAmostras(pasta + "amostras_treino.bin");
        const Amostras teste = carregarAmostras(pasta + "amostras_teste.bin");
        const Amostras aumentado = aumentarSimetrias(treino);
        std::cout << "Treino: " << treino.n << " amostras (" << aumentado.n << " com as simetrias) | Teste: "
                  << teste.n << " amostras\n";
        const std::vector<float> entradasTreino = entradasDaRede(treino);
        const std::vector<float> entradasTeste = entradasDaRede(teste);

        ModeloMLP modelo = criarMLP({LADO_RECORTE * LADO_RECORTE, 128, 64, SAIDAS}, Ativacao::Tanh, 42);
        inicializarCUDA();
        const auto inicio = std::chrono::steady_clock::now();
        const std::vector<float> perdas = treinarMLP(modelo, entradasDaRede(aumentado), aumentado.alvos, config);
        const double segundos = std::chrono::duration<double>(std::chrono::steady_clock::now() - inicio).count();

        const int intervalo = config.epocas >= 10 ? config.epocas / 10 : 1;
        for (int e = intervalo; e <= config.epocas; e += intervalo)
            std::cout << "Epoca " << e << " - perda (MSE): " << perdas[e - 1] << '\n';

        avaliarAmostras("Treino", preverMLP(modelo, entradasTreino), treino);
        avaliarAmostras("Teste ", preverMLP(modelo, entradasTeste), teste);

        salvarModelo(pasta + "modelo_detector.bin", modelo);
        std::cout << "Tempo de treino: " << segundos << " s\nArquivo gerado: " << pasta << "modelo_detector.bin\n";
    } catch (const std::exception& e) {
        std::cerr << "Erro: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
