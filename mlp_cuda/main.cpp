#include "avaliacao.h"
#include "dataset/dataset_pcb.h"
#include "processamento.h"

#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static int lerInteiro(const char* texto, const char* nome) {
    try {
        size_t lidos = 0;
        const int valor = std::stoi(texto, &lidos);
        if (lidos == std::string(texto).size()) return valor;
    } catch (const std::exception&) {}
    throw std::runtime_error(std::string(nome) + " deve ser um numero inteiro: " + texto);
}

// Uso: ./mlp_cuda [arquivo_zip=../archive.zip] [epocas=100] [tamanho_lote=32]
// Grava as previsoes do conjunto de teste em ./saida.csv (nome fixo).
int main(int argc, char** argv) {
    if (argc > 4) {
        std::cerr << "Uso: " << argv[0] << " [arquivo_zip] [epocas] [tamanho_lote]\n";
        return 1;
    }

    try {
        const std::string caminhoZip = argc >= 2 ? argv[1] : "../archive.zip";
        ConfiguracaoTreino config;
        config.epocas = 100;
        config.tamanhoLote = 32;
        config.taxaAprendizado = 0.001f;
        if (argc >= 3) config.epocas = lerInteiro(argv[2], "epocas");
        if (argc == 4) config.tamanhoLote = lerInteiro(argv[3], "tamanho_lote");
        if (config.epocas < 1) throw std::runtime_error("O numero de epocas deve ser pelo menos 1");
        if (config.tamanhoLote < 1) throw std::runtime_error("O lote deve ter pelo menos 1 amostra");

        std::cout << "Lendo " << caminhoZip << " ...\n";
        const DatasetPCB dataset = carregarPCB(caminhoZip);
        const Dados& treino = dataset.treino;
        const Dados& teste = dataset.teste;
        std::cout << "Treino: " << treino.amostras << " amostras | Teste: " << teste.amostras
                  << " amostras | Entradas: " << treino.dimensao << " | Classes: " << treino.classes << '\n';

        // Saida linear treinada com MSE sobre alvos one-hot; a classe prevista e a maior saida.
        ModeloMLP modelo = criarMLP({treino.dimensao, 128, 64, treino.classes}, Ativacao::Tanh, 42);

        inicializarCUDA();
        const auto inicio = std::chrono::steady_clock::now();
        const std::vector<float> perdas = treinarMLP(modelo, treino.entradas, treino.alvos, config);

        const double segundos = std::chrono::duration<double>(std::chrono::steady_clock::now() - inicio).count();

        const int intervalo = config.epocas >= 10 ? config.epocas / 10 : 1;
        for (int e = intervalo; e <= config.epocas; e += intervalo)
            std::cout << "Epoca " << e << " - perda (MSE): " << perdas[e - 1] << '\n';

        const std::vector<int> previstoTreino = classesPrevistas(preverMLP(modelo, treino.entradas), treino.classes);
        const std::vector<int> previstoTeste = classesPrevistas(preverMLP(modelo, teste.entradas), teste.classes);

        std::cout << "\nMatriz de confusao (teste; linhas = real, colunas = previsto):\n";
        imprimirMatrizConfusao(std::cout, matrizConfusao(previstoTeste, teste.rotulos, teste.classes), dataset.classes);

        gravarPrevisoes("saida.csv", previstoTeste, teste.rotulos, dataset.classes);

        std::cout << "\nArquivo gerado: saida.csv\n"
                  << "Epocas: " << config.epocas << " | Lote: " << config.tamanhoLote << '\n'
                  << std::fixed << std::setprecision(2)
                  << "Acuracia no treino: " << 100.0 * acuracia(previstoTreino, treino.rotulos) << "%\n"
                  << "Acuracia no teste: " << 100.0 * acuracia(previstoTeste, teste.rotulos) << "%\n"
                  << std::defaultfloat
                  << "Tempo de treino: " << segundos << " s\n"
                  << "Taxa media: " << (segundos > 0 ? config.epocas * treino.amostras / segundos : 0)
                  << " amostras/s\n";
    } catch (const std::exception& e) {
        std::cerr << "Erro: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
