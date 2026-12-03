#ifndef DATASET_ZIP_READER_H
#define DATASET_ZIP_READER_H

#include <cstdint>
#include <fstream>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

// Le entradas de um .zip sob demanda (o archive.zip tem ~2 GB: nada e carregado por inteiro).
// Suporta os metodos "armazenado" e "deflate" e o campo extra zip64 das entradas.
// Se o caminho for uma pasta, le os arquivos dela com os mesmos nomes relativos.
class LeitorZip {
public:
    // Lanca std::runtime_error se o arquivo nao for um zip valido.
    explicit LeitorZip(const std::string& caminho);

    // Somente arquivos; entradas de diretorio ficam de fora.
    std::vector<std::string> nomes() const;

    std::vector<std::uint8_t> ler(const std::string& nome);

private:
    struct Entrada {
        std::uint16_t metodo;
        std::uint64_t tamComprimido, tamOriginal, deslocamento;
    };
    std::ifstream arquivo;
    std::filesystem::path pasta;
    std::map<std::string, Entrada> entradas;

    void lerBytes(std::uint64_t posicao, void* destino, size_t n);
    void lerDiretorioCentral();
};

#endif
