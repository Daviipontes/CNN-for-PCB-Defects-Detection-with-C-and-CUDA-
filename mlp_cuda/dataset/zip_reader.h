#ifndef DATASET_ZIP_READER_H
#define DATASET_ZIP_READER_H

#include <cstdint>
#include <fstream>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

// le entradas do .zip sob demanda (o archive.zip tem ~2 gb, nada carrega inteiro). suporta armazenado, deflate e zip64.
// se o caminho for uma pasta le os arquivos dela com os mesmos nomes relativos
class LeitorZip {
public:
    // lanca runtime_error se nao for zip valido
    explicit LeitorZip(const std::string& caminho);

    // so arquivos, diretorios ficam de fora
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
