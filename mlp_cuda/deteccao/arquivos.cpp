#include "deteccao/arquivos.h"

#include "deteccao/janela.h"

#include <cstring>
#include <fstream>
#include <stdexcept>

// Formato: assinatura de 4 bytes, cabecalho int32 e dados brutos na ordem de bytes da CPU que
// gravou (little-endian em x86/ARM). Nao e portavel entre arquiteturas big-endian.

namespace {

constexpr int DIM = LADO_RECORTE * LADO_RECORTE;

template <typename T>
void escrever(std::ofstream& f, const T* dados, size_t n) {
    f.write(reinterpret_cast<const char*>(dados), static_cast<std::streamsize>(n * sizeof(T)));
}

template <typename T>
void ler(std::ifstream& f, T* dados, size_t n, const std::string& caminho) {
    if (!f.read(reinterpret_cast<char*>(dados), static_cast<std::streamsize>(n * sizeof(T))))
        throw std::runtime_error("Arquivo truncado: " + caminho);
}

std::ifstream abrirLeitura(const std::string& caminho, const char* assinatura) {
    std::ifstream f(caminho, std::ios::binary);
    if (!f) throw std::runtime_error("Nao foi possivel abrir " + caminho);
    char lida[4];
    ler(f, lida, 4, caminho);
    if (std::memcmp(lida, assinatura, 4) != 0) throw std::runtime_error("Formato invalido: " + caminho);
    return f;
}

std::ofstream abrirEscrita(const std::string& caminho, const char* assinatura) {
    std::ofstream f(caminho, std::ios::binary);
    if (!f) throw std::runtime_error("Nao foi possivel criar " + caminho);
    escrever(f, assinatura, 4);
    return f;
}

void fechar(std::ofstream& f, const std::string& caminho) {
    f.close();
    if (!f) throw std::runtime_error("Erro ao gravar " + caminho);
}

}  // namespace

void salvarAmostras(const std::string& caminho, const Amostras& a) {
    std::ofstream f = abrirEscrita(caminho, "PCBA");
    const std::int32_t cab[3] = {LADO_RECORTE, SAIDAS, a.n};
    escrever(f, cab, 3);
    escrever(f, a.recortes.data(), a.recortes.size());
    escrever(f, a.alvos.data(), a.alvos.size());
    fechar(f, caminho);
}

Amostras carregarAmostras(const std::string& caminho) {
    std::ifstream f = abrirLeitura(caminho, "PCBA");
    std::int32_t cab[3];
    ler(f, cab, 3, caminho);
    if (cab[0] != LADO_RECORTE || cab[1] != SAIDAS || cab[2] < 0)
        throw std::runtime_error("Amostras com dimensoes diferentes das do programa: " + caminho);
    Amostras a;
    a.n = cab[2];
    a.recortes.resize(static_cast<size_t>(a.n) * DIM);
    a.alvos.resize(static_cast<size_t>(a.n) * SAIDAS);
    ler(f, a.recortes.data(), a.recortes.size(), caminho);
    ler(f, a.alvos.data(), a.alvos.size(), caminho);
    return a;
}

std::vector<float> entradasDaRede(const Amostras& a) {
    std::vector<float> e(static_cast<size_t>(a.n) * DIM);
    for (int i = 0; i < a.n; ++i)
        padronizar(&a.recortes[static_cast<size_t>(i) * DIM], DIM, &e[static_cast<size_t>(i) * DIM]);
    return e;
}

void salvarModelo(const std::string& caminho, const ModeloMLP& m) {
    std::ofstream f = abrirEscrita(caminho, "PCBM");
    const std::int32_t cab[3] = {static_cast<std::int32_t>(m.camadas.size()), static_cast<std::int32_t>(m.ativacao),
                                 static_cast<std::int32_t>(m.parametros.size())};
    escrever(f, cab, 3);
    for (int c : m.camadas) {
        const std::int32_t v = c;
        escrever(f, &v, 1);
    }
    escrever(f, m.parametros.data(), m.parametros.size());
    fechar(f, caminho);
}

ModeloMLP carregarModelo(const std::string& caminho) {
    std::ifstream f = abrirLeitura(caminho, "PCBM");
    std::int32_t cab[3];
    ler(f, cab, 3, caminho);
    if (cab[0] < 2 || cab[0] > 64 || cab[1] < 0 || cab[1] > static_cast<int>(Ativacao::ReLU) || cab[2] < 0)
        throw std::runtime_error("Modelo invalido: " + caminho);
    ModeloMLP m;
    m.ativacao = static_cast<Ativacao>(cab[1]);
    std::vector<std::int32_t> camadas(cab[0]);
    ler(f, camadas.data(), camadas.size(), caminho);
    m.camadas.assign(camadas.begin(), camadas.end());
    m.parametros.resize(cab[2]);
    ler(f, m.parametros.data(), m.parametros.size(), caminho);
    if (m.camadas.front() != LADO_RECORTE * LADO_RECORTE || m.camadas.back() != SAIDAS)
        throw std::runtime_error("Modelo nao e do detector (entrada/saida diferentes): " + caminho);
    size_t esperado = 0;
    for (size_t l = 0; l + 1 < m.camadas.size(); ++l)
        esperado += static_cast<size_t>(m.camadas[l]) * m.camadas[l + 1] + m.camadas[l + 1];
    if (m.parametros.size() != esperado) throw std::runtime_error("Numero de parametros invalido: " + caminho);
    return m;
}
