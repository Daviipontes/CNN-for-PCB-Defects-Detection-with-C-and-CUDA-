#include "deteccao/propostas.h"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>

namespace {

void verificarTamanhos(const ImagemCinza& a, const ImagemCinza& b) {
    if (a.largura != b.largura || a.altura != b.altura)
        throw std::runtime_error("Placa e referencia com tamanhos diferentes");
}

}  // namespace

std::vector<std::uint8_t> mascaraCPU(const ImagemCinza& placa, const ImagemCinza& referencia,
                                     const ParametrosPropostas& p) {
    verificarTamanhos(placa, referencia);
    const int L = placa.largura, A = placa.altura, r = p.raio;
    const size_t n = static_cast<size_t>(L) * A;

    std::vector<std::uint8_t> limiarizada(n), horizontal(n), saida(n);
    for (size_t i = 0; i < n; ++i)
        limiarizada[i] = std::abs(int(placa.pixels[i]) - int(referencia.pixels[i])) > p.limiar;

    // Dilatacao separavel: maximo na linha e depois na coluna (equivale ao quadrado).
    for (int y = 0; y < A; ++y)
        for (int x = 0; x < L; ++x) {
            std::uint8_t m = 0;
            for (int k = std::max(0, x - r); k <= std::min(L - 1, x + r) && !m; ++k)
                m = limiarizada[static_cast<size_t>(y) * L + k];
            horizontal[static_cast<size_t>(y) * L + x] = m;
        }
    for (int y = 0; y < A; ++y)
        for (int x = 0; x < L; ++x) {
            std::uint8_t m = 0;
            for (int k = std::max(0, y - r); k <= std::min(A - 1, y + r) && !m; ++k)
                m = horizontal[static_cast<size_t>(k) * L + x];
            saida[static_cast<size_t>(y) * L + x] = m;
        }
    return saida;
}

std::vector<Caixa> componentes(const std::vector<std::uint8_t>& mascara, int largura, int altura,
                               int areaMinima) {
    std::vector<std::uint8_t> visitado(mascara.size(), 0);
    std::vector<int> pilha;
    std::vector<Caixa> caixas;
    for (int inicio = 0; inicio < largura * altura; ++inicio) {
        if (!mascara[inicio] || visitado[inicio]) continue;
        Caixa c{largura, altura, 0, 0};
        int area = 0;
        visitado[inicio] = 1;
        pilha.push_back(inicio);
        while (!pilha.empty()) {
            const int i = pilha.back();
            pilha.pop_back();
            const int x = i % largura, y = i / largura;
            ++area;
            c.xmin = std::min(c.xmin, x); c.xmax = std::max(c.xmax, x + 1);
            c.ymin = std::min(c.ymin, y); c.ymax = std::max(c.ymax, y + 1);
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    const int vx = x + dx, vy = y + dy;
                    if (vx < 0 || vy < 0 || vx >= largura || vy >= altura) continue;
                    const int v = vy * largura + vx;
                    if (mascara[v] && !visitado[v]) { visitado[v] = 1; pilha.push_back(v); }
                }
        }
        if (area >= areaMinima) caixas.push_back(c);
    }
    return caixas;
}
