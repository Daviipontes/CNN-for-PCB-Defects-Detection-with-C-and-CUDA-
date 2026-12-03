#include "deteccao/aumento.h"

#include "deteccao/janela.h"

#include <utility>

Amostras aumentarSimetrias(const Amostras& a) {
    constexpr int L = LADO_RECORTE, DIM = L * L;
    Amostras r;
    r.n = 8 * a.n;
    r.recortes.resize(static_cast<size_t>(r.n) * DIM);
    r.alvos.resize(static_cast<size_t>(r.n) * SAIDAS);
    for (int i = 0; i < a.n; ++i)
        for (int k = 0; k < 8; ++k) {
            const bool transpor = k & 4, espelharX = k & 1, espelharY = k & 2;
            const std::uint8_t* origem = &a.recortes[static_cast<size_t>(i) * DIM];
            const size_t destino = static_cast<size_t>(8 * i + k);
            std::uint8_t* rec = &r.recortes[destino * DIM];
            for (int y = 0; y < L; ++y)
                for (int x = 0; x < L; ++x) {
                    int sx = espelharX ? L - 1 - x : x, sy = espelharY ? L - 1 - y : y;
                    if (transpor) std::swap(sx, sy);
                    rec[y * L + x] = origem[sy * L + sx];
                }

            float* y = &r.alvos[destino * SAIDAS];
            const float* yo = &a.alvos[static_cast<size_t>(i) * SAIDAS];
            for (int j = 0; j < SAIDAS; ++j) y[j] = yo[j];
            float* caixa = y + 1 + CLASSES;  // xc, yc, w, h
            if (transpor) { std::swap(caixa[0], caixa[1]); std::swap(caixa[2], caixa[3]); }
            if (espelharX) caixa[0] = 1.0f - caixa[0];
            if (espelharY) caixa[1] = 1.0f - caixa[1];
        }
    return r;
}
