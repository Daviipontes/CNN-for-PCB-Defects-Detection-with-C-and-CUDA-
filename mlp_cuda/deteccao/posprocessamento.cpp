#include "deteccao/posprocessamento.h"

#include <algorithm>
#include <stdexcept>

float iou(const Caixa& a, const Caixa& b) {
    const int iw = std::min(a.xmax, b.xmax) - std::max(a.xmin, b.xmin);
    const int ih = std::min(a.ymax, b.ymax) - std::max(a.ymin, b.ymin);
    if (iw <= 0 || ih <= 0) return 0.0f;
    const float inter = float(iw) * ih;
    const float uniao = float(a.xmax - a.xmin) * (a.ymax - a.ymin) + float(b.xmax - b.xmin) * (b.ymax - b.ymin) - inter;
    return inter / uniao;
}

std::vector<Deteccao> decodificarSaidas(const std::vector<float>& saidas, const std::vector<Janela>& janelas,
                                        int largura, int altura) {
    if (saidas.size() != janelas.size() * SAIDAS)
        throw std::runtime_error("decodificarSaidas: saidas e janelas nao combinam");
    std::vector<Deteccao> d;
    for (size_t i = 0; i < janelas.size(); ++i) {
        const float* s = &saidas[i * SAIDAS];
        const float p = std::clamp(s[0], 0.0f, 1.0f);
        int classe = 0;
        float soma = 0.0f;
        for (int c = 0; c < CLASSES; ++c) {
            soma += std::max(s[1 + c], 0.0f);
            if (s[1 + c] > s[1 + classe]) classe = c;
        }
        const float prob = soma > 0.0f ? std::max(s[1 + classe], 0.0f) / soma : 0.0f;
        d.push_back({decodificarCaixa(s + 1 + CLASSES, janelas[i], largura, altura), classe, p * prob});
    }
    return d;
}

std::vector<Deteccao> filtrarConfianca(const std::vector<Deteccao>& d, float minima) {
    std::vector<Deteccao> r;
    for (const Deteccao& x : d)
        if (x.confianca >= minima) r.push_back(x);
    return r;
}

std::vector<Deteccao> nms(std::vector<Deteccao> d, float iouMaximo) {
    std::stable_sort(d.begin(), d.end(), [](const Deteccao& a, const Deteccao& b) { return a.confianca > b.confianca; });
    std::vector<Deteccao> mantidas;
    for (const Deteccao& x : d) {
        bool sobrepoe = false;
        for (const Deteccao& m : mantidas)
            if (iou(x.caixa, m.caixa) > iouMaximo) { sobrepoe = true; break; }
        if (!sobrepoe) mantidas.push_back(x);
    }
    return mantidas;
}

void Avaliacao::somar(const Avaliacao& o) {
    anotados += o.anotados;
    detectados += o.detectados;
    localizados += o.localizados;
    classeCorreta += o.classeCorreta;
}

Avaliacao avaliar(const std::vector<Deteccao>& d, const std::vector<Caixa>& anotadas, int classeAnotada,
                  float iouMinimo) {
    std::vector<Deteccao> ordem = d;
    std::stable_sort(ordem.begin(), ordem.end(), [](const Deteccao& a, const Deteccao& b) { return a.confianca > b.confianca; });
    std::vector<bool> usada(anotadas.size(), false);
    Avaliacao r;
    r.anotados = static_cast<int>(anotadas.size());
    r.detectados = static_cast<int>(d.size());
    for (const Deteccao& x : ordem) {
        int melhor = -1;
        float melhorIou = iouMinimo;
        for (size_t k = 0; k < anotadas.size(); ++k) {
            const float v = iou(x.caixa, anotadas[k]);
            if (!usada[k] && v >= melhorIou) { melhor = static_cast<int>(k); melhorIou = v; }
        }
        if (melhor < 0) continue;
        usada[melhor] = true;
        ++r.localizados;
        r.classeCorreta += x.classe == classeAnotada;
    }
    return r;
}
