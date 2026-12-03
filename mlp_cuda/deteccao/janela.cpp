#include "deteccao/janela.h"

#include "third_party/stb_image.h"  // a implementacao fica no dataset/imagem.cpp

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iterator>
#include <stdexcept>

ImagemCinza decodificarCinza(const std::vector<std::uint8_t>& arquivo, const std::string& nome) {
    int largura = 0, altura = 0, canais = 0;
    std::uint8_t* px = stbi_load_from_memory(arquivo.data(), static_cast<int>(arquivo.size()),
                                             &largura, &altura, &canais, 1);
    if (!px) throw std::runtime_error("Nao foi possivel decodificar a imagem " + nome);
    ImagemCinza img;
    img.largura = largura;
    img.altura = altura;
    img.pixels.assign(px, px + static_cast<size_t>(largura) * altura);
    stbi_image_free(px);
    return img;
}

std::vector<std::uint8_t> lerArquivo(const std::string& caminho) {
    std::ifstream f(caminho, std::ios::binary);
    if (!f) throw std::runtime_error("Nao foi possivel abrir " + caminho);
    return std::vector<std::uint8_t>(std::istreambuf_iterator<char>(f), {});
}

Janela janelaDaCaixa(const Caixa& c, int largura, int altura) {
    int l = std::max(2 * std::max(c.xmax - c.xmin, c.ymax - c.ymin), 64);
    l = std::min({l, largura, altura});
    const int x0 = std::clamp((c.xmin + c.xmax) / 2 - l / 2, 0, largura - l);
    const int y0 = std::clamp((c.ymin + c.ymax) / 2 - l / 2, 0, altura - l);
    return {x0, y0, l};
}

void reduzirJanela(const ImagemCinza& img, const Janela& j, int lado, std::uint8_t* saida) {
    for (int oy = 0; oy < lado; ++oy) {
        const int ya = j.y0 + oy * j.lado / lado;
        const int yb = std::max(ya + 1, j.y0 + (oy + 1) * j.lado / lado);
        for (int ox = 0; ox < lado; ++ox) {
            const int xa = j.x0 + ox * j.lado / lado;
            const int xb = std::max(xa + 1, j.x0 + (ox + 1) * j.lado / lado);
            long soma = 0;
            for (int y = ya; y < yb; ++y)
                for (int x = xa; x < xb; ++x) soma += img.pixels[static_cast<size_t>(y) * img.largura + x];
            const long n = static_cast<long>(yb - ya) * (xb - xa);
            saida[oy * lado + ox] = static_cast<std::uint8_t>((soma + n / 2) / n);
        }
    }
}

void padronizar(const std::uint8_t* recorte, int n, float* saida) {
    double s = 0.0, s2 = 0.0;
    for (int i = 0; i < n; ++i) { s += recorte[i]; s2 += double(recorte[i]) * recorte[i]; }
    const double media = s / n;
    const double desvio = std::sqrt(std::max(s2 / n - media * media, 1e-6));
    for (int i = 0; i < n; ++i) saida[i] = static_cast<float>((recorte[i] - media) / desvio);
}

void codificarCaixa(const Caixa& c, const Janela& j, float* xcYcWh) {
    const float l = static_cast<float>(j.lado);
    xcYcWh[0] = (0.5f * (c.xmin + c.xmax) - j.x0) / l;
    xcYcWh[1] = (0.5f * (c.ymin + c.ymax) - j.y0) / l;
    xcYcWh[2] = (c.xmax - c.xmin) / l;
    xcYcWh[3] = (c.ymax - c.ymin) / l;
}

Caixa decodificarCaixa(const float* xcYcWh, const Janela& j, int largura, int altura) {
    const float l = static_cast<float>(j.lado);
    const float cx = j.x0 + xcYcWh[0] * l, cy = j.y0 + xcYcWh[1] * l;
    const float w = std::max(xcYcWh[2] * l, 1.0f), h = std::max(xcYcWh[3] * l, 1.0f);
    Caixa c;
    c.xmin = std::clamp(static_cast<int>(std::lround(cx - w / 2)), 0, largura - 1);
    c.ymin = std::clamp(static_cast<int>(std::lround(cy - h / 2)), 0, altura - 1);
    c.xmax = std::clamp(static_cast<int>(std::lround(cx + w / 2)), c.xmin + 1, largura);
    c.ymax = std::clamp(static_cast<int>(std::lround(cy + h / 2)), c.ymin + 1, altura);
    return c;
}
