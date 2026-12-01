// Testes do detector (deteccao/), emulados na CPU: geometria da janela, pos-processamento,
// mascara da GPU igual a da CPU, componentes conectados e leitura/gravacao dos arquivos.
#include "deteccao/arquivos.h"
#include "deteccao/aumento.h"
#include "deteccao/janela.h"
#include "deteccao/posprocessamento.h"
#include "deteccao/propostas.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

static int falhas = 0;
#define VERIFICAR(cond, ...)                                                                      \
    do {                                                                                          \
        if (!(cond)) { ++falhas; std::printf("  FALHOU: " __VA_ARGS__); std::printf("\n"); }     \
        else { std::printf("  ok: " __VA_ARGS__); std::printf("\n"); }                            \
    } while (0)

static bool iguais(const Caixa& a, const Caixa& b) {
    return a.xmin == b.xmin && a.ymin == b.ymin && a.xmax == b.xmax && a.ymax == b.ymax;
}

static ImagemCinza imagem(int largura, int altura, std::uint8_t valor) {
    ImagemCinza img;
    img.largura = largura;
    img.altura = altura;
    img.pixels.assign(static_cast<size_t>(largura) * altura, valor);
    return img;
}

static void testarGeometria() {
    std::printf("[janela]\n");
    const Janela j = janelaDaCaixa({100, 100, 140, 120}, 1000, 800);
    VERIFICAR(j.lado == 80 && j.x0 == 80 && j.y0 == 70, "lado = 2 x maior lado, centrada (%d %d %d)", j.x0, j.y0, j.lado);
    const Janela p = janelaDaCaixa({10, 10, 20, 20}, 1000, 800);
    VERIFICAR(p.lado == 64 && p.x0 == 0 && p.y0 == 0, "lado minimo 64 e deslocada para dentro da imagem");
    const Janela b = janelaDaCaixa({980, 780, 1000, 800}, 1000, 800);
    VERIFICAR(b.x0 + b.lado == 1000 && b.y0 + b.lado == 800, "janela na borda direita/inferior");

    const Caixa c{120, 90, 150, 130};
    float v[4];
    codificarCaixa(c, j, v);
    VERIFICAR(iguais(decodificarCaixa(v, j, 1000, 800), c), "codificar/decodificar caixa ida e volta");
    const float fora[4] = {-1.0f, -1.0f, 0.5f, 0.5f};
    const Caixa cortada = decodificarCaixa(fora, j, 1000, 800);
    VERIFICAR(cortada.xmin >= 0 && cortada.ymin >= 0 && cortada.xmax > cortada.xmin && cortada.ymax > cortada.ymin,
              "caixa fora da imagem e cortada e continua valida");

    ImagemCinza img = imagem(200, 200, 0);
    for (int y = 0; y < 200; ++y)
        for (int x = 0; x < 200; ++x) img.pixels[y * 200 + x] = static_cast<std::uint8_t>(x);
    std::uint8_t r[LADO_RECORTE * LADO_RECORTE];
    reduzirJanela(img, {0, 0, 64}, LADO_RECORTE, r);
    VERIFICAR(r[0] == 1 && r[1] == 3 && r[LADO_RECORTE - 1] == 63, "reducao pela media arredondada dos blocos 2x2");
    float e[LADO_RECORTE * LADO_RECORTE];
    padronizar(r, LADO_RECORTE * LADO_RECORTE, e);
    double s = 0, s2 = 0;
    for (float x : e) { s += x; s2 += x * x; }
    const double n = LADO_RECORTE * LADO_RECORTE;
    VERIFICAR(std::fabs(s / n) < 1e-4 && std::fabs(s2 / n - 1) < 1e-3, "padronizacao: media 0, desvio 1");
}

static void testarPosprocessamento() {
    std::printf("[pos-processamento]\n");
    VERIFICAR(std::fabs(iou({0, 0, 10, 10}, {5, 0, 15, 10}) - 1.0f / 3) < 1e-6, "IoU de meia sobreposicao = 1/3");
    VERIFICAR(iou({0, 0, 10, 10}, {10, 0, 20, 10}) == 0.0f, "caixas encostadas: IoU 0");
    VERIFICAR(iou({0, 0, 10, 10}, {0, 0, 10, 10}) == 1.0f, "caixas iguais: IoU 1");

    const Janela j{0, 0, 100};
    std::vector<float> s(2 * SAIDAS, 0.0f);
    s[0] = 0.8f; s[1 + 3] = 0.6f; s[1 + 1] = 0.2f; s[1 + 2] = -0.5f;
    s[7] = 0.5f; s[8] = 0.5f; s[9] = 0.2f; s[10] = 0.4f;
    s[SAIDAS] = 1.7f; s[SAIDAS + 1] = 0.9f; s[SAIDAS + 7] = 0.5f; s[SAIDAS + 8] = 0.5f; s[SAIDAS + 9] = 0.1f; s[SAIDAS + 10] = 0.1f;
    const std::vector<Deteccao> d = decodificarSaidas(s, {j, j}, 1000, 1000);
    VERIFICAR(d[0].classe == 3 && std::fabs(d[0].confianca - 0.8f * 0.75f) < 1e-6,
              "classe = maior pontuacao; confianca = p x probabilidade (negativas contam 0)");
    VERIFICAR(iguais(d[0].caixa, {40, 30, 60, 70}), "caixa decodificada na escala da placa");
    VERIFICAR(std::fabs(d[1].confianca - 1.0f) < 1e-6, "p acima de 1 e cortado");

    const std::vector<Deteccao> v = {{{0, 0, 10, 10}, 0, 0.6f}, {{1, 1, 11, 11}, 2, 0.9f},
                                     {{50, 50, 60, 60}, 1, 0.3f}, {{52, 50, 62, 60}, 1, 0.2f}};
    const std::vector<Deteccao> m = nms(v, 0.3f);
    VERIFICAR(m.size() == 2 && m[0].confianca == 0.9f && m[1].confianca == 0.3f,
              "NMS mantem a mais confiante de cada grupo, mesmo com classes diferentes");
    VERIFICAR(filtrarConfianca(v, 0.5f).size() == 2, "filtro de confianca minima");

    const std::vector<Caixa> anotadas = {{0, 0, 10, 10}, {50, 50, 60, 60}, {200, 200, 210, 210}};
    const std::vector<Deteccao> det = {{{0, 0, 10, 10}, 1, 0.9f}, {{1, 0, 10, 10}, 1, 0.8f},
                                       {{50, 50, 60, 61}, 0, 0.7f}, {{400, 400, 410, 410}, 1, 0.6f}};
    const Avaliacao a = avaliar(det, anotadas, 1, 0.5f);
    VERIFICAR(a.anotados == 3 && a.detectados == 4 && a.localizados == 2 && a.classeCorreta == 1,
              "avaliacao: deteccao repetida nao conta duas vezes (%d %d %d %d)", a.anotados, a.detectados,
              a.localizados, a.classeCorreta);
}

static void testarPropostas() {
    std::printf("[propostas]\n");
    std::mt19937 rng(7);
    for (int raio : {0, 3, 10}) {
        ImagemCinza a = imagem(97, 61, 0), b = imagem(97, 61, 0);
        for (auto& p : a.pixels) p = static_cast<std::uint8_t>(rng() % 256);
        for (size_t i = 0; i < b.pixels.size(); ++i) b.pixels[i] = rng() % 50 ? a.pixels[i] : 255 - a.pixels[i];
        ParametrosPropostas p;
        p.raio = raio;
        VERIFICAR(mascaraGPU(a, b, p) == mascaraCPU(a, b, p), "mascara da GPU = mascara da CPU (raio %d)", raio);
    }

    ImagemCinza placa = imagem(120, 80, 100), ref = imagem(120, 80, 100);
    for (int y = 10; y < 14; ++y)
        for (int x = 10; x < 16; ++x) placa.pixels[y * 120 + x] = 200;
    placa.pixels[60 * 120 + 100] = 10;  // ponto isolado
    ParametrosPropostas p;
    p.raio = 2;
    const std::vector<std::uint8_t> m = mascaraCPU(placa, ref, p);
    VERIFICAR(m[8 * 120 + 8] == 1 && m[7 * 120 + 8] == 0 && m[16 * 120 + 18] == 0, "dilatacao quadrada de raio 2");
    const std::vector<Caixa> c = componentes(m, 120, 80, 30);
    VERIFICAR(c.size() == 1 && iguais(c[0], {8, 8, 18, 16}), "componente grande vira caixa; ponto isolado e descartado");
    VERIFICAR(componentes(m, 120, 80, 1).size() == 2, "sem area minima os dois componentes aparecem");

    bool lancou = false;
    try { mascaraCPU(placa, imagem(10, 10, 0), p); } catch (const std::exception&) { lancou = true; }
    VERIFICAR(lancou, "tamanhos diferentes lancam excecao");
}

static void testarArquivos() {
    std::printf("[arquivos]\n");
    Amostras a;
    a.n = 2;
    a.recortes.resize(2 * LADO_RECORTE * LADO_RECORTE);
    for (size_t i = 0; i < a.recortes.size(); ++i) a.recortes[i] = static_cast<std::uint8_t>(i * 7);
    for (int i = 0; i < 2 * SAIDAS; ++i) a.alvos.push_back(0.1f * i);
    salvarAmostras("amostras_teste_unitario.bin", a);
    const Amostras b = carregarAmostras("amostras_teste_unitario.bin");
    VERIFICAR(b.n == 2 && b.recortes == a.recortes && b.alvos == a.alvos, "amostras: gravar e ler de volta");

    ModeloMLP m{{LADO_RECORTE * LADO_RECORTE, 4, SAIDAS}, Ativacao::Tanh, {}};
    const int total = LADO_RECORTE * LADO_RECORTE * 4 + 4 + 4 * SAIDAS + SAIDAS;
    for (int i = 0; i < total; ++i) m.parametros.push_back(0.01f * i);
    salvarModelo("modelo_teste_unitario.bin", m);
    const ModeloMLP l = carregarModelo("modelo_teste_unitario.bin");
    VERIFICAR(l.camadas == m.camadas && l.ativacao == m.ativacao && l.parametros == m.parametros,
              "modelo: gravar e ler de volta");
    bool lancou = false;
    try { carregarModelo("amostras_teste_unitario.bin"); } catch (const std::exception&) { lancou = true; }
    VERIFICAR(lancou, "arquivo de outro tipo e recusado");
    m.parametros.pop_back();
    salvarModelo("modelo_teste_unitario.bin", m);
    lancou = false;
    try { carregarModelo("modelo_teste_unitario.bin"); } catch (const std::exception&) { lancou = true; }
    VERIFICAR(lancou, "modelo com parametros faltando e recusado");
    std::remove("amostras_teste_unitario.bin");
    std::remove("modelo_teste_unitario.bin");
}

static void testarAumento() {
    std::printf("[aumento]\n");
    constexpr int L = LADO_RECORTE;
    Amostras a;
    a.n = 1;
    a.recortes.assign(L * L, 0);
    a.recortes[5 * L + 3] = 255;  // pixel (x=3, y=5)
    a.alvos.assign(SAIDAS, 0.0f);
    a.alvos[0] = 1.0f; a.alvos[1 + 4] = 1.0f;
    float* caixa = &a.alvos[1 + CLASSES];
    caixa[0] = 3.5f / L; caixa[1] = 5.5f / L; caixa[2] = 0.1f; caixa[3] = 0.3f;

    const Amostras r = aumentarSimetrias(a);
    bool coerente = r.n == 8, distintas = true;
    std::vector<int> posicoes;
    for (int k = 0; k < r.n; ++k) {
        int pos = -1;
        for (int i = 0; i < L * L; ++i)
            if (r.recortes[k * L * L + i] == 255) pos = i;
        const float* y = &r.alvos[k * SAIDAS];
        const float* c = y + 1 + CLASSES;
        const int px = pos % L, py = pos / L;
        coerente &= std::fabs(c[0] - (px + 0.5f) / L) < 1e-6f && std::fabs(c[1] - (py + 0.5f) / L) < 1e-6f;
        coerente &= y[0] == 1.0f && y[1 + 4] == 1.0f;
        const bool trocou = std::fabs(c[2] - 0.3f) < 1e-6f;
        coerente &= trocou == (px == 5 || px == L - 6) && std::fabs(c[2] + c[3] - 0.4f) < 1e-6f;
        for (int p : posicoes) distintas &= p != pos;
        posicoes.push_back(pos);
    }
    VERIFICAR(coerente, "a caixa acompanha o pixel nas 8 simetrias; p e classe nao mudam");
    VERIFICAR(distintas, "as 8 simetrias sao diferentes entre si");
}

int main() {
    testarGeometria();
    testarPosprocessamento();
    testarPropostas();
    testarArquivos();
    testarAumento();
    std::printf(falhas ? "teste_deteccao: %d FALHAS\n" : "teste_deteccao: tudo ok\n", falhas);
    return falhas ? 1 : 0;
}
