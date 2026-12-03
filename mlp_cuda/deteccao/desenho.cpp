#include "deteccao/desenho.h"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <cstdio>
#include <stdexcept>

void desenharDeteccoes(const std::string& imagem, const std::vector<Deteccao>& deteccoes,
                       const std::string& saida) {
    cv::Mat img = cv::imread(imagem, cv::IMREAD_COLOR);
    if (img.empty()) throw std::runtime_error("Nao foi possivel abrir " + imagem);

    static const cv::Scalar cores[CLASSES] = {{0, 0, 255}, {0, 165, 255}, {0, 255, 255},
                                              {255, 0, 255}, {255, 0, 0}, {0, 255, 0}};
    const double escala = 1.0;
    const int espessura = 3;
    for (const Deteccao& d : deteccoes) {
        const cv::Scalar& cor = cores[d.classe];
        const cv::Point a(d.caixa.xmin, d.caixa.ymin), b(d.caixa.xmax, d.caixa.ymax);
        cv::rectangle(img, a, b, cor, espessura);

        char texto[64];
        std::snprintf(texto, sizeof texto, "%s %.2f", NOMES_CLASSES[d.classe], d.confianca);
        int base = 0;
        const cv::Size t = cv::getTextSize(texto, cv::FONT_HERSHEY_SIMPLEX, escala, 2, &base);
        // Rotulo acima da caixa; se nao couber, dentro dela.
        const int y = a.y - t.height - base >= 0 ? a.y : a.y + t.height + base;
        cv::rectangle(img, {a.x, y - t.height - base}, {a.x + t.width, y}, cor, cv::FILLED);
        cv::putText(img, texto, {a.x, y - base}, cv::FONT_HERSHEY_SIMPLEX, escala, {0, 0, 0}, 2);
    }
    if (!cv::imwrite(saida, img)) throw std::runtime_error("Nao foi possivel gravar " + saida);
}
