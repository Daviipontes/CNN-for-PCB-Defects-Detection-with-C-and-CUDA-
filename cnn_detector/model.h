#pragma once
#include "backend.h"
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace pcb {
constexpr int Classes = 6;
struct Tensor {
    // NCHW: lote, canais, altura e largura.
    int b, c, h, w;
    BufferPtr value, grad;
    Tensor(int B, int C, int H, int W) : b(B), c(C), h(H), w(W),
        value(zeros(size_t(B) * C * H * W)), grad(zeros(size_t(B) * C * H * W)) {
    }
    size_t size() const {
        return value->n;
    }

};
using TensorPtr = std::shared_ptr<Tensor>;
struct Parameter {
    BufferPtr value, grad;
    BufferPtr m, v;  // Primeiro e segundo momentos do Adam.
    explicit Parameter(size_t n) : value(zeros(n)), grad(zeros(n)), m(zeros(n)), v(zeros(n)) {
    }
};
struct Conv {
    int in, out, k, stride;
    Parameter weights, bias;
    Conv(int C, int O, int K, int S, std::mt19937& rng);
};
// Grafo dinamico pequeno: cada operacao acumula gradientes, inclusive nos ramos FPN.
struct Tape {
    std::vector<std::function<void()> > operations;
    TensorPtr conv(TensorPtr x, Conv& layer);
    TensorPtr relu(TensorPtr x);
    TensorPtr add(TensorPtr a, TensorPtr b);
    TensorPtr up(TensorPtr x);
    void backward();
};
struct Level {
    TensorPtr cls;  // Logits de classe [B, 6, H, W].
    TensorPtr box;  // Offsets de centro e dimensoes [B, 4, H, W].
    int stride;    // Distancia entre pontos, em pixels do tile.
};

struct Network {
    std::vector<std::unique_ptr<Conv> > layers;
    int steps = 0;
    explicit Network(unsigned seed = 42, bool p2 = false);
    bool hasP2() const { return p2_; }
    std::vector<Level> forward(TensorPtr input, Tape& tape);
    std::vector<Parameter*> parameters();
    void zeroGrad();
    void update(float lr, float clip = 10);
    void save(const std::string& path, int tile, int overlap);
    void load(const std::string& path, int& tile, int& overlap);

private:
    bool p2_;
};
struct Box {
    float x1, y1, x2, y2;
    int cls;
    float score = 1;
};
float iou(const Box& a, const Box& b);
constexpr int DetectionLimit = 300;
std::vector<Box> nms(std::vector<Box> boxes, float threshold = 0.5f, int limit = DetectionLimit);
std::vector<Box> decode(const std::vector<Level>& levels, int batch, float threshold);
struct Loss {
    double classification = 0, localization = 0;
    int positives = 0;
    double total() const {
        return classification + localization;
    }

};
// Efeito: preenche os gradientes dos logits da cabeca; backward() leva-os ate a CNN.
Loss detectionLoss(const std::vector<Level>& levels,
                   const std::vector<std::vector<Box>>& truth, bool qualityScore = false);
}
