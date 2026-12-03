#pragma once
#include "backend.h"
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace pcb {
constexpr int Classes = 6;
struct Tensor {
    // nchw: lote, canais, altura, largura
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
    BufferPtr m, v;  // 1o e 2o momento do adam
    explicit Parameter(size_t n) : value(zeros(n)), grad(zeros(n)), m(zeros(n)), v(zeros(n)) {
    }
};
struct Conv {
    int in, out, k, stride;
    Parameter weights, bias;
    Conv(int C, int O, int K, int S, std::mt19937& rng);
};
// fita de autodiferenciacao reversa: cada op do forward empilha o backward dela e o backward() roda a pilha de tras pra frente
struct Tape {
    std::vector<std::function<void()> > operations;
    TensorPtr conv(TensorPtr x, Conv& layer);
    TensorPtr relu(TensorPtr x);
    TensorPtr add(TensorPtr a, TensorPtr b);
    TensorPtr up(TensorPtr x);
    void backward();
};
struct Level {
    TensorPtr cls;  // logits de classe [b, 6, h, w]
    TensorPtr box;  // offsets de centro e tamanho [b, 4, h, w]
    int stride;     // distancia entre pontos em pixels do tile
};

struct Network {
    std::vector<std::unique_ptr<Conv> > layers;
    int steps = 0;
    // residual=false é a arquitetura dos checkpoints v1 e v2
    explicit Network(unsigned seed = 42, bool p2 = false, bool residual = true);
    bool hasP2() const { return p2_; }
    bool hasResidual() const { return residual_; }
    std::vector<Level> forward(TensorPtr input, Tape& tape);
    std::vector<Parameter*> parameters();
    void zeroGrad();
    void update(float lr, float clip = 10);
    void save(const std::string& path, int tile, int overlap);
    void load(const std::string& path, int& tile, int& overlap);

private:
    void addResidualBlocks(std::mt19937& rng);
    TensorPtr residualBlock(TensorPtr input, int block, Tape& tape);
    bool p2_;
    bool residual_;
    int residualStart_ = 0;  // indice da 1a camada dos blocos residuais
};
// pixels 0-based, x2 e y2 exclusivos
struct Box {
    float x1, y1, x2, y2;
    int cls;
    float score = 1;
    // so no treino: defeito cortado pelo tile q ficou pouco visivel. os pontos dele ficam sem perda (nem alvo nem fundo)
    bool ignore = false;
};
float iou(const Box& a, const Box& b);
constexpr int DetectionLimit = 300;
std::vector<Box> nms(std::vector<Box> boxes, float threshold = 0.5f, int limit = DetectionLimit);
std::vector<Box> decode(const std::vector<Level>& levels, int batch, float threshold);
struct Loss {
    double classification = 0, localization = 0;
    int positives = 0;  // pontos positivos, cada objeto pega ate 3x3
    double total() const {
        return classification + localization;
    }

};
// sobrescreve os gradientes dos logits de cada level, dai o tape.backward() leva ate o backbone
Loss detectionLoss(const std::vector<Level>& levels,
                   const std::vector<std::vector<Box>>& truth, bool qualityScore = false);
}  // namespace pcb
