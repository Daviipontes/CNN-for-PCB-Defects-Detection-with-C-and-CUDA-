#include "model.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>

namespace pcb {
Conv::Conv(int C, int O, int K, int S, std::mt19937& rng) : in(C), out(O), k(K), stride(S), weights(size_t(C) * O * K * K), bias(O) {
    sync();
    std::normal_distribution<float> normal(0, std::sqrt(2.f / (C * K * K)));
    for (size_t i = 0; i < weights.value->n; ++i) {
        weights.value->p[i] = normal(rng);
    }
}

TensorPtr Tape::conv(TensorPtr input, Conv& layer) {
    if (input->c != layer.in) {
        throw std::runtime_error("Canais incompativeis");
    }
    const int height = (input->h + layer.stride - 1) / layer.stride;
    const int width = (input->w + layer.stride - 1) / layer.stride;
    auto output = std::make_shared<Tensor>(input->b, layer.out, height, width);

    convForward(input->value->p, layer.weights.value->p, layer.bias.value->p,
                output->value->p, input->b, input->c, input->h, input->w,
                layer.out, layer.k, layer.stride);

    // capturar o shared_ptr segura os tensores vivos ate o backward()
    operations.push_back([input, output, &layer] {
        convBackward(input->value->p, layer.weights.value->p, output->grad->p,
                     input->grad->p, layer.weights.grad->p, layer.bias.grad->p,
                     input->b, input->c, input->h, input->w,
                     layer.out, layer.k, layer.stride);
    });
    return output;
}

TensorPtr Tape::relu(TensorPtr input) {
    auto output = std::make_shared<Tensor>(input->b, input->c, input->h, input->w);
    reluForward(input->value->p, output->value->p, input->size());
    operations.push_back([input, output] {
        reluBackward(output->value->p, output->grad->p, input->grad->p, input->size());
    });
    return output;
}

TensorPtr Tape::add(TensorPtr left, TensorPtr right) {
    if (left->b != right->b || left->c != right->c ||
        left->h != right->h || left->w != right->w) {
        throw std::runtime_error("Soma com formas diferentes");
    }
    auto output = std::make_shared<Tensor>(left->b, left->c, left->h, left->w);
    addForward(left->value->p, right->value->p, output->value->p, left->size());
    operations.push_back([left, right, output] {
        addBackward(output->grad->p, left->grad->p, right->grad->p, left->size());
    });
    return output;
}

TensorPtr Tape::up(TensorPtr input) {
    auto output = std::make_shared<Tensor>(input->b, input->c, input->h * 2, input->w * 2);
    upForward(input->value->p, output->value->p, input->b, input->c, input->h, input->w);
    operations.push_back([input, output] {
        upBackward(output->grad->p, input->grad->p, input->b, input->c, input->h, input->w);
    });
    return output;
}

void Tape::backward() {
    // ordem inversa ja é topologica: cada tensor ja recebeu o grad de todo mundo q usa ele
    for (auto operation = operations.rbegin(); operation != operations.rend(); ++operation) {
        (*operation)();
    }
    sync();
}

namespace {
constexpr int BackboneLayers = 5;
constexpr int FirstResidualStage = 2;  // stride 8, primeira escala q a fpn usa

// versao do checkpoint: 1 base, 2 com p2, 3 residual, 4 residual + p2
int32_t architectureVersion(bool p2, bool residual) {
    return 1 + int32_t(p2) + 2 * int32_t(residual);
}
}  // namespace

Network::Network(unsigned seed, bool p2, bool residual) : p2_(p2), residual_(residual) {
    std::mt19937 rng(seed);
    auto add = [&](int inChannels, int outChannels, int kernel, int stride) {
        layers.push_back(std::make_unique<Conv>(inChannels, outChannels, kernel, stride, rng));
    };
    // a ordem de criacao fixa os indices do forward() e do checkpoint:
    // 0-4 backbone, 5-7 laterais fpn, 8-10 refino 3x3, 11-22 cabecas (4 por escala), 23-28 p2 (opcional) e depois os residuais
    // backbone com strides 2, 4, 8, 16 e 32, poucos canais de proposito
    add(1, 8, 3, 2);
    add(8, 12, 3, 2);
    add(12, 16, 3, 2);
    add(16, 24, 3, 2);
    add(24, 32, 3, 2);
    // laterais e convs de refinamento da fpn top-down
    add(32, 16, 1, 1);
    add(24, 16, 1, 1);
    add(16, 16, 1, 1);
    add(16, 16, 3, 1);
    add(16, 16, 3, 1);
    add(16, 16, 3, 1);
    const auto addHead = [&] {
        add(16, 16, 1, 1);
        add(16, Classes, 1, 1);
        add(16, 16, 1, 1);
        add(16, 4, 1, 1);
        auto& cls = *layers[layers.size() - 3];
        auto& box = *layers.back();
        sync();
        // logit(0.01): prior de 1% pro fundo (q é maioria) nao dominar a perda no comeco
        std::fill_n(cls.bias.value->p, Classes, -4.59512f);
        // softplus(3.9815) = 4: caixa inicial com lado de 4 strides (a escala q a atribuicao prefere) e offset de centro zero
        std::fill_n(box.weights.value->p, box.weights.value->n, 0.f);
        box.bias.value->p[2] = box.bias.value->p[3] = 3.981515f;
    };

    for (int level = 0; level < 3; ++level) addHead();
    if (p2_) {
        // p2 junta o stride 4 do backbone com o contexto do p3
        add(12, 16, 1, 1);
        add(16, 16, 3, 1);
        addHead();
    }
    // por ultimo pra manter os indices e a sequencia do rng das versoes sem residual
    if (residual_) addResidualBlocks(rng);
}

void Network::addResidualBlocks(std::mt19937& rng) {
    residualStart_ = static_cast<int>(layers.size());
    for (int stage = FirstResidualStage; stage < BackboneLayers; ++stage) {
        const int channels = layers[stage]->out;
        layers.push_back(std::make_unique<Conv>(channels, channels, 3, 1, rng));
        layers.push_back(std::make_unique<Conv>(channels, channels, 3, 1, rng));
        // ramo zerado: o bloco comeca como identidade, ajuda a estabilizar sem batchnorm
        Parameter& weights = layers.back()->weights;
        sync();
        std::fill_n(weights.value->p, weights.value->n, 0.f);
    }
}

// relu(x + conv(relu(conv(x)))): aumenta o campo receptivo sem mudar a resolucao
TensorPtr Network::residualBlock(TensorPtr input, int block, Tape& tape) {
    Conv& first = *layers[residualStart_ + 2 * block];
    Conv& second = *layers[residualStart_ + 2 * block + 1];
    auto branch = tape.conv(tape.relu(tape.conv(input, first)), second);
    return tape.relu(tape.add(input, branch));
}

std::vector<Level> Network::forward(TensorPtr input, Tape& tape) {
    if (input->c != 1 || input->h < 32 || input->w < 32 || input->h % 32 || input->w % 32) {
        throw std::runtime_error("Entrada deve ser NCHW cinza, H/W multiplos de 32");
    }

    std::vector<TensorPtr> backbone;
    for (int layer = 0; layer < BackboneLayers; ++layer) {
        input = tape.relu(tape.conv(input, *layers[layer]));
        if (residual_ && layer >= FirstResidualStage) {
            input = residualBlock(input, layer - FirstResidualStage, tape);
        }
        backbone.push_back(input);
    }

    // fpn top-down: soma o contexto da escala grossa nos detalhes da fina
    auto p5 = tape.conv(backbone[4], *layers[5]);
    auto p4 = tape.add(tape.conv(backbone[3], *layers[6]), tape.up(p5));
    auto p3 = tape.add(tape.conv(backbone[2], *layers[7]), tape.up(p4));
    const std::vector<TensorPtr> pyramid{p3, p4, p5};
    std::vector<Level> predictions;

    const auto predict = [&](const TensorPtr& features, int headStart, int stride) {
        // conv 1x1 = uma mlp por posicao com pesos compartilhados na escala
        auto classFeatures = tape.relu(tape.conv(features, *layers[headStart]));
        auto classLogits = tape.conv(classFeatures, *layers[headStart + 1]);
        auto boxFeatures = tape.relu(tape.conv(features, *layers[headStart + 2]));
        auto boxLogits = tape.conv(boxFeatures, *layers[headStart + 3]);
        predictions.push_back({classLogits, boxLogits, stride});
    };
    for (int level = 0; level < 3; ++level) {
        auto features = tape.relu(tape.conv(pyramid[level], *layers[8 + level]));
        predict(features, 11 + 4 * level, 8 << level);
    }
    if (p2_) {
        constexpr int p2Start = 23;
        auto lateral = tape.conv(backbone[1], *layers[p2Start]);
        auto p2 = tape.add(lateral, tape.up(p3));
        auto features = tape.relu(tape.conv(p2, *layers[p2Start + 1]));
        predict(features, p2Start + 2, 4);
    }
    sync();
    return predictions;
}

std::vector<Parameter*> Network::parameters() {
    std::vector<Parameter*> p;
    for (auto& l : layers) {
        p.push_back(&l->weights);
        p.push_back(&l->bias);
    }
    return p;
}

void Network::zeroGrad() {
    for (auto* p : parameters()) {
        fill(p->grad->p, p->grad->n, 0);
    }
}

void Network::update(float lr, float clip) {
    sync();
    double norm = 0;
    for (auto* p : parameters()) {
        for (size_t i = 0; i < p->grad->n; ++i) {
            float g = p->grad->p[i];
            if (!std::isfinite(g)) {
                throw std::runtime_error("Gradiente nao finito");
            }
            norm += double(g) * g;
        }
    }
    // clipping pela norma global pra nao dar passo gigante no inicio do treino
    float scale = norm > clip * clip ? clip / std::sqrt(norm) : 1;
    ++steps;
    for (auto* p : parameters()) {
        adam(p->value->p, p->grad->p, p->m->p, p->v->p, p->value->n, lr, steps, scale);
    }
    sync();
}

void Network::save(const std::string& path, int tile, int overlap) {
    sync();
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("Nao foi possivel salvar " + path);
    }
    const int32_t header[] = { architectureVersion(p2_, residual_), tile, overlap, steps,
                               int(parameters().size()) };
    f.write("PCBCNN01", 8);
    f.write(reinterpret_cast<const char*>(header), sizeof(header));
    for (auto* p : parameters()) {
        uint64_t n = p->value->n;
        f.write(reinterpret_cast<const char*>(&n), sizeof(n));
        for (auto buf : { p->value, p->m, p->v }) {
            f.write(reinterpret_cast<const char*>(buf->p), n * sizeof(float));
        }
    }
    f.close();
    if (!f) {
        throw std::runtime_error("Falha ao salvar " + path);
    }
}

void Network::load(const std::string& path, int& tile, int& overlap) {
    sync();
    std::ifstream f(path, std::ios::binary);
    char magic[8];
    int32_t h[5];
    if (!f.read(magic, 8) || std::string(magic, 8) != "PCBCNN01" || !f.read(reinterpret_cast<char*>(h), sizeof(h))) {
        throw std::runtime_error("Modelo invalido: " + path);
    }
    if (h[0] < 1 || h[0] > 4 || h[1] < 32 || h[1] > 4096 || h[1] % 32 || h[2] < 0 || h[2] >= h[1] || h[3] < 0) {
        throw std::runtime_error("Configuracao de modelo invalida");
    }
    const bool savedP2 = (h[0] - 1) % 2 == 1;
    const bool savedResidual = h[0] >= 3;
    if (savedP2 != p2_ || savedResidual != residual_) *this = Network(42, savedP2, savedResidual);
    if (h[4] != int(parameters().size())) {
        throw std::runtime_error("Arquitetura incompativel");
    }
    for (auto* p : parameters()) {
        uint64_t n = 0;
        f.read(reinterpret_cast<char*>(&n), sizeof(n));
        if (n != p->value->n) {
            throw std::runtime_error("Arquitetura incompativel");
        }
        for (auto buf : { p->value, p->m, p->v }) {
            if (!f.read(reinterpret_cast<char*>(buf->p), n * sizeof(float))) {
                throw std::runtime_error("Modelo truncado");
            }
            for (size_t i = 0; i < n; ++i) {
                if (!std::isfinite(buf->p[i])) {
                    throw std::runtime_error("Modelo com valores nao finitos");
                }
            }
        }
    }
    tile = h[1];
    overlap = h[2];
    steps = h[3];
}

}  // namespace pcb
