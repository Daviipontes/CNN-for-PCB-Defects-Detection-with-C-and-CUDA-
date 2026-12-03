#include "data.h"
#include "training.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

using namespace pcb;
namespace {
void require(bool ok, const char* message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

void near(float a, float b, float tol, const char* message) {
    if (std::abs(a - b) > tol * (1 + std::abs(a) + std::abs(b))) {
        std::cerr << a << " != " << b << '\n';
        throw std::runtime_error(message);
    }
}

void convolution() {
    std::mt19937 rng(5);
    for (int stride : { 1, 2 }) {
        auto x = std::make_shared<Tensor>(2, 2, 5, 7);
        Conv layer(2, 3, 3, stride, rng);
        sync();
        for (size_t i = 0; i < x->size(); ++i) {
            x->value->p[i] = std::sin(float(i) * .31f);
        }
        Tape tape;
        auto y = tape.conv(x, layer);
        sync();
        for (int b = 0; b < 2; ++b) {
            for (int o = 0; o < 3; ++o) {
                for (int h = 0; h < y->h; ++h) {
                    for (int w = 0; w < y->w; ++w) {
                        double reference = layer.bias.value->p[o];
                        for (int c = 0; c < 2; ++c) {
                            for (int ky = 0; ky < 3; ++ky) {
                                for (int kx = 0; kx < 3; ++kx) {
                                    int yy = h * stride + ky - 1, xx = w * stride + kx - 1;
                                    if (yy >= 0 && yy < 5 && xx >= 0 && xx < 7) {
                                        reference += double(x->value->p[((b * 2 + c) * 5 + yy) * 7 + xx]) * layer.weights.value->p[((o * 2 + c) * 3 + ky) * 3 + kx];
                                    }
                                }
                            }
                        }
                        near(y->value->p[((b * 3 + o) * y->h + h) * y->w + w], reference, 1e-5f, "conv/reference");
                    }
                }
            }
        }
        for (size_t i = 0; i < y->size(); ++i) {
            y->grad->p[i] = std::cos(float(i) * .17f);
        }
        tape.backward();
        auto objective = [&] {
                             Tape t;
                             auto a = t.conv(x, layer);
                             sync();
                             double v = 0;
                             for (size_t i = 0; i < a->size(); ++i) {
                                 v += a->value->p[i] * std::cos(float(i) * .17f);
                             }
                             return v;
                         };
        for (auto pair : { std::make_pair(x->value, x->grad), std::make_pair(layer.weights.value, layer.weights.grad), std::make_pair(layer.bias.value, layer.bias.grad) }) {
            for (size_t i = 0; i < pair.first->n; i += std::max(size_t(1), pair.first->n / 13)) {
                float old = pair.first->p[i], eps = .001f;
                pair.first->p[i] = old + eps;
                double plus = objective();
                pair.first->p[i] = old - eps;
                double minus = objective();
                pair.first->p[i] = old;
                near(pair.second->p[i], (plus - minus) / (2 * eps), .003f, "conv gradient");
            }
        }
    }
}

void branches() {
    auto x = std::make_shared<Tensor>(1, 1, 2, 3);
    sync();
    for (int i = 0; i < 6; ++i) {
        x->value->p[i] = float(i) - 2.5f;
    }
    Tape t;
    auto r = t.relu(x);
    auto y = t.up(t.add(r, r));
    sync();
    std::fill_n(y->grad->p, y->size(), 1.f);
    t.backward();
    for (int i = 0; i < 6; ++i) {
        near(x->grad->p[i], i < 3 ? 0.f : 8.f, 1e-6f, "FPN branch/upsample gradient");
    }
}

void lossGradients() {
    Level l{ std::make_shared<Tensor>(1, Classes, 2, 2), std::make_shared<Tensor>(1, 4, 2, 2), 8 };
    sync();
    for (size_t i = 0; i < l.cls->size(); ++i) {
        l.cls->value->p[i] = -.4f + float(i) * .031f;
    }
    for (size_t i = 0; i < l.box->size(); ++i) {
        l.box->value->p[i] = .37f + float(i) * .021f;
    }
    // bordas longe dos pontos nao diferenciaveis do min/max dentro do passo numerico
    std::vector<std::vector<Box> > truth{ { { 1.3f, 2.1f, 11.6f, 12.8f, 0 }, { 2.1f, 2.7f, 12.3f, 13.1f, 1 } } };
    auto loss = detectionLoss({ l }, truth);
    require(loss.positives == 4, "neighbors of both objects fill the 2x2 grid");
    // gradiente negativo no logit = alvo positivo daquela classe
    bool ownsPoint[2] = { false, false };
    for (int cls = 0; cls < 2; ++cls) {
        for (int point = 0; point < 4; ++point) {
            ownsPoint[cls] |= l.cls->grad->p[cls * 4 + point] < 0;
        }
    }
    require(ownsPoint[0] && ownsPoint[1], "two overlapping objects must each own a point");
    for (auto tensor : { l.cls, l.box }) {
        sync();
        std::vector<float> analytic(tensor->grad->p, tensor->grad->p + tensor->size());
        for (size_t i = 0; i < tensor->size(); ++i) {
            float old = tensor->value->p[i], eps = .001f;
            tensor->value->p[i] = old + eps;
            double plus = detectionLoss({ l }, truth).total();
            tensor->value->p[i] = old - eps;
            double minus = detectionLoss({ l }, truth).total();
            tensor->value->p[i] = old;
            if (std::abs(analytic[i] - (plus - minus) / (2 * eps)) > .01f) {
                std::cerr << "tensor=" << (tensor == l.cls ? "cls" : "box") << " index=" << i << " plus=" << plus << " minus=" << minus << '\n';
            }
            near(analytic[i], (plus - minus) / (2 * eps), .003f, "focal/GIoU analytic derivative");
        }
    }
    auto empty = detectionLoss({ l }, { {} });
    require(empty.positives == 0 && std::isfinite(empty.total()), "negative-only tile");
    for (size_t i = 0; i < l.box->size(); ++i) {
        require(l.box->grad->p[i] == 0, "negative must not regress boxes");
    }
}

void geometry() {
    std::vector<Box> boxes{ { 0, 0, 10, 10, 0, .9f }, { 1, 1, 11, 11, 0, .8f }, { 1, 1, 11, 11, 1, .7f }, { 20, 0, 30, 10, 0, .6f } };
    require(nms(boxes).size() == 3, "NMS must retain nearby objects/different classes");
    Image img{ 45, 33, std::vector<uint8_t>(45 * 33, 128) };
    auto ts = tiles(img, { { 25, 10, 40, 20, 0 } }, 32, 8);
    require(ts.size() == 4, "tile edge coverage");
    for (const auto& t : ts) {
        for (const auto& b : t.boxes) {
            require(b.x1 >= 0 && b.y1 >= 0 && b.x2 <= 32 && b.y2 <= 32, "clipped tile box");
        }
    }
    Tile t{ 0, 0, 32, 32, 32, { { 2, 3, 8, 12, 0 } } };
    Augmentation flip;
    flip.flipX = flip.flipY = true;
    auto flipped = transformBoxes(t, flip);
    near(flipped[0].x1, 24, 0, "flip x");
    near(flipped[0].y1, 20, 0, "flip y");
    Augmentation transpose;
    transpose.transpose = true;
    auto transposed = transformBoxes(t, transpose);
    near(transposed[0].x1, 3, 0, "transpose x1");
    near(transposed[0].y2, 8, 0, "transpose y2");
    auto perfect = metrics({ { boxes[0], boxes[3] } }, { { boxes[0], boxes[3] } });
    near(perfect.map, 1, 1e-5f, "perfect AP");
    near(perfect.recall, 1, 1e-5f, "perfect recall");
    auto duplicate = metrics({ { boxes[0], boxes[0] } }, { { boxes[0], boxes[3] } });
    near(duplicate.recall, .5, 1e-6f, "one-to-one evaluation");
}

// objeto no tamanho ideal da escala ocupa o 3x3, cortado na borda
void centerSampling() {
    Level level{ std::make_shared<Tensor>(1, Classes, 8, 8), std::make_shared<Tensor>(1, 4, 8, 8), 8 };
    sync();
    const Box centered{ 20, 20, 52, 52, 0 };
    const Box corner{ -12, -12, 20, 20, 1 };
    require(detectionLoss({ level }, { { centered } }).positives == 9, "3x3 positives");
    require(detectionLoss({ level }, { { corner } }).positives == 4, "neighbors clipped at border");
    require(detectionLoss({ level }, { { centered, corner } }).positives == 13, "objects add positives");
}

// pedaco de defeito vira regiao ignorada, nem alvo nem fundo
void ignoredTargets() {
    Image image{ 64, 64, std::vector<uint8_t>(64 * 64, 0) };
    const Box defect{ 0, 0, 20, 20, 0 };
    require(!cropTile(image, { defect }, 5, 0, 32).boxes[0].ignore, "75% visible stays a target");
    require(cropTile(image, { defect }, 15, 0, 32).boxes[0].ignore, "25% visible is ignored");

    Level level{ std::make_shared<Tensor>(1, Classes, 8, 8), std::make_shared<Tensor>(1, 4, 8, 8), 8 };
    sync();
    Box fragment{ 20, 20, 52, 52, 0 };
    fragment.ignore = true;
    const Loss onlyFragment = detectionLoss({ level }, { { fragment } });
    require(onlyFragment.positives == 0, "ignored box has no positives");
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            const float cx = (x + .5f) * 8, cy = (y + .5f) * 8;
            const bool inside = cx >= 20 && cx < 52 && cy >= 20 && cy < 52;
            const float gradient = level.cls->grad->p[y * 8 + x];
            require(inside ? gradient == 0 : gradient != 0, "no loss inside ignored box, background elsewhere");
        }
    }
    const Box whole{ 0, 0, 32, 32, 1 };
    require(detectionLoss({ level }, { { fragment, whole } }).positives == 9,
            "ignored box does not take points from a whole defect");
}

// recortes de treino: todo defeito inteiro em algum recorte e o fundo nao toca caixa nenhuma
void trainingCrops() {
    Image image{ 300, 200, std::vector<uint8_t>(300 * 200, 0) };
    const std::vector<Box> boxes{ { 10, 10, 40, 30, 0 }, { 250, 150, 290, 195, 1 }, { 140, 60, 170, 100, 2 } };
    std::mt19937 random(7);
    for (int trial = 0; trial < 20; ++trial) {
        const auto crops = positiveCrops(image, boxes, 64, random);
        require(!crops.empty() && crops.size() <= boxes.size(), "one crop per uncovered defect");
        for (const Box& box : boxes) {
            require(std::any_of(crops.begin(), crops.end(), [&](const Tile& tile) {
                return tile.x >= 0 && tile.y >= 0 && tile.x + 64 <= 300 && tile.y + 64 <= 200 &&
                       box.x1 >= tile.x && box.x2 <= tile.x + 64 && box.y1 >= tile.y && box.y2 <= tile.y + 64;
            }), "every defect whole inside a crop");
        }
        for (const Tile& tile : backgroundCrops(image, boxes, 64, 5, random)) {
            require(tile.boxes.empty(), "background crop touches no box");
        }
    }
}

// pixel e caixa tem q receber exatamente a mesma transformacao
void augmentationGeometry() {
    constexpr int side = 32;
    Image image{ side, side, std::vector<uint8_t>(side * side, 0) };
    for (int y = 3; y < 12; ++y) {
        std::fill_n(image.pixels.begin() + y * side + 2, 6, uint8_t(255));
    }
    const Tile tile{ 0, 0, side, side, side, { { 2, 3, 8, 12, 0 } } };
    auto input = std::make_shared<Tensor>(1, 1, side, side);
    for (int mask = 0; mask < 8; ++mask) {
        Augmentation augmentation;
        augmentation.flipX = mask & 1;
        augmentation.flipY = mask & 2;
        augmentation.transpose = mask & 4;
        sync();
        putTile(image, tile, input, 0, augmentation);
        const Box box = transformBoxes(tile, augmentation)[0];
        for (int y = 0; y < side; ++y) {
            for (int x = 0; x < side; ++x) {
                const bool inside = x >= box.x1 && x < box.x2 && y >= box.y1 && y < box.y2;
                require(input->value->p[y * side + x] == (inside ? 1.f : 0.f), "augmented pixels must match boxes");
            }
        }
    }
}

void augmentationIntensity() {
    Image image{ 32, 32, std::vector<uint8_t>(32 * 32, 255) };
    const Tile tile{ 0, 0, 32, 16, 32, {} };  // colunas 16 a 31 sao padding
    Augmentation augmentation;
    augmentation.contrast = .5f;
    augmentation.brightness = .1f;
    auto input = std::make_shared<Tensor>(1, 1, 32, 32);
    sync();
    putTile(image, tile, input, 0, augmentation);
    near(input->value->p[0], .85f, 1e-6f, "contrast around mid-gray plus brightness");
    require(input->value->p[31] == 0.f, "padding stays zero");
}

void learningRateSchedule() {
    TrainingConfig config;
    config.epochs = 50;
    config.learningRate = 1;  // taxa 1 pros valores ja serem a fracao da taxa base
    near(scheduledLearningRate(config, 0), .1f, 1e-6f, "warmup starts at 10%");
    near(scheduledLearningRate(config, 1), .999f, 1e-4f, "warmup ends after one epoch");
    near(scheduledLearningRate(config, 50), .05f, 1e-6f, "cosine ends at 5%");
    require(scheduledLearningRate(config, 10) > scheduledLearningRate(config, 40), "cosine decays");
}

// com o ultimo ramo zerado os residuais comecam como identidade
void residualStartsAsIdentity() {
    Network plain(42, false, false), residual(42, false, true);
    auto x = std::make_shared<Tensor>(1, 1, 64, 64);
    sync();
    for (size_t i = 0; i < x->size(); ++i) {
        x->value->p[i] = .5f + .5f * std::sin(float(i) * .13f);
    }
    Tape plainTape, residualTape;
    const auto expected = plain.forward(x, plainTape);
    const auto actual = residual.forward(x, residualTape);
    for (size_t level = 0; level < expected.size(); ++level) {
        for (size_t i = 0; i < expected[level].cls->size(); ++i) {
            near(actual[level].cls->value->p[i], expected[level].cls->value->p[i], 0, "residual identity (cls)");
        }
        for (size_t i = 0; i < expected[level].box->size(); ++i) {
            near(actual[level].box->value->p[i], expected[level].box->value->p[i], 0, "residual identity (box)");
        }
    }
}

std::filesystem::path temporaryCheckpoint() {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    return std::filesystem::temp_directory_path() / ("pcb-cnn-test-" + std::to_string(stamp) + ".bin");
}

// checkpoints v1 e v2 (sem residual) ainda carregam
void legacyCheckpoint() {
    Network legacy(42, false, false);
    const auto path = temporaryCheckpoint();
    legacy.save(path.string(), 32, 8);
    Network loaded;
    int tile, overlap;
    loaded.load(path.string(), tile, overlap);
    std::filesystem::remove(path);
    require(!loaded.hasResidual() && !loaded.hasP2(), "legacy architecture restored");
    require(loaded.parameters().size() == legacy.parameters().size(), "legacy parameter count");
}

void network() {
    Network net;
    require(net.hasResidual(), "new networks use residual blocks");
    auto x = std::make_shared<Tensor>(1, 1, 32, 32);
    sync();
    for (size_t i = 0; i < x->size(); ++i) {
        x->value->p[i] = .1f + float(i % 23) / 30;
    }
    std::vector<std::vector<Box> > truth{ { { 4, 5, 12, 14, 0 }, { 17, 16, 27, 29, 1 } } };
    net.zeroGrad();
    Tape t;
    auto levels = net.forward(x, t);
    require(levels.size() == 3 && levels[0].cls->h == 4 && levels[1].cls->h == 2 && levels[2].cls->h == 1, "three scales");
    double initial = detectionLoss(levels, truth).total();
    t.backward();
    double back = 0;
    for (size_t i = 0; i < net.layers[0]->weights.grad->n; ++i) {
        back += std::abs(net.layers[0]->weights.grad->p[i]);
    }
    require(back > 1e-8, "loss must reach backbone");
    auto* p = &net.layers[0]->weights;
    size_t idx = 0;
    for (size_t i = 1; i < p->grad->n; ++i) {
        if (std::abs(p->grad->p[i]) > std::abs(p->grad->p[idx])) {
            idx = i;
        }
    }
    float old = p->value->p[idx], analytic = p->grad->p[idx], eps = .0005f;
    p->value->p[idx] = old + eps;
    Tape tp;
    double plus = detectionLoss(net.forward(x, tp), truth).total();
    p->value->p[idx] = old - eps;
    Tape tm;
    double minus = detectionLoss(net.forward(x, tm), truth).total();
    p->value->p[idx] = old;
    near(analytic, (plus - minus) / (2 * eps), .025f, "end-to-end backbone derivative");
    double final = initial;
    for (int step = 0; step < 180; ++step) {
        net.zeroGrad();
        Tape tape;
        auto out = net.forward(x, tape);
        final = detectionLoss(out, truth).total();
        tape.backward();
        net.update(.003f);
    }
    std::cout << "Synthetic overfit: " << initial << " -> " << final << '\n';
    require(final < initial * .6, "end-to-end optimization must reduce detection loss");
    Tape inference;
    auto pred = nms(decode(net.forward(x, inference), 0, .15f));
    bool foundA = false, foundB = false;
    for (const auto& b : pred) {
        foundA |= b.cls == 0 && iou(b, truth[0][0]) > .5f;
        foundB |= b.cls == 1 && iou(b, truth[0][1]) > .5f;
    }
    require(foundA && foundB, "overfit must detect BOTH objects");
    const auto path = temporaryCheckpoint();
    net.save(path.string(), 32, 8);
    Network loaded(9);
    int tile, overlap;
    loaded.load(path.string(), tile, overlap);
    std::filesystem::remove(path);
    require(tile == 32 && overlap == 8 && loaded.steps == net.steps, "checkpoint metadata");
    auto a = net.parameters(), b = loaded.parameters();
    for (size_t j = 0; j < a.size(); ++j) {
        for (size_t i = 0; i < a[j]->value->n; ++i) {
            near(a[j]->value->p[i], b[j]->value->p[i], 0, "checkpoint weights");
            near(a[j]->m->p[i], b[j]->m->p[i], 0, "checkpoint Adam");
        }
    }
}

}  // namespace

int main() {
    try {
        convolution();
        branches();
        lossGradients();
        centerSampling();
        ignoredTargets();
        trainingCrops();
        geometry();
        augmentationGeometry();
        augmentationIntensity();
        learningRateSchedule();
        residualStartsAsIdentity();
        legacyCheckpoint();
        network();
        std::cout << "All tests passed (" << backendName() << ")\n";
    }
    catch (const std::exception& e) {
        std::cerr << "TEST FAILED: " << e.what() << '\n';
        return 1;
    }
}
