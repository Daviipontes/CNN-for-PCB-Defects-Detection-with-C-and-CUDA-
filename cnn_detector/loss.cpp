#include "model.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace pcb {
namespace {
float sigmoid(float x) {
    return x >= 0 ? 1.f / (1.f + std::exp(-x)) : std::exp(x) / (1.f + std::exp(x));
}

float softplus(float x) {
    return std::max(x, 0.f) + std::log1p(std::exp(-std::abs(x)));
}

// numeros duais (diferenciacao direta) pra tirar a derivada da giou nos 4 logits da caixa sem escrever gradiente na mao
struct Dual4 {
    float value;
    std::array<float, 4> derivative{};
    Dual4(float x = 0) : value(x) {
    }

    static Dual4 variable(float x, int i) {
        Dual4 r(x);
        r.derivative[i] = 1;
        return r;
    }

};
Dual4 operator+(Dual4 a, Dual4 b) {
    Dual4 r(a.value + b.value);
    for (int i = 0; i < 4; ++i) {
        r.derivative[i] = a.derivative[i] + b.derivative[i];
    }
    return r;
}

Dual4 operator-(Dual4 a, Dual4 b) {
    Dual4 r(a.value - b.value);
    for (int i = 0; i < 4; ++i) {
        r.derivative[i] = a.derivative[i] - b.derivative[i];
    }
    return r;
}

Dual4 operator*(Dual4 a, Dual4 b) {
    Dual4 r(a.value * b.value);
    for (int i = 0; i < 4; ++i) {
        r.derivative[i] = a.derivative[i] * b.value + a.value * b.derivative[i];
    }
    return r;
}

Dual4 operator/(Dual4 a, Dual4 b) {
    Dual4 r(a.value / b.value);
    for (int i = 0; i < 4; ++i) {
        r.derivative[i] = (a.derivative[i] * b.value - a.value * b.derivative[i]) / (b.value * b.value);
    }
    return r;
}

Dual4 minimum(Dual4 a, Dual4 b) {
    return a.value < b.value ? a : b;
}

Dual4 maximum(Dual4 a, Dual4 b) {
    return a.value > b.value ? a : b;
}

Dual4 positive(Dual4 a) {
    Dual4 r(softplus(a.value) + 1e-4f);
    for (int i = 0; i < 4; ++i) {
        r.derivative[i] = a.derivative[i] * sigmoid(a.value);
    }
    return r;
}

struct Point {
    int level, index;
    float x, y, stride;
};
std::vector<Point> predictionPoints(const std::vector<Level>& levels) {
    std::vector<Point> p;
    for (size_t l = 0; l < levels.size(); ++l) {
        const auto& a = levels[l];
        for (int y = 0; y < a.cls->h; ++y) {
            for (int x = 0; x < a.cls->w; ++x) {
                p.push_back({ int(l), y * a.cls->w + x, (x + 0.5f) * a.stride, (y + 0.5f) * a.stride, float(a.stride) });
            }
        }
    }
    return p;
}

// centro = ponto + stride * t, lado = stride * softplus(t); o centro pode sair da celula.
// o decode() usa a mesma funcao entao treino e inferencia batem
std::array<Dual4, 4> decodeBoxWithGradient(const Level& l, const Point& p, int b) {
    int n = l.box->h * l.box->w;
    Dual4 r[4];
    for (int c = 0; c < 4; ++c) {
        r[c] = Dual4::variable(l.box->value->p[(b * 4 + c) * n + p.index], c);
    }
    Dual4 cx = Dual4(p.x) + r[0] * Dual4(p.stride), cy = Dual4(p.y) + r[1] * Dual4(p.stride);
    Dual4 w = positive(r[2]) * Dual4(p.stride), h = positive(r[3]) * Dual4(p.stride);
    return { cx - w * Dual4(.5f), cy - h * Dual4(.5f), cx + w * Dual4(.5f), cy + h * Dual4(.5f) };
}

Dual4 giouLoss(const std::array<Dual4, 4>& a, const Box& b) {
    Dual4 iw = maximum(Dual4(0), minimum(a[2], Dual4(b.x2)) - maximum(a[0], Dual4(b.x1)));
    Dual4 ih = maximum(Dual4(0), minimum(a[3], Dual4(b.y2)) - maximum(a[1], Dual4(b.y1)));
    Dual4 inter = iw * ih;
    Dual4 un = (a[2] - a[0]) * (a[3] - a[1]) + Dual4((b.x2 - b.x1) * (b.y2 - b.y1)) - inter + Dual4(1e-7f);
    Dual4 enclosure = (maximum(a[2], Dual4(b.x2)) - minimum(a[0], Dual4(b.x1))) * (maximum(a[3], Dual4(b.y2)) - minimum(a[1], Dual4(b.y1))) + Dual4(1e-7f);
    return Dual4(1) - (inter / un - (enclosure - un) / enclosure);
}

}  // namespace

float iou(const Box& a, const Box& b) {
    float inter = std::max(0.f, std::min(a.x2, b.x2) - std::max(a.x1, b.x1)) * std::max(0.f, std::min(a.y2, b.y2) - std::max(a.y1, b.y1));
    float un = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
    return un > 0 ? inter / un : 0;
}

std::vector<Box> nms(std::vector<Box> boxes, float threshold, int limit) {
    std::stable_sort(boxes.begin(), boxes.end(), [](const Box& a, const Box& b){
                         return a.score > b.score;
                     });
    std::vector<Box> kept;
    for (const auto& a : boxes) {
        bool suppress = false;
        for (const auto& b : kept) {
            if (a.cls == b.cls && iou(a, b) > threshold) {
                suppress = true;
                break;
            }
        }
        if (!suppress) {
            kept.push_back(a);
        }
        if (int(kept.size()) >= limit) {
            break;
        }
    }
    return kept;
}

std::vector<Box> decode(const std::vector<Level>& levels, int batch, float threshold) {
    sync();
    std::vector<Box> out;
    for (const auto& p : predictionPoints(levels)) {
        const auto& l = levels[p.level];
        int n = l.cls->h * l.cls->w;
        int cls = 0;
        float score = 0;
        for (int c = 0; c < Classes; ++c) {
            float s = sigmoid(l.cls->value->p[(batch * Classes + c) * n + p.index]);
            if (s > score) {
                score = s;
                cls = c;
            }
        }
        if (score < threshold) {
            continue;
        }
        auto a = decodeBoxWithGradient(l, p, batch);
        if (std::isfinite(a[0].value + a[1].value + a[2].value + a[3].value)) {
            out.push_back({ a[0].value, a[1].value, a[2].value, a[3].value, cls, score });
        }
    }
    return out;
}

namespace {
float boxArea(const Box& box) {
    return (box.x2 - box.x1) * (box.y2 - box.y1);
}

void requireValidTarget(const Box& target) {
    if (target.cls < 0 || target.cls >= Classes ||
        !(target.x2 > target.x1 && target.y2 > target.y1)) {
        throw std::runtime_error("Alvo invalido");
    }
}

// objetos pequenos escolhem primeiro pq tem menos posicao boa
std::vector<int> smallestFirst(const std::vector<Box>& targets) {
    std::vector<int> order(targets.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return boxArea(targets[a]) < boxArea(targets[b]);
    });
    return order;
}

// custo = distancia ao centro (em strides) + 4 * erro de escala em log2. escala ideal = lado de 4 strides,
// igual as caixas iniciais da cabeca
int bestFreePoint(const std::vector<Point>& points, const std::vector<int>& assigned,
                  const Box& target) {
    const float centerX = (target.x1 + target.x2) / 2;
    const float centerY = (target.y1 + target.y2) / 2;
    const float size = std::max(std::sqrt(boxArea(target)), 1.f);
    int bestPoint = -1;
    float bestCost = std::numeric_limits<float>::infinity();
    for (size_t index = 0; index < points.size(); ++index) {
        if (assigned[index] >= 0) continue;
        const Point& point = points[index];
        const float dx = (point.x - centerX) / point.stride;
        const float dy = (point.y - centerY) / point.stride;
        const float scaleError = std::log2(size / (4 * point.stride));
        const float cost = dx * dx + dy * dy + 4 * scaleError * scaleError;
        if (cost < bestCost) {
            bestCost = cost;
            bestPoint = static_cast<int>(index);
        }
    }
    if (bestPoint < 0) throw std::runtime_error("Alvo nao finito ou sem ponto disponivel");
    return bestPoint;
}

// amostragem de centro tipo fcos: pontos livres a ate 1 stride, na mesma escala
void assignNeighbors(const std::vector<Point>& points, std::vector<int>& assigned,
                     int centerPoint, int targetIndex) {
    const Point& center = points[centerPoint];
    for (size_t index = 0; index < points.size(); ++index) {
        const Point& point = points[index];
        if (assigned[index] < 0 && point.level == center.level &&
            std::abs(point.x - center.x) <= point.stride &&
            std::abs(point.y - center.y) <= point.stride) {
            assigned[index] = targetIndex;
        }
    }
}

// 1a passada: cada objeto reserva um ponto so dele sem sobrescrever ninguem
// 2a passada: os vizinhos 3x3 livres desse ponto tambme viram positivos
std::vector<int> assignTargets(const std::vector<Point>& points,
                               const std::vector<Box>& targets) {
    if (targets.size() > points.size()) {
        throw std::runtime_error("Mais objetos que pontos de predicao");
    }
    std::vector<int> assigned(points.size(), -1);
    std::vector<int> centerPoints(targets.size());
    std::vector<int> order = smallestFirst(targets);
    // ignoradas escolhem por ultimo pra um pedaco nao roubar o ponto de um defeito inteiro
    std::stable_partition(order.begin(), order.end(),
                          [&](int target) { return !targets[target].ignore; });
    for (int targetIndex : order) {
        requireValidTarget(targets[targetIndex]);
        centerPoints[targetIndex] = bestFreePoint(points, assigned, targets[targetIndex]);
        assigned[centerPoints[targetIndex]] = targetIndex;
    }
    for (int targetIndex : order) {
        assignNeighbors(points, assigned, centerPoints[targetIndex], targetIndex);
    }
    return assigned;
}

int countPositives(const std::vector<int>& assigned, const std::vector<Box>& targets) {
    return static_cast<int>(std::count_if(assigned.begin(), assigned.end(),
        [&](int target) { return target >= 0 && !targets[target].ignore; }));
}

// pontos sem perda: atribuidos a uma caixa ignorada ou fundo com centro dentro dela, pq ali o fundo
// ve parte de um defeito de verdade
std::vector<bool> ignoredPoints(const std::vector<Point>& points, const std::vector<int>& assigned,
                                const std::vector<Box>& targets) {
    std::vector<bool> ignored(points.size(), false);
    for (size_t index = 0; index < points.size(); ++index) {
        const int target = assigned[index];
        if (target >= 0) {
            ignored[index] = targets[target].ignore;
            continue;
        }
        const Point& point = points[index];
        ignored[index] = std::any_of(targets.begin(), targets.end(), [&](const Box& box) {
            return box.ignore && point.x >= box.x1 && point.x < box.x2 &&
                   point.y >= box.y1 && point.y < box.y2;
        });
    }
    return ignored;
}

struct ScalarLoss {
    float value;
    float gradient;
};

// focal bce diminui o peso das varias posicoes de fundo q ja tao certas
ScalarLoss focalBCE(float logit, float target) {
    const float probability = sigmoid(logit);
    const float targetProbability = target ? probability : 1 - probability;
    const float alpha = target ? 0.25f : 0.75f;
    const float errorProbability = 1 - targetProbability;
    const float probabilityDerivative =
        (target ? 1.f : -1.f) * probability * (1 - probability);

    // assim evita log(0) e overflow com logit grande
    const float bce = std::max(logit, 0.f) - logit * target +
                      std::log1p(std::exp(-std::abs(logit)));
    const float focalWeight = alpha * errorProbability * errorProbability;
    const float weightDerivative = -2 * alpha * errorProbability * probabilityDerivative;
    return {focalWeight * bce,
            focalWeight * (probability - target) + weightDerivative * bce};
}
// quality focal loss: bce com alvo continuo (iou) e peso (p - alvo)^2
ScalarLoss qualityFocalBCE(float logit, float target) {
    const float probability = sigmoid(logit);
    const float error = probability - target;
    const float bce = std::max(logit, 0.f) - logit * target +
                      std::log1p(std::exp(-std::abs(logit)));
    const float weight = error * error;
    const float derivative = 2 * error * probability * (1 - probability);
    return {weight * bce, weight * error + derivative * bce};
}
}  // namespace

Loss detectionLoss(const std::vector<Level>& levels,
                   const std::vector<std::vector<Box>>& truth, bool qualityScore) {
    // atribuicao e perdas rodam na cpu, os tensores cuda tao em memoria unificada
    sync();
    if (levels.empty() || int(truth.size()) != levels[0].cls->b) {
        throw std::runtime_error("Lote/alvos incompativeis");
    }

    const auto points = predictionPoints(levels);
    const int batchSize = static_cast<int>(truth.size());
    std::vector<std::vector<int>> assigned;
    std::vector<std::vector<bool>> ignored;
    Loss result;
    for (const auto& targets : truth) {
        assigned.push_back(assignTargets(points, targets));
        ignored.push_back(ignoredPoints(points, assigned.back(), targets));
        result.positives += countPositives(assigned.back(), targets);
    }
    // max() pra tile so de fundo nao dividir por zero nem inflar a perda
    const float normalization = 1.f / std::max(result.positives, batchSize);

    for (const auto& level : levels) {
        fill(level.cls->grad->p, level.cls->size(), 0);
        fill(level.box->grad->p, level.box->size(), 0);
    }
    sync();

    for (int batch = 0; batch < batchSize; ++batch) {
        for (size_t index = 0; index < points.size(); ++index) {
            const Point& point = points[index];
            const Level& level = levels[point.level];
            const int spatialSize = level.cls->h * level.cls->w;
            const int targetIndex = assigned[batch][index];
            if (ignored[batch][index]) continue;  // grads ja zerados ali em cima

            const Box* targetBox = targetIndex >= 0 ? &truth[batch][targetIndex] : nullptr;
            Dual4 boxLoss(0);
            float positiveScore = 1.f;
            if (targetBox) {
                const auto predicted = decodeBoxWithGradient(level, point, batch);
                boxLoss = giouLoss(predicted, *targetBox);
                if (qualityScore) {
                    // so escalar, o escore nao retropropaga pela iou
                    const Box predictedBox{predicted[0].value, predicted[1].value,
                                           predicted[2].value, predicted[3].value,
                                           targetBox->cls, 0.f};
                    positiveScore = std::clamp(iou(predictedBox, *targetBox), 0.f, 1.f);
                }
            }

            // fundo e outras classes tem alvo zero nos dois modos
            for (int cls = 0; cls < Classes; ++cls) {
                const int offset = (batch * Classes + cls) * spatialSize + point.index;
                const float logit = level.cls->value->p[offset];
                const float target = targetBox && targetBox->cls == cls ? positiveScore : 0.f;
                const ScalarLoss loss = qualityScore
                    ? qualityFocalBCE(logit, target) : focalBCE(logit, target);
                result.classification += normalization * loss.value;
                level.cls->grad->p[offset] = normalization * loss.gradient;
            }

            if (!targetBox) continue;
            const float boxWeight = 2 * normalization;
            result.localization += boxWeight * boxLoss.value;
            for (int coordinate = 0; coordinate < 4; ++coordinate) {
                const int offset = (batch * 4 + coordinate) * spatialSize + point.index;
                level.box->grad->p[offset] = boxWeight * boxLoss.derivative[coordinate];
            }
        }
    }

    if (!std::isfinite(result.total())) {
        throw std::runtime_error("Perda nao finita");
    }
    return result;
}
}  // namespace pcb
