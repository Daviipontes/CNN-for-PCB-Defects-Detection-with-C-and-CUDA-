#include "data.h"

#include <algorithm>
#include <filesystem>
#include <stdexcept>

namespace pcb {
namespace {
struct RankedDetection {
    Box box;
    size_t imageIndex;
};

// Envelope de precisao interpolado em 101 niveis de revocacao.
double averagePrecision(const std::vector<double>& precision,
                        const std::vector<double>& recall) {
    double average = 0;
    for (int point = 0; point <= 100; ++point) {
        double bestPrecision = 0;
        for (size_t index = 0; index < recall.size(); ++index) {
            if (recall[index] >= point / 100.) {
                bestPrecision = std::max(bestPrecision, precision[index]);
            }
        }
        average += bestPrecision / 101.;
    }
    return average;
}
}  // namespace

Metrics metrics(const std::vector<std::vector<Box>>& predictions,
                const std::vector<std::vector<Box>>& truth) {
    if (predictions.size() != truth.size()) {
        throw std::runtime_error("Predicoes/alvos incompativeis");
    }

    Metrics result;
    int evaluatedClasses = 0;
    int truePositivesAt50 = 0;
    for (const auto& boxes : truth) {
        result.truth += static_cast<int>(boxes.size());
    }
    for (const auto& boxes : predictions) {
        result.predicted += static_cast<int>(boxes.size());
    }

    // Recall de localizacao e acerto de classe: associa por geometria, em ordem de confianca,
    // sem usar a classe. Separa erros de caixa de erros de classificacao.
    for (size_t image = 0; image < truth.size(); ++image) {
        auto ranked = predictions[image];
        std::stable_sort(ranked.begin(), ranked.end(), [](const Box& a, const Box& b) {
            return a.score > b.score;
        });
        std::vector<bool> used(truth[image].size(), false);
        for (const Box& detection : ranked) {
            size_t best = truth[image].size();
            float bestOverlap = 0.5f;
            for (size_t target = 0; target < truth[image].size(); ++target) {
                if (used[target]) continue;
                const float overlap = iou(detection, truth[image][target]);
                if (overlap < 0.5f || (best != truth[image].size() && overlap <= bestOverlap)) {
                    continue;
                }
                best = target;
                bestOverlap = overlap;
            }
            if (best == truth[image].size()) continue;
            used[best] = true;
            ++result.localizedAt50;
            if (detection.cls == truth[image][best].cls) {
                ++result.correctClassAmongLocalized;
            }
        }
    }

    for (int cls = 0; cls < Classes; ++cls) {
        std::vector<RankedDetection> ranked;
        int targetCount = 0;
        for (size_t image = 0; image < truth.size(); ++image) {
            for (const Box& box : truth[image]) {
                if (box.cls == cls) ++targetCount;
            }
            for (const Box& box : predictions[image]) {
                if (box.cls == cls) ranked.push_back({box, image});
            }
        }
        if (targetCount == 0) {
            continue;
        }
        ++evaluatedClasses;
        std::stable_sort(ranked.begin(), ranked.end(), [](const auto& left, const auto& right) {
            return left.box.score > right.box.score;
        });

        // Cada limiar de IoU tem sua propria correspondencia um-para-um.
        for (int thresholdIndex = 0; thresholdIndex < 10; ++thresholdIndex) {
            const float threshold = 0.5f + thresholdIndex * 0.05f;
            int truePositives = 0;
            int falsePositives = 0;
            std::vector<double> precision;
            std::vector<double> recall;
            std::vector<std::vector<bool>> used;
            for (const auto& boxes : truth) {
                used.emplace_back(boxes.size(), false);
            }

            for (const RankedDetection& detection : ranked) {
                const size_t image = detection.imageIndex;
                int bestTarget = -1;
                float bestOverlap = threshold;
                for (size_t target = 0; target < truth[image].size(); ++target) {
                    if (used[image][target] || truth[image][target].cls != cls) {
                        continue;
                    }
                    const float overlap = iou(detection.box, truth[image][target]);
                    if (overlap >= bestOverlap) {
                        bestOverlap = overlap;
                        bestTarget = static_cast<int>(target);
                    }
                }

                // Uma anotacao ja usada nao pode justificar uma segunda deteccao.
                if (bestTarget >= 0) {
                    used[image][bestTarget] = true;
                    ++truePositives;
                } else {
                    ++falsePositives;
                }
                precision.push_back(double(truePositives) / (truePositives + falsePositives));
                recall.push_back(double(truePositives) / targetCount);
            }

            const double ap = averagePrecision(precision, recall);
            if (thresholdIndex == 0) {
                result.ap50 += ap;
                truePositivesAt50 += truePositives;
            }
            result.map += ap / 10;
        }
    }

    if (evaluatedClasses > 0) {
        result.ap50 /= evaluatedClasses;
        result.map /= evaluatedClasses;
    }
    result.precision = result.predicted ? double(truePositivesAt50) / result.predicted : 0;
    result.recall = result.truth ? double(truePositivesAt50) / result.truth : 0;
    return result;
}

Metrics evaluate(Network& network, const std::string& root,
                 const std::vector<Record>& records, int side, int overlap, ImageCache* cache,
                 CandidateCoverage* coverage) {
    if (coverage) *coverage = {};
    ImageCache uncached(false);
    ImageCache& images = cache ? *cache : uncached;
    std::vector<std::vector<Box>> predictions;
    std::vector<std::vector<Box>> targets;
    for (const Record& record : records) {
        const auto imagePath = std::filesystem::path(root) / record.image;
        const Image& image = images.load(imagePath.string());
        ProposalTrace trace;
        predictions.push_back(infer(network, image, side, overlap, 0.001f,
                                    coverage ? &trace : nullptr));
        if (coverage) {
            for (size_t stage = 0; stage < trace.size(); ++stage) {
                const auto& candidates = trace[stage];
                coverage->candidates[stage] += candidates.size();
                for (const Box& target : record.boxes) {
                    coverage->covered[stage] += std::any_of(candidates.begin(), candidates.end(),
                        [&](const Box& candidate) { return iou(candidate, target) >= 0.5f; });
                }
            }
        }
        targets.push_back(record.boxes);
    }
    return metrics(predictions, targets);
}
}  // namespace pcb
