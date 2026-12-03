#include "training.h"
#include "data.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>

namespace pcb {
namespace fs = std::filesystem;
namespace {
using Clock = std::chrono::steady_clock;
constexpr int PositivePasses = 2;

struct EpochProfile {
    bool enabled;
    double read = 0, prepare = 0, mining = 0, forward = 0, loss = 0;
    double backward = 0, optimizer = 0, release = 0;
    size_t batches = 0;

    Clock::time_point now() const {
        return enabled ? Clock::now() : Clock::time_point{};
    }

    void record(double& seconds, Clock::time_point& start) const {
        if (!enabled) return;
        const auto end = Clock::now();
        seconds += std::chrono::duration<double>(end - start).count();
        start = end;
    }
};

void printBuffers(const char* phase, BufferTimings begin, BufferTimings end) {
    std::cout << "Perfil buffers " << phase
              << " | alocar=" << end.allocationSeconds - begin.allocationSeconds
              << " s (" << end.allocations - begin.allocations << ")"
              << " | liberar=" << end.releaseSeconds - begin.releaseSeconds
              << " s (" << end.releases - begin.releases << ")\n";
}

struct EpochLoss {
    double total = 0;
    double classification = 0;
    double localization = 0;
    int samples = 0;

    void add(const Loss& loss, int batchSize) {
        total += loss.total() * batchSize;
        classification += loss.classification * batchSize;
        localization += loss.localization * batchSize;
        samples += batchSize;
    }
};

void validateConfig(const TrainingConfig& config) {
    if (config.epochs < 1 || config.tileSide < 32 || config.tileSide > 4096 ||
        config.tileSide % 32 || config.batchSize < 1 || config.batchSize > 128 ||
        config.overlap < 0 || config.overlap >= config.tileSide ||
        config.validateEvery < 1 || config.negativesPerPositive < 0 ||
        config.negativesPerPositive > 16 ||
        !std::isfinite(config.learningRate) || config.learningRate <= 0) {
        throw std::runtime_error("Configuracao de treino invalida");
    }
}

void ensureSeparated(const std::vector<Record>& training,
                     const std::vector<Record>& validation) {
    std::set<std::string> trainingGroups;
    for (const Record& record : training) {
        trainingGroups.insert(record.group);
    }
    for (const Record& record : validation) {
        if (trainingGroups.count(record.group)) {
            throw std::runtime_error("Vazamento treino/validacao na placa " + record.group);
        }
    }
}

// pcb nao tem orientacao preferida e a iluminacao muda entre fotos
Augmentation randomAugmentation(std::mt19937& random) {
    std::uniform_real_distribution<float> contrast(.75f, 1.25f);
    std::uniform_real_distribution<float> brightness(-.1f, .1f);
    Augmentation augmentation;
    augmentation.flipX = random() % 2;
    augmentation.flipY = random() % 2;
    augmentation.transpose = random() % 2;
    augmentation.contrast = contrast(random);
    augmentation.brightness = brightness(random);
    return augmentation;
}

// inicio de um recorte de lado `side` q contem [low, high) dentro de [0, length).
// se o defeito for maior q o tile o recorte fica dentro dele
int randomStart(float low, float high, int length, int side, std::mt19937& random) {
    const int maxStart = std::max(0, length - side);
    int first = std::clamp(int(std::ceil(high)) - side, 0, maxStart);
    int last = std::clamp(int(std::floor(low)), 0, maxStart);
    if (first > last) std::swap(first, last);
    return std::uniform_int_distribution<int>(first, last)(random);
}

// maior logit de classe em qq posicao do recorte: qnto maior, mais o modelo confunde esse fundo com defeito.
// so forward, sem backward e sem aumento
std::vector<float> backgroundScores(Network& network, const Image& image,
                                    const std::vector<Tile>& crops, int side, int maxBatch) {
    std::vector<float> scores;
    for (size_t start = 0; start < crops.size(); start += maxBatch) {
        const int batchSize = std::min(size_t(maxBatch), crops.size() - start);
        auto input = std::make_shared<Tensor>(batchSize, 1, side, side);
        sync();
        for (int batch = 0; batch < batchSize; ++batch) {
            putTile(image, crops[start + batch], input, batch);
        }
        Tape tape;
        const auto levels = network.forward(input, tape);
        for (int batch = 0; batch < batchSize; ++batch) {
            float best = -std::numeric_limits<float>::infinity();
            for (const Level& level : levels) {
                const size_t perImage = size_t(Classes) * level.cls->h * level.cls->w;
                const float* logits = level.cls->value->p + batch * perImage;
                best = std::max(best, *std::max_element(logits, logits + perImage));
            }
            scores.push_back(best);
        }
    }
    return scores;
}

// fundo do lote: com mineracao sorteia o dobro, fica com a metade de maior escore e completa com aleatorios
// pra nao treinar so caso extremo
std::vector<Tile> selectBackground(Network& network, const Image& image,
                                   const std::vector<Box>& boxes, const TrainingConfig& config,
                                   int count, std::mt19937& random) {
    if (!config.hardNegatives) {
        return backgroundCrops(image, boxes, config.tileSide, count, random);
    }
    auto candidates = backgroundCrops(image, boxes, config.tileSide, 2 * count, random);
    if (int(candidates.size()) <= count) return candidates;
    const auto scores = backgroundScores(network, image, candidates, config.tileSide,
                                         config.batchSize);
    std::vector<int> order(candidates.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return scores[a] > scores[b]; });
    const int hard = (count + 1) / 2;
    std::shuffle(order.begin() + hard, order.end(), random);
    std::vector<Tile> selected;
    for (int index = 0; index < count; ++index) {
        selected.push_back(std::move(candidates[order[index]]));
    }
    return selected;
}

void trainImage(Network& network, const Image& image, const std::vector<Box>& boxes,
                const TrainingConfig& config, float learningRate, std::mt19937& random,
                EpochLoss& epochLoss, EpochProfile& profile) {
    auto stage = profile.now();
    // duas passadas pra cada defeito aparecer em pelo menos 2 recortes por epoca
    std::vector<Tile> selected;
    for (int pass = 0; pass < PositivePasses; ++pass) {
        for (auto& tile : positiveCrops(image, boxes, config.tileSide, random)) {
            selected.push_back(std::move(tile));
        }
    }
    profile.record(profile.prepare, stage);
    // imagem sem defeito tbm entra com fundo
    const int negatives = config.negativesPerPositive * std::max<int>(1, selected.size());
    for (auto& tile : selectBackground(network, image, boxes, config, negatives, random)) {
        selected.push_back(std::move(tile));
    }
    profile.record(profile.mining, stage);
    std::shuffle(selected.begin(), selected.end(), random);

    for (size_t start = 0; start < selected.size(); start += config.batchSize) {
        const int batchSize = std::min(size_t(config.batchSize), selected.size() - start);
        {  // escopo proprio pra liberacao dos tensores contar no profile.release
            auto input = std::make_shared<Tensor>(batchSize, 1, config.tileSide, config.tileSide);
            std::vector<std::vector<Box>> targets;

            sync();
            for (int batch = 0; batch < batchSize; ++batch) {
                const Tile& tile = selected[start + batch];
                const Augmentation augmentation = randomAugmentation(random);
                putTile(image, tile, input, batch, augmentation);
                targets.push_back(transformBoxes(tile, augmentation));
            }

            profile.record(profile.prepare, stage);
            network.zeroGrad();
            Tape tape;
            const auto predictions = network.forward(input, tape);
            profile.record(profile.forward, stage);
            const Loss loss = detectionLoss(predictions, targets, config.qualityScore);
            profile.record(profile.loss, stage);
            tape.backward();
            profile.record(profile.backward, stage);
            network.update(learningRate);
            epochLoss.add(loss, batchSize);
            profile.record(profile.optimizer, stage);
        }
        profile.record(profile.release, stage);
        ++profile.batches;
    }
}

}  // namespace

std::vector<Tile> positiveCrops(const Image& image, const std::vector<Box>& boxes, int side,
                                std::mt19937& random) {
    std::vector<int> order(boxes.size());
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), random);
    std::vector<Tile> crops;
    for (int index : order) {
        const Box& box = boxes[index];
        const bool covered = std::any_of(crops.begin(), crops.end(), [&](const Tile& tile) {
            return box.x1 >= tile.x && box.y1 >= tile.y &&
                   box.x2 <= tile.x + tile.validW && box.y2 <= tile.y + tile.validH;
        });
        if (covered) continue;
        crops.push_back(cropTile(image, boxes,
                                 randomStart(box.x1, box.x2, image.w, side, random),
                                 randomStart(box.y1, box.y2, image.h, side, random), side));
    }
    return crops;
}

std::vector<Tile> backgroundCrops(const Image& image, const std::vector<Box>& boxes, int side,
                                  int count, std::mt19937& random) {
    std::vector<Tile> crops;
    std::uniform_int_distribution<int> xs(0, std::max(0, image.w - side));
    std::uniform_int_distribution<int> ys(0, std::max(0, image.h - side));
    // tentativas limitadas, imagem pequena ou cheia de defeito pode nao ter fundo
    for (int attempt = 0; attempt < 50 * count && int(crops.size()) < count; ++attempt) {
        Tile tile = cropTile(image, boxes, xs(random), ys(random), side);
        if (tile.boxes.empty()) crops.push_back(std::move(tile));
    }
    return crops;
}

float scheduledLearningRate(const TrainingConfig& config, double epochsDone) {
    constexpr double InitialWarmupFraction = 0.1;
    constexpr double FinalFraction = 0.05;
    const double pi = std::acos(-1.0);
    const double warmup = std::min(1.0, InitialWarmupFraction + (1 - InitialWarmupFraction) * epochsDone);
    const double cosine = 0.5 * (1 + std::cos(pi * epochsDone / config.epochs));
    return static_cast<float>(config.learningRate * warmup *
                              (FinalFraction + (1 - FinalFraction) * cosine));
}

void trainDetector(const TrainingConfig& config) {
    validateConfig(config);
    setConvolutionBackend(config.convolutionBackend);
    std::cout << "Backend: " << backendName() << std::endl;
    std::cout << "Escore de classe: " << (config.qualityScore ? "IoU (Quality Focal Loss)" : "binario (Focal Loss)") << std::endl;
    const fs::path splits(config.splitDirectory);
    const fs::path output(config.outputDirectory);
    auto training = readManifest(config.datasetRoot, (splits / "train.tsv").string());
    const auto validation = readManifest(config.datasetRoot, (splits / "val.tsv").string());
    ensureSeparated(training, validation);

    fs::create_directories(output);
    if (fs::exists(output / "last.bin") || fs::exists(output / "best.bin")) {
        throw std::runtime_error("Pasta de saida ja contem modelos; use uma pasta nova");
    }

    Network network(42, config.p2);
    if (!config.resumeCheckpoint.empty()) {
        int savedSide;
        int savedOverlap;
        network.load(config.resumeCheckpoint, savedSide, savedOverlap);
        if (config.p2 && !network.hasP2()) {
            throw std::runtime_error("--p2 exige treino novo ou checkpoint com P2");
        }
        if (savedSide != config.tileSide || savedOverlap != config.overlap) {
            throw std::runtime_error("Retomada exige mesmo tile/overlap");
        }
    }

    std::cout << "Strides da FPN: " << (network.hasP2() ? "4, 8, 16, 32" : "8, 16, 32") << std::endl;
    std::cout << "Blocos residuais: " << (network.hasResidual() ? "sim" : "nao") << std::endl;
    std::mt19937 random(42);
    double bestAP = -1;
    std::ofstream history(output / "history.csv");
    if (!history) {
        throw std::runtime_error("Falha abrindo historico");
    }
    history << "epoch,loss,classification,localization,val_ap50,val_map50_95\n";

    ImageCache images(config.cacheImages);
    enableBufferProfiling(config.profile);
    for (int epoch = 1; epoch <= config.epochs; ++epoch) {
        EpochProfile profile{config.profile};
        const auto trainBuffers = bufferTimings();
        const auto trainStart = Clock::now();
        std::shuffle(training.begin(), training.end(), random);
        EpochLoss epochLoss;
        for (size_t index = 0; index < training.size(); ++index) {
            const Record& record = training[index];
            const auto imagePath = fs::path(config.datasetRoot) / record.image;
            auto readStart = profile.now();
            const Image& image = images.load(imagePath.string());
            profile.record(profile.read, readStart);
            const double epochsDone = epoch - 1 + double(index) / training.size();
            const float learningRate = scheduledLearningRate(config, epochsDone);
            trainImage(network, image, record.boxes, config, learningRate, random, epochLoss, profile);

            if ((index + 1) % 10 == 0 || index + 1 == training.size()) {
                std::cout << "epoca " << epoch << " imagens " << index + 1 << '/'
                          << training.size() << " loss="
                          << epochLoss.total / std::max(epochLoss.samples, 1)
                          << " lr=" << learningRate << std::endl;
            }
        }

        // valida em imagens inteiras com a mesma grade de tiles e nms da inferencia, a cada n epocas (--val-every)
        // e sempre na ultima
        const bool validate = epoch % config.validateEvery == 0 || epoch == config.epochs;
        const auto validationStart = Clock::now();
        const std::chrono::duration<double> trainTime = validationStart - trainStart;
        std::cout << "Treino da epoca: " << trainTime.count() << " s."
                  << (validate ? " Validando imagens completas..." : " Validacao pulada.")
                  << std::endl;
        const auto validationBuffers = bufferTimings();
        Metrics validationMetrics;
        if (validate) {
            validationMetrics = evaluate(network, config.datasetRoot, validation,
                                         config.tileSide, config.overlap, &images);
            const std::chrono::duration<double> validationTime = Clock::now() - validationStart;
            std::cout << "Validacao: " << validationTime.count() << " s. "
                      << "AP50=" << validationMetrics.ap50
                      << " mAP50:95=" << validationMetrics.map
                      << " precision=" << validationMetrics.precision
                      << " recall=" << validationMetrics.recall << std::endl;
        }
        if (config.cacheImages && epoch == 1) {
            constexpr double bytesPerMiB = 1024.0 * 1024.0;
            std::cout << "Cache RAM: " << images.size() << " imagens | "
                      << images.pixelBytes() / bytesPerMiB << " MiB de pixels" << std::endl;
        }
        if (config.profile) {
            std::cout << "Perfil treino (s), " << profile.batches << " lotes"
                      << " | leitura=" << profile.read
                      << " | preparo=" << profile.prepare
                      << " | mineracao de fundo=" << profile.mining
                      << " | zerar gradientes + forward=" << profile.forward
                      << " | perda=" << profile.loss
                      << " | backward=" << profile.backward
                      << " | Adam=" << profile.optimizer
                      << " | liberar lote=" << profile.release << '\n';
            printBuffers("treino", trainBuffers, validationBuffers);
            if (validate) printBuffers("validacao", validationBuffers, bufferTimings());
        }

        network.save((output / "last.bin").string(), config.tileSide, config.overlap);
        if (validate && validationMetrics.ap50 > bestAP) {
            bestAP = validationMetrics.ap50;
            network.save((output / "best.bin").string(), config.tileSide, config.overlap);
        }

        // epoca sem validacao deixa essas colunas vazias
        history << epoch << ',' << epochLoss.total / epochLoss.samples << ','
                << epochLoss.classification / epochLoss.samples << ','
                << epochLoss.localization / epochLoss.samples << ',';
        if (validate) history << validationMetrics.ap50 << ',' << validationMetrics.map;
        else history << ',';
        history << '\n';
        history.flush();
        if (!history) {
            throw std::runtime_error("Falha gravando historico");
        }
    }
}
}  // namespace pcb
