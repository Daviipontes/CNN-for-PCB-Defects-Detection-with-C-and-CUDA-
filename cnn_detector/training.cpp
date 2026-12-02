#include "training.h"
#include "data.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>

namespace pcb {
namespace fs = std::filesystem;
namespace {
using Clock = std::chrono::steady_clock;

struct EpochProfile {
    bool enabled;
    double read = 0, prepare = 0, forward = 0, loss = 0;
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

std::vector<int> selectTiles(const std::vector<Tile>& candidates, std::mt19937& random) {
    std::vector<int> selected;
    std::vector<int> negatives;
    for (size_t index = 0; index < candidates.size(); ++index) {
        if (candidates[index].boxes.empty()) {
            negatives.push_back(static_cast<int>(index));
        } else {
            selected.push_back(static_cast<int>(index));
        }
    }

    // Todos os positivos entram; o fundo e amostrado novamente a cada epoca.
    const size_t negativeLimit = std::max(size_t(1), selected.size());
    std::shuffle(negatives.begin(), negatives.end(), random);
    negatives.resize(std::min(negatives.size(), negativeLimit));
    selected.insert(selected.end(), negatives.begin(), negatives.end());
    std::shuffle(selected.begin(), selected.end(), random);
    return selected;
}

void trainImage(Network& network, const Image& image, const std::vector<Box>& boxes,
                const TrainingConfig& config, std::mt19937& random, EpochLoss& epochLoss,
                EpochProfile& profile) {
    auto stage = profile.now();
    const auto candidates = tiles(image, boxes, config.tileSide, config.overlap);
    const auto selected = selectTiles(candidates, random);

    profile.record(profile.prepare, stage);
    for (size_t start = 0; start < selected.size(); start += config.batchSize) {
        const int batchSize = std::min(size_t(config.batchSize), selected.size() - start);
        {
            auto input = std::make_shared<Tensor>(batchSize, 1, config.tileSide, config.tileSide);
            std::vector<std::vector<Box>> targets;

            sync();  // Aguarda a inicializacao uma vez, antes de preencher todos os tiles.
            // A mesma transformacao deve ser aplicada aos pixels e as caixas.
            for (int batch = 0; batch < batchSize; ++batch) {
                const Tile& tile = candidates[selected[start + batch]];
                const bool flipX = random() % 2;
                const bool flipY = random() % 2;
                putTile(image, tile, input, batch, flipX, flipY);
                targets.push_back(flipBoxes(tile, flipX, flipY));
            }

            profile.record(profile.prepare, stage);
            network.zeroGrad();
            Tape tape;
            const auto predictions = network.forward(input, tape);
            profile.record(profile.forward, stage);
            const Loss loss = detectionLoss(predictions, targets, config.qualityScore);
            profile.record(profile.loss, stage);

            // A perda entrega gradientes as cabecas; a fita os leva ate o backbone.
            tape.backward();
            profile.record(profile.backward, stage);
            network.update(config.learningRate);
            epochLoss.add(loss, batchSize);
            profile.record(profile.optimizer, stage);
        }
        profile.record(profile.release, stage);
        ++profile.batches;
    }
}
}  // namespace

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
            trainImage(network, image, record.boxes, config, random, epochLoss, profile);

            if ((index + 1) % 10 == 0 || index + 1 == training.size()) {
                std::cout << "epoca " << epoch << " imagens " << index + 1 << '/'
                          << training.size() << " loss="
                          << epochLoss.total / std::max(epochLoss.samples, 1) << std::endl;
            }
        }

        // Validacao usa imagens completas, incluindo geracao e uniao de todos os tiles.
        const auto validationStart = Clock::now();
        const std::chrono::duration<double> trainTime = validationStart - trainStart;
        std::cout << "Treino da epoca: " << trainTime.count() << " s. "
                  << "Validando imagens completas..." << std::endl;
        const auto validationBuffers = bufferTimings();
        const Metrics validationMetrics = evaluate(network, config.datasetRoot, validation,
                                                    config.tileSide, config.overlap, &images);
        const std::chrono::duration<double> validationTime = Clock::now() - validationStart;
        std::cout << "Validacao: " << validationTime.count() << " s. "
                  << "AP50=" << validationMetrics.ap50
                  << " mAP50:95=" << validationMetrics.map << std::endl;
        if (config.cacheImages && epoch == 1) {
            constexpr double bytesPerMiB = 1024.0 * 1024.0;
            std::cout << "Cache RAM: " << images.size() << " imagens | "
                      << images.pixelBytes() / bytesPerMiB << " MiB de pixels" << std::endl;
        }
        if (config.profile) {
            std::cout << "Perfil treino (s), " << profile.batches << " lotes"
                      << " | leitura=" << profile.read
                      << " | preparo=" << profile.prepare
                      << " | zerar gradientes + forward=" << profile.forward
                      << " | perda=" << profile.loss
                      << " | backward=" << profile.backward
                      << " | Adam=" << profile.optimizer
                      << " | liberar lote=" << profile.release << '\n';
            printBuffers("treino", trainBuffers, validationBuffers);
            printBuffers("validacao", validationBuffers, bufferTimings());
        }


        network.save((output / "last.bin").string(), config.tileSide, config.overlap);
        if (validationMetrics.ap50 > bestAP) {
            bestAP = validationMetrics.ap50;
            network.save((output / "best.bin").string(), config.tileSide, config.overlap);
        }

        history << epoch << ',' << epochLoss.total / epochLoss.samples << ','
                << epochLoss.classification / epochLoss.samples << ','
                << epochLoss.localization / epochLoss.samples << ','
                << validationMetrics.ap50 << ',' << validationMetrics.map << '\n';
        history.flush();
        if (!history) {
            throw std::runtime_error("Falha gravando historico");
        }
    }
}
}  // namespace pcb
