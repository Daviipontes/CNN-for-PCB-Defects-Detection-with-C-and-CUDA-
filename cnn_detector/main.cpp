#include "data.h"
#include "training.h"

#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>

using namespace pcb;
namespace {
int parseInteger(const char* text) {
    size_t consumed;
    int value = std::stoi(text, &consumed);
    if (consumed != std::string(text).size()) {
        throw std::runtime_error("Inteiro invalido: " + std::string(text));
    }
    return value;
}

float parseReal(const char* text) {
    size_t consumed;
    float value = std::stof(text, &consumed);
    if (consumed != std::string(text).size() || !std::isfinite(value)) {
        throw std::runtime_error("Numero invalido: " + std::string(text));
    }
    return value;
}

TrainingConfig trainingArguments(int argc, char** argv) {
    if (argc < 5 || argc > 20) {
        throw std::runtime_error(
            "train ROOT SPLITS OUT [epochs=50] [tile=256] [batch=4] "
            "[overlap=64] [lr=0.001] [resume.bin] [--backend=manual|cudnn] [--profile] [--cache-images] "
            "[--quality-score] [--p2] [--val-every=1] [--negatives=3] [--no-hard-negatives]");
    }
    TrainingConfig config;
    config.datasetRoot = argv[2];
    config.splitDirectory = argv[3];
    config.outputDirectory = argv[4];
    int positional = 0;
    for (int index = 5; index < argc; ++index) {
        const std::string option = argv[index];
        if (option == "--p2") {
            config.p2 = true;
        } else if (option == "--quality-score") {
            config.qualityScore = true;
        } else if (option == "--profile") {
            config.profile = true;
        } else if (option.rfind("--val-every=", 0) == 0) {
            config.validateEvery = parseInteger(option.c_str() + 12);
        } else if (option.rfind("--negatives=", 0) == 0) {
            config.negativesPerPositive = parseInteger(option.c_str() + 12);
        } else if (option == "--no-hard-negatives") {
            config.hardNegatives = false;
        } else if (option == "--cache-images") {
            config.cacheImages = true;
        } else if (option == "--backend=manual") {
            config.convolutionBackend = ConvolutionBackend::Manual;
        } else if (option == "--backend=cudnn") {
            config.convolutionBackend = ConvolutionBackend::CuDNN;
        } else if (option.rfind("--", 0) != 0 && positional < 6) {
            switch (positional++) {
                case 0: config.epochs = parseInteger(argv[index]); break;
                case 1: config.tileSide = parseInteger(argv[index]); break;
                case 2: config.batchSize = parseInteger(argv[index]); break;
                case 3: config.overlap = parseInteger(argv[index]); break;
                case 4: config.learningRate = parseReal(argv[index]); break;
                case 5: config.resumeCheckpoint = option; break;
            }
        } else {
            throw std::runtime_error("Opcao desconhecida: " + option);
        }
    }
    return config;
}

void detectCommand(int argc, char** argv) {
    if (argc < 5 || argc > 6) {
        throw std::runtime_error("detect MODEL IMAGE CSV [confidence=0.25]");
    }
    const float threshold = argc == 6 ? parseReal(argv[5]) : 0.25f;
    if (threshold < 0 || threshold > 1) {
        throw std::runtime_error("Confianca fora de [0,1]");
    }

    Network network;
    int tileSide;
    int overlap;
    network.load(argv[2], tileSide, overlap);
    const auto predictions = infer(network, readImage(argv[3]), tileSide, overlap, threshold);

    std::ofstream csv(argv[4]);
    if (!csv) {
        throw std::runtime_error("Nao foi possivel criar CSV");
    }
    csv << "classe,confianca,xmin,ymin,xmax,ymax\n";
    for (const Box& box : predictions) {
        csv << classNames[box.cls] << ',' << box.score << ','
            << box.x1 << ',' << box.y1 << ',' << box.x2 << ',' << box.y2 << '\n';
    }
    csv.close();
    if (!csv) {
        throw std::runtime_error("Falha gravando CSV");
    }
    std::cout << predictions.size() << " deteccoes em " << argv[4] << '\n';
}

void evaluateCommand(int argc, char** argv) {
    if (argc < 5 || argc > 7) {
        throw std::runtime_error(
            "evaluate MODEL ROOT MANIFEST [--backend=manual|cudnn] [--proposal-recall]");
    }
    bool proposalRecall = false;
    for (int index = 5; index < argc; ++index) {
        const std::string option = argv[index];
        if (option == "--proposal-recall") {
            proposalRecall = true;
        } else if (option == "--backend=cudnn") {
            setConvolutionBackend(ConvolutionBackend::CuDNN);
        } else if (option == "--backend=manual") {
            setConvolutionBackend(ConvolutionBackend::Manual);
        } else {
            throw std::runtime_error("Opcao desconhecida: " + option);
        }
    }
    std::cout << "Backend: " << backendName() << std::endl;
    Network network;
    int tileSide;
    int overlap;
    network.load(argv[2], tileSide, overlap);
    const auto records = readManifest(argv[3], argv[4]);
    CandidateCoverage coverage;
    const Metrics result = evaluate(network, argv[3], records, tileSide, overlap, nullptr,
                                    proposalRecall ? &coverage : nullptr);
    if (proposalRecall) {
        const std::array<const char*, ProposalStageCount> labels{
            "Antes dos filtros",
            "Apos corte de confianca (0.001)",
            "Apos NMS por tile (sem limite)",
            "Apos limite de 300 por tile",
            "Apos NMS da placa (sem limite final)",
            "Apos limite final de 300 por placa"
        };
        std::cout << "Cobertura sem classe (IoU >= 0.50) por etapa\n";
        for (size_t stage = 0; stage < labels.size(); ++stage) {
            const auto covered = coverage.covered[stage];
            std::cout << labels[stage] << " | caixas=" << coverage.candidates[stage]
                      << " | defeitos cobertos=" << covered << '/' << result.truth;
            if (result.truth > 0) {
                std::cout << " (" << 100.0 * covered / result.truth << "%)";
            }
            if (stage > 0) {
                std::cout << " | perda nesta etapa=" << coverage.covered[stage - 1] - covered;
            }
            std::cout << '\n';
        }
    }
    std::cout << "AP50=" << result.ap50 << " mAP50:95=" << result.map
              << " precision=" << result.precision << " recall=" << result.recall
              << " anotados=" << result.truth << " previstos=" << result.predicted << '\n';
    std::cout << "Recall de localizacao (IoU >= 0.50, sem classe): "
              << result.localizedAt50 << '/' << result.truth;
    if (result.truth > 0) {
        std::cout << " = " << 100.0 * result.localizedAt50 / result.truth << '%';
    }
    std::cout << "\nAcerto de classe entre caixas localizadas: "
              << result.correctClassAmongLocalized << '/' << result.localizedAt50;
    if (result.localizedAt50 > 0) {
        std::cout << " = "
                  << 100.0 * result.correctClassAmongLocalized / result.localizedAt50 << '%';
    } else {
        std::cout << " (sem caixas localizadas)";
    }
    std::cout << '\n';
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            throw std::runtime_error(
                "Comandos: prepare, train, detect, evaluate. Consulte README.md.");
        }

        const std::string command = argv[1];
        if (command != "train" && command != "evaluate") std::cout << "Backend: " << backendName() << std::endl;
        if (command == "prepare") {
            if (argc < 4 || argc > 5) {
                throw std::runtime_error("prepare ROOT SPLITS [seed=42]");
            }
            prepare(argv[2], argv[3], argc == 5 ? parseInteger(argv[4]) : 42);
            std::cout << "Manifests criados em " << argv[3] << '\n';
        } else if (command == "train") {
            trainDetector(trainingArguments(argc, argv));
        } else if (command == "detect") {
            detectCommand(argc, argv);
        } else if (command == "evaluate") {
            evaluateCommand(argc, argv);
        } else {
            throw std::runtime_error("Comando desconhecido: " + command);
        }
    } catch (const std::exception& error) {
        std::cerr << "Erro: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
