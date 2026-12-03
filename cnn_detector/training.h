#pragma once
#include "backend.h"
#include <string>

namespace pcb {
struct TrainingConfig {
    std::string datasetRoot;
    std::string splitDirectory;
    std::string outputDirectory;
    std::string resumeCheckpoint;
    ConvolutionBackend convolutionBackend = ConvolutionBackend::Manual;
    bool profile = false;
    bool cacheImages = false;
    bool qualityScore = false;
    bool p2 = false;
    int epochs = 50;
    int tileSide = 256;
    int batchSize = 4;
    int overlap = 64;
    float learningRate = 0.001f;
};

void trainDetector(const TrainingConfig& config);
// Aquecimento linear de 10% a 100% na primeira epoca e decaimento cosseno ate 5% da taxa base.
// epochsDone e fracionario: 2.5 significa metade da terceira epoca.
float scheduledLearningRate(const TrainingConfig& config, double epochsDone);
}  // namespace pcb
