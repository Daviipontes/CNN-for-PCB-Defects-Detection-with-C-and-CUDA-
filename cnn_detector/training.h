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
    int epochs = 30;
    int tileSide = 256;
    int batchSize = 4;
    int overlap = 64;
    float learningRate = 0.001f;
};

void trainDetector(const TrainingConfig& config);
}  // namespace pcb
