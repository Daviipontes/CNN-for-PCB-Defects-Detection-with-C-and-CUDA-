#pragma once
#include "backend.h"
#include "data.h"
#include <random>
#include <string>
#include <vector>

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
    int overlap = 64;  // so na validacao/inferencia, o treino usa recorte aleatorio
    float learningRate = 0.001f;
    int validateEvery = 1;         // valida nas epocas multiplas disso e sempre na ultima
    int negativesPerPositive = 3;  // recortes so de fundo pra cada recorte com defeito
    bool hardNegatives = true;     // metade do fundo vem dos recortes com maior escore do modelo
};

void trainDetector(const TrainingConfig& config);
// warmup linear de 10% a 100% na 1a epoca e depois cosseno ate 5% da taxa base.
// as epocas sao fracionarias: 2.5 = metade da 3a epoca
float scheduledLearningRate(const TrainingConfig& config, double epochsDone);
// um recorte por defeito q ainda nao ficou inteiro num recorte anterior, numa posicao sorteada q deixa
// o defeito inteiro no tile (se couber) e o tile dentro da imagem
std::vector<Tile> positiveCrops(const Image& image, const std::vector<Box>& boxes, int side,
                                std::mt19937& random);
// ate `count` recortes em posicao uniforme q nao encostam em nenhuma caixa
std::vector<Tile> backgroundCrops(const Image& image, const std::vector<Box>& boxes, int side,
                                  int count, std::mt19937& random);
}  // namespace pcb
