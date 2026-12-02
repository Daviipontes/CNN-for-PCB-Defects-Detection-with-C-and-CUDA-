#pragma once
#include "model.h"
#include <cstdint>
#include <array>
#include <string>
#include <vector>
#include <unordered_map>

namespace pcb {
extern const char* const classNames[Classes];
struct Image {
    int w = 0, h = 0;
    std::vector<uint8_t> pixels;
};
// Armazena pixels decodificados por caminho, independentemente da ordem do treino.
class ImageCache {
public:
    explicit ImageCache(bool enabled) : enabled_(enabled) {}
    const Image& load(const std::string& path);
    size_t pixelBytes() const { return pixelBytes_; }
    size_t size() const { return images_.size(); }

private:
    bool enabled_;
    Image current_;
    std::unordered_map<std::string, Image> images_;
    size_t pixelBytes_ = 0;
};
struct Record {
    std::string image, xml, group;
    std::vector<Box> boxes;
};
struct Tile {
    int x, y, side, validW, validH;
    std::vector<Box> boxes;
};
Image readImage(const std::string& path);
Record readAnnotation(const std::string& xmlPath, const std::string& relativeXml = "");
std::vector<Record> readManifest(const std::string& root, const std::string& manifest);
void prepare(const std::string& root, const std::string& out, unsigned seed = 42);
std::vector<Tile> tiles(const Image& image, const std::vector<Box>& boxes, int side, int overlap);
// A CPU escreve no tensor. Sincronize uma vez antes de preencher o lote.
void putTile(const Image& image, const Tile& tile, TensorPtr input, int batch, bool flipX = false, bool flipY = false);
std::vector<Box> flipBoxes(const Tile& tile, bool flipX, bool flipY);
enum ProposalStage { Raw, Confidence, TileNms, TileLimit, ImageNms, ImageLimit, ProposalStageCount };
using ProposalTrace = std::array<std::vector<Box>, ProposalStageCount>;

std::vector<Box> infer(Network& net, const Image& image, int side, int overlap, float threshold = .05f,
                       ProposalTrace* trace = nullptr);
struct Metrics {
    double ap50 = 0, map = 0, precision = 0, recall = 0;
    int truth = 0, predicted = 0;
    int localizedAt50 = 0, correctClassAmongLocalized = 0;
};
Metrics metrics(const std::vector<std::vector<Box> >& predictions, const std::vector<std::vector<Box> >& truth);
struct CandidateCoverage {
    std::array<size_t, ProposalStageCount> candidates{};
    std::array<size_t, ProposalStageCount> covered{};
};
Metrics evaluate(Network& net, const std::string& root, const std::vector<Record>& records, int side, int overlap, ImageCache* cache = nullptr,
                 CandidateCoverage* coverage = nullptr);
}
