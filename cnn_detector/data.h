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
// desativado nao guarda nada: a ref q o load() devolve so vale ate a proxima chamada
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
    std::string image, xml;
    std::string group;  // placa-base, mesmo grupo nunca fica em conjuntos diferentes
    std::vector<Box> boxes;
};
struct Tile {
    int x, y, side;
    int validW, validH;  // parte dentro da imagem, o resto do tile é padding zero
    std::vector<Box> boxes;  // coords do tile, cortadas na parte visivel
};
Image readImage(const std::string& path);
Record readAnnotation(const std::string& xmlPath, const std::string& relativeXml = "");
std::vector<Record> readManifest(const std::string& root, const std::string& manifest);
void prepare(const std::string& root, const std::string& out, unsigned seed = 42);
// se sobrar menos q essa fracao da area no tile, a caixa cortada vira regiao ignorada
constexpr float MinVisibleFraction = 0.5f;
// tile de lado `side` com canto em (x, y), caixas cortadas na parte visivel
Tile cropTile(const Image& image, const std::vector<Box>& boxes, int x, int y, int side);
std::vector<Tile> tiles(const Image& image, const std::vector<Box>& boxes, int side, int overlap);
// flips + transposicao dao as 8 orientacoes de 90 graus, contraste e brilho so mexem nos pixels. o padrao é identidade
struct Augmentation {
    bool flipX = false, flipY = false, transpose = false;
    float contrast = 1, brightness = 0;
};
// escreve pela cpu, chama sync() uma vez antes de encher o lote
void putTile(const Image& image, const Tile& tile, TensorPtr input, int batch,
             const Augmentation& augmentation = {});
// mesma transformacao geometrica dos pixels so q nas caixas do tile
std::vector<Box> transformBoxes(const Tile& tile, const Augmentation& augmentation);
enum ProposalStage { Raw, Confidence, TileNms, TileLimit, ImageNms, ImageLimit, ProposalStageCount };
// caixas q sobram em cada etapa, usado no evaluate --proposal-recall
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
}  // namespace pcb
