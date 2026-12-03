#include "data.h"
#include "third_party/stb_image.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <map>
#include <limits>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>

namespace pcb {
namespace fs = std::filesystem;
const char* const classNames[Classes] = { "Missing_hole", "Mouse_bite", "Open_circuit", "Short", "Spur", "Spurious_copper" };
namespace {
std::string lower(std::string s) {
    for (auto& c : s) {
        c = std::tolower(static_cast<unsigned char>(c));
    }
    return s;
}

std::string tag(const std::string& s, const std::string& name) {
    auto a = s.find("<" + name + ">");
    if (a == std::string::npos) {
        throw std::runtime_error("XML sem " + name);
    }
    a += name.size() + 2;
    auto b = s.find("</" + name + ">", a);
    if (b == std::string::npos) {
        throw std::runtime_error("XML incompleto");
    }
    return s.substr(a, b - a);
}

float number(const std::string& s) {
    size_t n = 0;
    float v = std::stof(s, &n);
    if (n != s.size() || !std::isfinite(v)) {
        throw std::runtime_error("Coordenada invalida");
    }
    return v;
}

void safeRelative(const std::string& name) {
    fs::path p(name);
    if (p.empty() || p.is_absolute()) {
        throw std::runtime_error("Caminho relativo esperado");
    }
    for (const auto& c : p) {
        if (c == "..") {
            throw std::runtime_error("Caminho fora do dataset");
        }
    }
}

// ultimo tile encosta na borda pra nao sobrar pixel sem cobrir
std::vector<int> starts(int length, int side, int overlap) {
    std::vector<int> a{ 0 };
    while (a.back() + side < length) {
        int next = std::min(a.back() + side - overlap, length - side);
        if (next <= a.back()) {
            break;
        }
        a.push_back(next);
    }
    return a;
}

}  // namespace

Image readImage(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Nao foi possivel abrir " + path);
    }
    std::vector<uint8_t> bytes{ std::istreambuf_iterator<char>(file), {} };
    Image image;
    int channels = 0;
    auto* p = stbi_load_from_memory(bytes.data(), int(bytes.size()), &image.w, &image.h, &channels, 1);
    if (!p) {
        throw std::runtime_error("Imagem invalida: " + path);
    }
    image.pixels.assign(p, p + size_t(image.w) * image.h);
    stbi_image_free(p);
    return image;
}

const Image& ImageCache::load(const std::string& path) {
    if (!enabled_) {
        current_ = readImage(path);
        return current_;
    }
    const auto cached = images_.find(path);
    if (cached != images_.end()) {
        return cached->second;
    }
    const auto inserted = images_.emplace(path, readImage(path)).first;
    pixelBytes_ += inserted->second.pixels.size();
    return inserted->second;
}

Record readAnnotation(const std::string& xmlPath, const std::string& relativeXml) {
    std::ifstream file(xmlPath);
    if (!file) {
        throw std::runtime_error("Nao foi possivel abrir " + xmlPath);
    }
    std::string xml{ std::istreambuf_iterator<char>(file), {} };
    Record record;
    record.xml = relativeXml;
    record.image = tag(xml, "filename");
    safeRelative(record.image);
    // convencao do pcb_dataset: placa-base é o prefixo antes do primeiro '_' (01_short_01.jpg -> 01)
    record.group = fs::path(record.image).stem().string();
    record.group = record.group.substr(0, record.group.find('_'));
    size_t position = 0;
    // a classe é de cada objeto, nao da pasta da imagem
    while ((position = xml.find("<object>", position)) != std::string::npos) {
        auto end = xml.find("</object>", position);
        if (end == std::string::npos) {
            throw std::runtime_error("Objeto XML incompleto");
        }
        std::string o = xml.substr(position, end - position);
        position = end + 9;
        std::string name = lower(tag(o, "name"));
        int cls = -1;
        for (int c = 0; c < Classes; ++c) {
            if (name == lower(classNames[c])) {
                cls = c;
            }
        }
        if (cls < 0) {
            throw std::runtime_error("Classe desconhecida: " + name);
        }
        auto box = tag(o, "bndbox");
        // voc é 1-based inclusivo -> 0-based com fim exclusivo
        Box b{ number(tag(box, "xmin")) - 1, number(tag(box, "ymin")) - 1, number(tag(box, "xmax")), number(tag(box, "ymax")), cls, 1 };
        if (b.x1 < 0 || b.y1 < 0 || b.x2 <= b.x1 || b.y2 <= b.y1) {
            throw std::runtime_error("Caixa XML invalida");
        }
        record.boxes.push_back(b);
    }
    return record;
}

void prepare(const std::string& root, const std::string& out, unsigned seed) {
    std::vector<Record> records;
    std::set<std::string> groups;
    for (const auto& entry : fs::recursive_directory_iterator(fs::path(root) / "Annotations")) {
        if (!entry.is_regular_file() || entry.path().extension() != ".xml") {
            continue;
        }
        auto relativePath = fs::relative(entry.path(), root).generic_string();
        auto record = readAnnotation(entry.path().string(), relativePath);
        record.image = (fs::path("images") / entry.path().parent_path().filename() / record.image).generic_string();
        if (!fs::is_regular_file(fs::path(root) / record.image)) {
            throw std::runtime_error("Imagem ausente: " + record.image);
        }
        groups.insert(record.group);
        records.push_back(record);
    }
    if (groups.size() < 3) {
        throw std::runtime_error("Sao necessarias pelo menos 3 placas-base para treino/validacao/teste");
    }
    std::sort(records.begin(), records.end(), [](const Record& a, const Record& b){
                  return a.xml < b.xml;
              });
    // divide por placa-base e nao por imagem: fotos da mesma placa tem o mesmo fundo e iam vazar entre treino e teste.
    // ordena antes pra depender so da semente
    std::vector<std::string> order(groups.begin(), groups.end());
    std::mt19937 rng(seed);
    std::shuffle(order.begin(), order.end(), rng);
    int test = std::max(1, int(std::lround(order.size() * .15))), val = std::max(1, int(std::lround(order.size() * .15)));
    fs::create_directories(out);
    std::ofstream train(fs::path(out) / "train.tsv"), valid(fs::path(out) / "val.tsv"), testing(fs::path(out) / "test.tsv");
    if (!train || !valid || !testing) {
        throw std::runtime_error("Falha criando manifests");
    }
    for (const auto& record : records) {
        int idx = std::find(order.begin(), order.end(), record.group) - order.begin();
        auto& file = idx < test ? testing : idx < test + val ? valid : train;
        file << record.image << '\t' << record.xml << '\t' << record.group << '\n';
    }
    train.close();
    valid.close();
    testing.close();
    if (!train || !valid || !testing) {
        throw std::runtime_error("Falha gravando manifests");
    }
}

std::vector<Record> readManifest(const std::string& root, const std::string& manifest) {
    std::ifstream file(manifest);
    if (!file) {
        throw std::runtime_error("Nao foi possivel abrir " + manifest);
    }
    std::vector<Record> records;
    std::set<std::string> seen;
    std::string line;
    while (std::getline(file, line)) {
        if (line.empty()) {
            continue;
        }
        std::istringstream s(line);
        std::string image, xml, group;
        if (!std::getline(s, image, '\t') || !std::getline(s, xml, '\t') || !std::getline(s, group)) {
            throw std::runtime_error("Manifest invalido");
        }
        safeRelative(image);
        safeRelative(xml);
        auto record = readAnnotation((fs::path(root) / xml).string(), xml);
        if (record.group != group || fs::path(image).filename() != fs::path(record.image).filename() || !seen.insert(image).second) {
            throw std::runtime_error("Manifest inconsistente/duplicado");
        }
        record.image = image;
        records.push_back(record);
    }
    if (records.empty()) {
        throw std::runtime_error("Manifest vazio");
    }
    return records;
}

Tile cropTile(const Image& image, const std::vector<Box>& boxes, int x, int y, int side) {
    if (x < 0 || y < 0 || x >= image.w || y >= image.h) {
        throw std::runtime_error("Tile fora da imagem");
    }
    Tile tile{ x, y, side, std::min(side, image.w - x), std::min(side, image.h - y), {} };
    // mantem so a parte visivel das caixas q cruzam a borda; se sobrar pouco vira regiao ignorada, senao a rede
    // aprende a detectar pedaco de defeito
    for (auto b : boxes) {
        const float area = (b.x2 - b.x1) * (b.y2 - b.y1);
        b.x1 = std::clamp(b.x1 - x, 0.f, float(tile.validW));
        b.x2 = std::clamp(b.x2 - x, 0.f, float(tile.validW));
        b.y1 = std::clamp(b.y1 - y, 0.f, float(tile.validH));
        b.y2 = std::clamp(b.y2 - y, 0.f, float(tile.validH));
        if (b.x2 > b.x1 && b.y2 > b.y1) {
            b.ignore = b.ignore || (b.x2 - b.x1) * (b.y2 - b.y1) < MinVisibleFraction * area;
            tile.boxes.push_back(b);
        }
    }
    return tile;
}

std::vector<Tile> tiles(const Image& image, const std::vector<Box>& boxes, int side, int overlap) {
    if (side < 32 || side % 32 || overlap < 0 || overlap >= side) {
        throw std::runtime_error("Tile deve ser multiplo de 32; 0 <= overlap < tile");
    }
    std::vector<Tile> out;
    for (int y : starts(image.h, side, overlap)) {
        for (int x : starts(image.w, side, overlap)) {
            out.push_back(cropTile(image, boxes, x, y, side));
        }
    }
    return out;
}

namespace {
// contraste 1 e brilho 0 da exatamente pixel / 255
float adjustIntensity(uint8_t pixel, const Augmentation& augmentation) {
    const float value = augmentation.contrast * (pixel / 255.f) +
                        (1 - augmentation.contrast) * .5f + augmentation.brightness;
    return std::clamp(value, 0.f, 1.f);
}
}  // namespace

void putTile(const Image& image, const Tile& tile, TensorPtr input, int batch,
             const Augmentation& augmentation) {
    if (input->c != 1 || input->h != tile.side || input->w != tile.side || batch < 0 || batch >= input->b) {
        throw std::runtime_error("Tensor de tile invalido");
    }
    float* dst = input->value->p + size_t(batch) * tile.side * tile.side;
    const int last = tile.side - 1;
    for (int y = 0; y < tile.side; ++y) {
        for (int x = 0; x < tile.side; ++x) {
            // inverso da transformacao das caixas: primeiro desfaz a transposicao, depois os flips
            const int u = augmentation.transpose ? y : x, v = augmentation.transpose ? x : y;
            const int sx = augmentation.flipX ? last - u : u, sy = augmentation.flipY ? last - v : v;
            const bool inside = sx < tile.validW && sy < tile.validH;
            // padding fora da placa fica zero igual na inferencia
            dst[y * tile.side + x] = inside ? adjustIntensity(image.pixels[(tile.y + sy) * image.w + tile.x + sx], augmentation) : 0.f;
        }
    }
}

std::vector<Box> transformBoxes(const Tile& tile, const Augmentation& augmentation) {
    auto boxes = tile.boxes;
    for (auto& b : boxes) {
        if (augmentation.flipX) {
            const float x = b.x1;
            b.x1 = tile.side - b.x2;
            b.x2 = tile.side - x;
        }
        if (augmentation.flipY) {
            const float y = b.y1;
            b.y1 = tile.side - b.y2;
            b.y2 = tile.side - y;
        }
        if (augmentation.transpose) {
            std::swap(b.x1, b.y1);
            std::swap(b.x2, b.y2);
        }
    }
    return boxes;
}

std::vector<Box> infer(Network& net, const Image& image, int side, int overlap, float threshold,
                       ProposalTrace* trace) {
    std::vector<Box> all;
    if (trace) *trace = {};
    constexpr int unlimited = std::numeric_limits<int>::max();
    // a inferencia passa pela grade toda sem olhar anotacao
    const auto grid = tiles(image, {}, side, overlap);
    // 8 tiles de 256x256 por lote, tile maior diminui o lote pra caber na memoria
    const int maxBatch = std::clamp(8 * 256 * 256 / (side * side), 1, 8);
    for (size_t start = 0; start < grid.size(); start += maxBatch) {
        const int batchSize = std::min(size_t(maxBatch), grid.size() - start);
        auto input = std::make_shared<Tensor>(batchSize, 1, side, side);
        sync();
        for (int batch = 0; batch < batchSize; ++batch) {
            putTile(image, grid[start + batch], input, batch);
        }

        Tape tape;
        const auto predictions = net.forward(input, tape);
        for (int batch = 0; batch < batchSize; ++batch) {
            const Tile& tile = grid[start + batch];
            auto append = [&](const std::vector<Box>& boxes, std::vector<Box>& output) {
                for (auto box : boxes) {
                    const float centerX = (box.x1 + box.x2) / 2;
                    const float centerY = (box.y1 + box.y2) / 2;
                    if (centerX < 0 || centerY < 0 || centerX >= tile.validW || centerY >= tile.validH) {
                        continue;  // centro no padding ou fora do tile, nao tem pixel desse tile pra sustentar
                    }
                    box.x1 = std::clamp(box.x1, 0.f, float(tile.validW)) + tile.x;
                    box.x2 = std::clamp(box.x2, 0.f, float(tile.validW)) + tile.x;
                    box.y1 = std::clamp(box.y1, 0.f, float(tile.validH)) + tile.y;
                    box.y2 = std::clamp(box.y2, 0.f, float(tile.validH)) + tile.y;
                    if (box.x2 > box.x1 && box.y2 > box.y1) {
                        output.push_back(box);
                    }
                }
            };
            auto candidates = decode(predictions, batch, trace ? 0.f : threshold);
            if (trace) {
                append(candidates, (*trace)[Raw]);
                candidates.erase(std::remove_if(candidates.begin(), candidates.end(),
                    [threshold](const Box& box) { return box.score < threshold; }), candidates.end());
                append(candidates, (*trace)[Confidence]);
            }
            auto kept = nms(std::move(candidates), 0.5f, trace ? unlimited : DetectionLimit);
            if (trace) {
                append(kept, (*trace)[TileNms]);
                // o nms ja devolve ordenado por escore, entao pegar o prefixo é igual rodar com o limite
                if (kept.size() > DetectionLimit) kept.resize(DetectionLimit);
            }
            append(kept, all);
        }
    }
    if (!trace) return nms(std::move(all));

    (*trace)[TileLimit] = all;
    auto kept = nms(std::move(all), 0.5f, unlimited);
    (*trace)[ImageNms] = kept;
    if (kept.size() > DetectionLimit) kept.resize(DetectionLimit);
    (*trace)[ImageLimit] = kept;
    return kept;
}

}  // namespace pcb
