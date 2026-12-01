#include "dataset/xml_pcb.h"
#include "dataset/zip_reader.h"
#include "deteccao/arquivos.h"
#include "deteccao/janela.h"
#include "deteccao/posprocessamento.h"
#include "deteccao/propostas.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

// Gera as amostras do detector a partir do archive.zip, so com CPU (nao precisa de GPU).
// Uso: ./gerar_amostras [arquivo_zip=../archive.zip] [pasta_saida=.]
// Saidas: amostras_treino.bin, amostras_teste.bin e lista_teste.txt (imagens de teste, para o detectar).
//
// A divisao treino/teste repete a do classificador (carregarPCB): mesma semente, mesma ordem,
// 20% das imagens de cada classe para teste.
//
// Amostras de cada imagem (alvo = [p, classe one-hot, caixa relativa a janela]):
//  - positivas: janela da caixa anotada; 2 janelas de caixas deslocadas/redimensionadas ao acaso;
//    janelas dos candidatos (propostas.h) que se sobrepoem a um defeito. Alvo: caixa anotada.
//  - negativas (p = 0): candidatos sem defeito e janelas aleatorias longe dos defeitos.
//    Alvo da caixa: a propria caixa de origem (a rede so precisa "nao mexer" nela).

namespace {

constexpr float FRACAO_TESTE = 0.2f;
constexpr unsigned SEMENTE = 42;
constexpr int VARIACOES = 2;
constexpr int NEGATIVAS_ALEATORIAS = 8;
// A caixa do candidato inclui a dilatacao e fica bem maior que o defeito: o IoU entre os dois
// e baixo mesmo quando o candidato esta certo.
constexpr float IOU_CANDIDATO = 0.1f;

struct ImagemAnotada {
    std::string xml, pasta;
};

class Gerador {
public:
    explicit Gerador(unsigned semente) : rng(semente) {}

    void daImagem(const ImagemCinza& img, const ImagemCinza& ref, const std::vector<Caixa>& defeitos,
                  int classe, Amostras& saida) {
        for (const Caixa& d : defeitos) {
            adicionar(img, d, d, classe, saida);
            for (int k = 0; k < VARIACOES; ++k) adicionar(img, variar(d, img), d, classe, saida);
        }

        const ParametrosPropostas p;
        for (const Caixa& c : componentes(mascaraCPU(img, ref, p), img.largura, img.altura, p.areaMinima)) {
            int melhor = -1;
            float melhorIou = IOU_CANDIDATO;
            for (size_t k = 0; k < defeitos.size(); ++k)
                if (iou(c, defeitos[k]) >= melhorIou) { melhor = static_cast<int>(k); melhorIou = iou(c, defeitos[k]); }
            if (melhor >= 0) adicionar(img, c, defeitos[melhor], classe, saida);
            else adicionar(img, c, c, -1, saida);
        }

        for (int k = 0; k < NEGATIVAS_ALEATORIAS && !defeitos.empty(); ++k) {
            const Caixa modelo = defeitos[rng() % defeitos.size()];
            const int w = modelo.xmax - modelo.xmin, h = modelo.ymax - modelo.ymin;
            const int x = static_cast<int>(rng() % (img.largura - w)), y = static_cast<int>(rng() % (img.altura - h));
            const Caixa c{x, y, x + w, y + h};
            const Janela j = janelaDaCaixa(c, img.largura, img.altura);
            const Caixa area{j.x0, j.y0, j.x0 + j.lado, j.y0 + j.lado};
            if (std::none_of(defeitos.begin(), defeitos.end(), [&](const Caixa& d) { return iou(area, d) > 0.0f; }))
                adicionar(img, c, c, -1, saida);
        }
    }

private:
    std::mt19937 rng;

    float uniforme(float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); }

    // Imita a impressao das caixas dos candidatos: centro deslocado e tamanho diferente.
    Caixa variar(const Caixa& d, const ImagemCinza& img) {
        const float w = float(d.xmax - d.xmin), h = float(d.ymax - d.ymin);
        const float cx = 0.5f * (d.xmin + d.xmax) + uniforme(-0.3f, 0.3f) * w;
        const float cy = 0.5f * (d.ymin + d.ymax) + uniforme(-0.3f, 0.3f) * h;
        const float nw = w * uniforme(0.7f, 1.6f), nh = h * uniforme(0.7f, 1.6f);
        Caixa c;
        c.xmin = std::clamp(static_cast<int>(cx - nw / 2), 0, img.largura - 2);
        c.ymin = std::clamp(static_cast<int>(cy - nh / 2), 0, img.altura - 2);
        c.xmax = std::clamp(static_cast<int>(cx + nw / 2), c.xmin + 1, img.largura);
        c.ymax = std::clamp(static_cast<int>(cy + nh / 2), c.ymin + 1, img.altura);
        return c;
    }

    // classe < 0: amostra negativa.
    static void adicionar(const ImagemCinza& img, const Caixa& origem, const Caixa& alvo, int classe, Amostras& a) {
        const Janela j = janelaDaCaixa(origem, img.largura, img.altura);
        const size_t dim = LADO_RECORTE * LADO_RECORTE;
        a.recortes.resize(a.recortes.size() + dim);
        reduzirJanela(img, j, LADO_RECORTE, &a.recortes[a.recortes.size() - dim]);
        float y[SAIDAS] = {};
        y[0] = classe >= 0 ? 1.0f : 0.0f;
        if (classe >= 0) y[1 + classe] = 1.0f;
        codificarCaixa(alvo, j, y + 1 + CLASSES);
        a.alvos.insert(a.alvos.end(), y, y + SAIDAS);
        ++a.n;
    }
};

std::string acharRaiz(const std::vector<std::string>& nomes) {
    for (const std::string& n : nomes) {
        const size_t p = n.find("Annotations/");
        if (p != std::string::npos && (p == 0 || n[p - 1] == '/')) return n.substr(0, p);
    }
    throw std::runtime_error("Nao encontrei Annotations/ no zip");
}

int indiceClasse(const std::string& pasta) {
    for (int c = 0; c < CLASSES; ++c)
        if (pasta == NOMES_CLASSES[c]) return c;
    throw std::runtime_error("Classe desconhecida: " + pasta);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 3) {
        std::cerr << "Uso: " << argv[0] << " [arquivo_zip] [pasta_saida]\n";
        return 1;
    }
    try {
        const std::string caminhoZip = argc >= 2 ? argv[1] : "../archive.zip";
        const std::string pasta = argc >= 3 ? std::string(argv[2]) + "/" : "";
        LeitorZip zip(caminhoZip);
        const std::vector<std::string> nomes = zip.nomes();
        const std::string raiz = acharRaiz(nomes);

        std::vector<std::vector<ImagemAnotada>> porClasse(CLASSES);
        const std::string prefixo = raiz + "Annotations/";
        for (const std::string& n : nomes) {
            if (n.compare(0, prefixo.size(), prefixo) != 0 || n.size() < 4 || n.compare(n.size() - 4, 4, ".xml") != 0)
                continue;
            const size_t barra = n.find('/', prefixo.size());
            if (barra == std::string::npos) continue;
            const std::string classe = n.substr(prefixo.size(), barra - prefixo.size());
            porClasse[indiceClasse(classe)].push_back({n, classe});
        }

        std::map<std::string, ImagemCinza> referencias;
        Amostras treino, teste;
        Gerador gerador(SEMENTE + 1);
        std::mt19937 divisao(SEMENTE);
        std::ofstream lista(pasta + "lista_teste.txt");
        if (!lista) throw std::runtime_error("Nao foi possivel criar " + pasta + "lista_teste.txt");

        for (int c = 0; c < CLASSES; ++c) {
            std::vector<ImagemAnotada>& imagens = porClasse[c];
            std::sort(imagens.begin(), imagens.end(), [](const ImagemAnotada& a, const ImagemAnotada& b) { return a.xml < b.xml; });
            std::shuffle(imagens.begin(), imagens.end(), divisao);
            const size_t nTeste = std::max<size_t>(1, static_cast<size_t>(std::lround(imagens.size() * FRACAO_TESTE)));

            for (size_t k = 0; k < imagens.size(); ++k) {
                const std::vector<std::uint8_t> bruto = zip.ler(imagens[k].xml);
                const Anotacao nota = lerAnotacao(std::string(bruto.begin(), bruto.end()));
                const std::string relImagem = "images/" + imagens[k].pasta + "/" + nota.arquivoImagem;
                // Placa NN_*.jpg corresponde a referencia PCB_USED/NN.JPG.
                const std::string relRef = "PCB_USED/" + nota.arquivoImagem.substr(0, 2) + ".JPG";
                if (!referencias.count(relRef))
                    referencias[relRef] = decodificarCinza(zip.ler(raiz + relRef), relRef);

                const ImagemCinza img = decodificarCinza(zip.ler(raiz + relImagem), relImagem);
                const bool ehTeste = k < nTeste;
                gerador.daImagem(img, referencias[relRef], nota.caixas, c, ehTeste ? teste : treino);
                if (ehTeste) lista << relImagem << ' ' << relRef << ' ' << imagens[k].xml.substr(raiz.size()) << '\n';
            }
            std::cout << "  " << NOMES_CLASSES[c] << ": " << imagens.size() << " imagens (" << nTeste << " de teste)\n";
        }

        lista.close();
        if (!lista) throw std::runtime_error("Erro ao gravar lista_teste.txt");
        salvarAmostras(pasta + "amostras_treino.bin", treino);
        salvarAmostras(pasta + "amostras_teste.bin", teste);
        std::cout << "Amostras: " << treino.n << " de treino, " << teste.n << " de teste\n";
    } catch (const std::exception& e) {
        std::cerr << "Erro: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
