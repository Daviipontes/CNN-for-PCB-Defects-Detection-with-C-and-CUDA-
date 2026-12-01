#include "dataset/xml_pcb.h"
#include "deteccao/arquivos.h"
#include "deteccao/desenho.h"
#include "deteccao/janela.h"
#include "deteccao/posprocessamento.h"
#include "deteccao/propostas.h"
#include "processamento.h"

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// Detecta defeitos em placas e desenha as caixas.
// Uso: ./detectar modelo.bin lista.txt raiz_dataset pasta_saida [confianca_minima=0.5]
// Cada linha da lista: "imagem referencia [anotacao.xml]", caminhos relativos a raiz_dataset
// (lista_teste.txt do gerar_amostras ja vem nesse formato). Com a anotacao, mede precisao e revocacao.
// Etapas: candidatos (diferenca + limiar + dilatacao, CPU e GPU comparadas) -> recorte de cada
// candidato -> MLP na GPU (p, classe, caixa) -> confianca minima -> NMS -> desenho e CSV.

namespace {

constexpr float IOU_NMS = 0.3f;
constexpr float IOU_ACERTO = 0.5f;

float lerConfianca(const char* texto) {
    try {
        size_t lidos = 0;
        const float v = std::stof(texto, &lidos);
        if (lidos == std::string(texto).size() && v >= 0.0f && v <= 1.0f) return v;
    } catch (const std::exception&) {}
    throw std::runtime_error(std::string("confianca_minima deve ser um numero entre 0 e 1 (use ponto): ") + texto);
}

double ms(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

std::string nomeBase(const std::string& caminho) {
    const size_t barra = caminho.find_last_of('/');
    const std::string nome = barra == std::string::npos ? caminho : caminho.substr(barra + 1);
    return nome.substr(0, nome.find_last_of('.'));
}

// Classe da anotacao pela pasta: .../Annotations/<Classe>/arquivo.xml
int classeDaAnotacao(const std::string& caminho) {
    const size_t fim = caminho.find_last_of('/');
    const size_t ini = caminho.find_last_of('/', fim - 1);
    const std::string pasta = caminho.substr(ini + 1, fim - ini - 1);
    for (int c = 0; c < CLASSES; ++c)
        if (pasta == NOMES_CLASSES[c]) return c;
    throw std::runtime_error("Classe desconhecida na anotacao: " + caminho);
}

void imprimirAvaliacao(const Avaliacao& a) {
    auto pct = [](int x, int total) { return total ? 100.0 * x / total : 0.0; };
    std::cout << std::fixed << std::setprecision(1)
              << "Defeitos anotados: " << a.anotados << " | deteccoes: " << a.detectados << '\n'
              << "Localizacao (IoU >= " << IOU_ACERTO << "): precisao " << pct(a.localizados, a.detectados)
              << "% | revocacao " << pct(a.localizados, a.anotados) << "%\n"
              << "Com a classe certa: precisao " << pct(a.classeCorreta, a.detectados)
              << "% | revocacao " << pct(a.classeCorreta, a.anotados) << "%\n"
              << std::defaultfloat;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 5 || argc > 6) {
        std::cerr << "Uso: " << argv[0] << " modelo.bin lista.txt raiz_dataset pasta_saida [confianca_minima]\n";
        return 1;
    }
    try {
        const ModeloMLP modelo = carregarModelo(argv[1]);
        const std::string raiz = std::string(argv[3]) + "/", saida = std::string(argv[4]) + "/";
        const float confiancaMinima = argc == 6 ? lerConfianca(argv[5]) : 0.5f;
        std::ifstream lista(argv[2]);
        if (!lista) throw std::runtime_error(std::string("Nao foi possivel abrir ") + argv[2]);
        std::ofstream csv(saida + "deteccoes.csv");
        if (!csv) throw std::runtime_error("Nao foi possivel criar " + saida + "deteccoes.csv (a pasta existe?)");
        csv << "imagem,classe,confianca,xmin,ymin,xmax,ymax\n";

        inicializarCUDA();
        const ParametrosPropostas parametros;
        Avaliacao total;
        bool temAnotacao = false;
        int imagens = 0, candidatosTotal = 0;
        double cpuMs = 0, gpuKernelsMs = 0, gpuTotalMs = 0;

        std::string linha;
        while (std::getline(lista, linha)) {
            std::istringstream campos(linha);
            std::string relImagem, relRef, relXml;
            if (!(campos >> relImagem >> relRef)) continue;
            campos >> relXml;

            const ImagemCinza placa = decodificarCinza(lerArquivo(raiz + relImagem), relImagem);
            const ImagemCinza ref = decodificarCinza(lerArquivo(raiz + relRef), relRef);

            // A primeira chamada carrega os kernels na GPU: fica fora da medicao.
            if (imagens == 0) mascaraGPU(placa, ref, parametros);
            const auto t0 = std::chrono::steady_clock::now();
            const std::vector<std::uint8_t> mascaraC = mascaraCPU(placa, ref, parametros);
            const auto t1 = std::chrono::steady_clock::now();
            TemposGPU tempos;
            const std::vector<std::uint8_t> mascara = mascaraGPU(placa, ref, parametros, &tempos);
            if (mascara != mascaraC) throw std::runtime_error("Mascaras da CPU e da GPU diferentes em " + relImagem);
            cpuMs += ms(t0, t1);
            gpuKernelsMs += tempos.kernelsMs;
            gpuTotalMs += tempos.totalMs;

            const std::vector<Caixa> candidatos = componentes(mascara, placa.largura, placa.altura, parametros.areaMinima);
            candidatosTotal += static_cast<int>(candidatos.size());
            std::vector<Deteccao> deteccoes;
            if (!candidatos.empty()) {
                const int dim = LADO_RECORTE * LADO_RECORTE;
                std::vector<Janela> janelas;
                std::vector<float> entradas(candidatos.size() * dim);
                std::vector<std::uint8_t> recorte(dim);
                for (size_t i = 0; i < candidatos.size(); ++i) {
                    janelas.push_back(janelaDaCaixa(candidatos[i], placa.largura, placa.altura));
                    reduzirJanela(placa, janelas.back(), LADO_RECORTE, recorte.data());
                    padronizar(recorte.data(), dim, &entradas[i * dim]);
                }
                deteccoes = nms(filtrarConfianca(decodificarSaidas(preverMLP(modelo, entradas), janelas,
                                                                   placa.largura, placa.altura),
                                                 confiancaMinima),
                                IOU_NMS);
            }

            for (const Deteccao& d : deteccoes)
                csv << relImagem << ',' << NOMES_CLASSES[d.classe] << ',' << d.confianca << ',' << d.caixa.xmin << ','
                    << d.caixa.ymin << ',' << d.caixa.xmax << ',' << d.caixa.ymax << '\n';
            desenharDeteccoes(raiz + relImagem, deteccoes, saida + nomeBase(relImagem) + ".jpg");

            std::cout << relImagem << ": " << candidatos.size() << " candidatos, " << deteccoes.size() << " deteccoes";
            if (!relXml.empty()) {
                const std::vector<std::uint8_t> xml = lerArquivo(raiz + relXml);
                const Avaliacao a = avaliar(deteccoes, lerAnotacao(std::string(xml.begin(), xml.end())).caixas,
                                            classeDaAnotacao(relXml), IOU_ACERTO);
                total.somar(a);
                temAnotacao = true;
                std::cout << " (" << a.anotados << " anotados, " << a.classeCorreta << " certos)";
            }
            std::cout << '\n';
            ++imagens;
        }
        if (imagens == 0) throw std::runtime_error("Lista vazia");
        csv.close();
        if (!csv) throw std::runtime_error("Erro ao gravar deteccoes.csv");

        std::cout << std::fixed << std::setprecision(2) << "\nImagens: " << imagens
                  << " | candidatos por imagem: " << double(candidatosTotal) / imagens << '\n'
                  << "Diferenca + limiar + dilatacao (media por imagem):\n"
                  << "  CPU: " << cpuMs / imagens << " ms\n"
                  << "  GPU: " << gpuKernelsMs / imagens << " ms nos kernels, " << gpuTotalMs / imagens
                  << " ms com alocacao e copias\n"
                  << "  Aceleracao: " << cpuMs / gpuKernelsMs << "x (kernels), " << cpuMs / gpuTotalMs << "x (total)\n"
                  << std::defaultfloat;
        if (temAnotacao) imprimirAvaliacao(total);
        std::cout << "Saidas: " << saida << "deteccoes.csv e uma imagem .jpg por placa\n";
    } catch (const std::exception& e) {
        std::cerr << "Erro: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
