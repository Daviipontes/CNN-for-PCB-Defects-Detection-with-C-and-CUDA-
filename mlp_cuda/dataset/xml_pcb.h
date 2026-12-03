#ifndef DATASET_XML_PCB_H
#define DATASET_XML_PCB_H

#include <string>
#include <vector>

// caixa de um defeito em pixels da imagem original
struct Caixa { int xmin, ymin, xmax, ymax; };

// o q interessa de um xml voc do pcb_dataset
struct Anotacao {
    std::string arquivoImagem;  // <filename>
    std::vector<Caixa> caixas;  // um <bndbox> por defeito
};

// le <filename> e todos os <bndbox>, lanca runtime_error se faltar <filename>
Anotacao lerAnotacao(const std::string& xml);

#endif
