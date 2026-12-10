# Detecção de defeitos em PCB com C++ e CUDA

## Objetivo

Detectar os seis defeitos do PCB_DATASET (`Missing_hole`, `Mouse_bite`, `Open_circuit`, `Short`,
`Spur`, `Spurious_copper`) em fotos de placas de circuito impresso, com redes neurais escritas do
zero em C++ e CUDA: convoluções, GEMM, retropropagação, otimizadores, perdas, NMS e métricas são
implementação própria, sem PyTorch nem cuBLAS.

Dataset disponível em: https://www.kaggle.com/datasets/akhatova/pcb-defects

O repositório tem duas abordagens:

| Módulo | Abordagem | Placa de referência | Saída |
| --- | --- | --- | --- |
| [`cnn_detector/`](cnn_detector/README.md) | **Detector principal.** CNN + FPN com cabeças MLP por posição, detecção densa multiescala em tiles | Não precisa | Várias caixas por imagem |
| [`mlp_cuda/`](#baseline-mlp-mlp_cuda) | **Baseline.** MLP com GEMM próprio: classificador de recortes e detector por diferença com a placa sem defeito | O detector precisa | Classe de um recorte, ou caixas a partir dos candidatos |

## Metodologia em resumo

1. **Baseline (MLP).** Primeiro, um classificador MLP mostra que a rede separa as classes quando
   recebe um recorte já centrado no defeito. Depois, um detector usa a diferença entre a placa e a
   referência sem defeito para achar candidatos, e a mesma MLP classifica e ajusta cada caixa.
2. **Detector principal (CNN).** Remove as duas muletas da baseline: não usa referência nem
   recortes guiados por anotação. Uma CNN com FPN percorre a imagem em tiles, prevê classe e caixa
   em cada posição de três escalas e junta tudo com NMS. O treino usa recortes aleatórios com
   mineração de negativos difíceis, aumento geométrico e fotométrico, focal loss e GIoU.
3. **Avaliação honesta.** Na CNN, treino, validação e teste são separados por **placa-base**
   (fotos da mesma placa nunca aparecem em dois conjuntos), e o teste reservado só é usado no fim.

O fluxo da CNN está em [`fluxo.md`](fluxo.md); metodologia e arquitetura completas estão no
[README do `cnn_detector`](cnn_detector/README.md).

## Resultados em resumo

| Abordagem | Avaliação | Resultado |
| --- | --- | --- |
| **CNN** (`cnn_detector`, `runs/crops_hardneg/best.bin`) | Teste reservado: placas 04 e 09, 180 imagens, 663 defeitos, sem referência | **AP50 = 0,662**, mAP50:95 = 0,292; 95,5% dos defeitos localizados (IoU ≥ 0,5) e 87,7% deles com a classe certa |
| MLP, classificador | 599 recortes centrados nos defeitos | Acurácia de 77,6% |
| MLP, detector | 12 placas, com placa de referência | Precisão de 79%, revocação de 68% |

A CNN resolve uma tarefa mais difícil (imagem inteira, sem referência, vários defeitos) com
avaliação separada por placa. Tabelas, curvas, exemplos visuais e análise estão nos resultados de
cada módulo: [CNN](cnn_detector/README.md#resultados) e [baseline](#resultados).

![Exemplo da CNN no teste](cnn_detector/resultados/04_missing_hole_01.jpg)

## Como executar (resumo)

```bash
# detector CNN
cd cnn_detector
make -j4 detector_cpu detector_cuda
./detector_cpu prepare ../../PCB_DATASET splits
./detector_cuda train ../../PCB_DATASET splits runs/meu_treino 50 256 32 128 0.001 \
  --quality-score --cache-images --val-every=5
./detector_cuda evaluate runs/meu_treino/best.bin ../../PCB_DATASET splits/test.tsv
./detector_cuda detect runs/meu_treino/best.bin imagem.jpg deteccoes.csv 0.5
python3 visualizar.py imagem.jpg deteccoes.csv saida.png --ground-truth anotacao.xml

# baseline MLP
cd mlp_cuda
make && ./mlp_cuda ../archive.zip 100 32
```

Detalhes de cada passo: [CNN](cnn_detector/README.md#como-executar) e
[baseline](#como-executar).

---

## Baseline MLP (`mlp_cuda/`)

### Objetivo

Servir de ponto de comparação e validar a infraestrutura CUDA (GEMM, otimizadores, leitura do
dataset) antes do detector CNN.

### Metodologia

**Classificador de recortes.**

- O zip (~2 GB) é lido por entrada, sem extração em disco. Cada `<bndbox>` vira uma amostra:
  janela quadrada centrada na caixa com o dobro do maior lado (mínimo de 64 px), em tons de cinza,
  reduzida para 32×32 pela média dos blocos e padronizada (média 0, desvio 1).
- Divisão 80/20 por imagem, estratificada por classe, semente 42. As imagens de `rotation/` não são
  usadas.
- Treino com MSE sobre alvos one-hot e Adam (taxa 0,001). A classe prevista é a maior saída.

**Detector com placa de referência (`deteccao/`).**

1. **Candidatos (CUDA).** Diferença absoluta entre a placa e a referência sem defeito
   (`PCB_USED/NN.JPG`, alinhada pixel a pixel com `NN_*.jpg`), limiar 18 e dilatação 21×21.
   Componentes conectados viram caixas. CPU e GPU calculam a mesma máscara; o programa compara as
   duas e os tempos.
2. **MLP (CUDA).** Mesma rede do classificador, com 11 saídas por candidato: `p` (existe defeito),
   6 pontuações de classe e a caixa `(xc, yc, w, h)` relativa à janela. Treino com as 8 simetrias
   do quadrado como aumento.
3. **Pós-processamento.** Confiança = `p` × probabilidade da classe, confiança mínima (padrão 0,5),
   NMS com IoU 0,3, caixas desenhadas com OpenCV e `deteccoes.csv`.

### Arquitetura

- **Rede:** `1024 → 128 → 64 → 6` (ou `→ 11` no detector), tanh nas camadas ocultas e saída linear.
- **GEMM:** tiles de 64×64 em memória compartilhada; cada thread acumula 4×4 resultados em
  registradores. As variantes transpostas calculam `Aᵀ·dZ` e `dZ·Wᵀ` sem copiar matrizes.
- **Epílogos fundidos:** `f(X·W + b)` é um único lançamento no forward e `(dZ·Wᵀ) ⊙ f'(A)` um único
  lançamento no backward. O kernel da perda MSE já devolve o gradiente da saída.
- **Memória:** dataset, pesos, ativações e gradientes vão para a GPU uma vez; a cada época só os
  índices embaralhados são enviados e o lote é montado lá. A CPU sincroniza uma vez por época, para
  ler a perda. Os parâmetros ficam num buffer contíguo, então um lançamento do otimizador (Adam ou
  SGD com momento) atualiza a rede inteira.

| Arquivo | Responsabilidade |
| --- | --- |
| `main.cpp` | Argumentos, carga, treino, avaliação e medição de tempo |
| `avaliacao.*` | Argmax, acurácia, matriz de confusão e `saida.csv` |
| `processamento.h` / `.cu` | Interface CPU/GPU sem tipos CUDA; `criarMLP`, `treinarMLP`, `preverMLP` |
| `dataset/` | Leitor de zip (deflate, zip64), XML VOC, decodificação e recortes |
| `gpu/` | GEMM, kernels auxiliares, otimizadores, layout da rede e `MemoriaGPU<T>` (RAII) |
| `deteccao/` | Candidatos CPU/GPU, janelas, aumento, pós-processamento, desenho e programas do detector |
| `testes/` | Emulação do runtime CUDA na CPU e testes |

### Resultados

| Experimento | Resultado |
| --- | --- |
| Classificador (599 recortes de teste, `saida.csv`) | Acurácia de 77,6%. Por classe: `Missing_hole` 98%, `Short` e `Spur` 80%, `Mouse_bite` 77%, `Open_circuit` 68%, `Spurious_copper` 62% |
| Detector, amostras de teste | `p` correto em 84%, classe correta em 75%, IoU médio da caixa de 0,60 |
| Detector, 12 placas de teste (2 por classe, série 01) | Precisão de 79% e revocação de 68% (IoU ≥ 0,5) |
| Candidatos, RTX 5070 | 0,29 ms na GPU contra 58 ms na CPU (~200×; ~32× contando alocação e cópias) |

Esses números não são comparáveis aos da CNN: o classificador recebe o recorte já centrado no
defeito, e o detector depende da placa de referência alinhada, que não existe num cenário real
de inspeção. A divisão da baseline também é por imagem, não por placa-base.

### Como executar

**Requisitos:** CUDA Toolkit (`nvcc`), g++ com C++17, make e zlib (`zlib1g-dev`); OpenCV 4 via
`pkg-config` só para o `detectar`; Python 3 só para os testes. O decodificador JPEG/PNG
(`third_party/stb_image.h`) já está no repositório.

**Classificador.**

```bash
cd mlp_cuda
make                                # make ARCH=sm_86 gera código para a sua GPU
./mlp_cuda ../archive.zip 100 32    # [arquivo_zip] [epocas] [tamanho_lote]
```

O programa imprime perda, acurácia de treino e teste, matriz de confusão e tempo de treino. As
previsões do teste vão para `saida.csv` (`indice,classe_real,classe_prevista`). O zip também pode
ser a pasta já extraída.

**Detector.**

```bash
make deteccao ARCH=sm_120
./gerar_amostras ../archive.zip dados     # só CPU: amostras_treino.bin, amostras_teste.bin, lista_teste.txt
./treinar_detector dados                  # GPU: modelo_detector.bin (30 épocas)
mkdir -p saida
./detectar dados/modelo_detector.bin dados/lista_teste.txt PCB_DATASET saida [confianca_minima]
```

A máquina com GPU só precisa das amostras (~18 MB) e das imagens a analisar. Cada linha da lista é
`imagem referencia [anotacao.xml]`, relativa à pasta do dataset extraído; com a anotação, o
`detectar` mede precisão e revocação. A **visualização** são as imagens com as caixas desenhadas,
gravadas em `saida/`, junto com `deteccoes.csv`.

**Testes sem GPU.**

```bash
make testes
```

`testes/emu/cuda_runtime.h` emula o runtime CUDA na CPU e executa os kernels reais. Cada thread
CUDA é uma corrotina interrompida em todo `__syncthreads()`, então uma barreira faltando ou um
`return` antes dela faz o teste falhar. Os testes comparam cada kernel com uma versão em double,
conferem o treino passo a passo contra uma referência (SGD e Adam, lote final incompleto), validam
entradas, verificam convergência em `sin²`, rodam o `main.cpp` emulado com um zip sintético e
cobrem a geometria da janela, o pós-processamento, a máscara CPU × GPU e os arquivos do detector.
Verificam a correção, não o desempenho na GPU.
