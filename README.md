# Detecção de defeitos em PCB com C++ e CUDA

Detecção dos seis defeitos do PCB_DATASET (`Missing_hole`, `Mouse_bite`, `Open_circuit`,
`Short`, `Spur`, `Spurious_copper`) com redes neurais escritas do zero em C++ e CUDA,
sem PyTorch nem cuBLAS.

| Módulo | Abordagem | Placa de referência |
| --- | --- | --- |
| [`cnn_detector/`](cnn_detector/README.md) | CNN + FPN com cabeças MLP por posição. Detecção densa multiescala, várias caixas por imagem. | Não precisa |
| [`mlp_cuda/`](#baseline-mlp-mlp_cuda) | Baseline: MLP com GEMM próprio. Classificador de recortes e detector por diferença com a placa sem defeito. | O detector precisa |

O `cnn_detector` é o detector principal. Compilação, treino e avaliação estão no
[README do módulo](cnn_detector/README.md#compilação). O restante deste arquivo documenta a baseline.

## Baseline MLP (`mlp_cuda/`)

### Requisitos

- CUDA Toolkit (`nvcc`), g++ com C++17 e make
- zlib (`zlib1g-dev`)
- OpenCV 4 via `pkg-config`, apenas para o `detectar`
- Python 3, apenas para os testes sem GPU

O decodificador JPEG/PNG (`third_party/stb_image.h`, domínio público) já está no repositório.

### Classificador

```bash
cd mlp_cuda
make                                # make ARCH=sm_86 gera código para a sua GPU
./mlp_cuda ../archive.zip 100 32
```

| Argumento | Padrão | Descrição |
| --- | --- | --- |
| `arquivo_zip` | `../archive.zip` | Dataset compactado. Também aceita a pasta já extraída. |
| `epocas` | `100` | Épocas de treino |
| `tamanho_lote` | `32` | Amostras por passo do Adam |

O programa imprime a perda, a acurácia de treino e teste, a matriz de confusão e o tempo de
treino. As previsões do conjunto de teste vão para `saida.csv`
(`indice,classe_real,classe_prevista`), com nome fixo, no diretório atual.

**Dados.** O zip (~2 GB) é lido por entrada, sem extração em disco, uma única vez antes do treino.
Cada `<bndbox>` vira uma amostra: janela quadrada centrada na caixa com o dobro do maior lado
(mínimo de 64 px), em tons de cinza, reduzida para 32×32 pela média dos blocos e padronizada
(média 0, desvio 1). A divisão 80/20 é por imagem, estratificada por classe, com semente 42.
As imagens de `rotation/` não são usadas.

**Rede.** `1024 → 128 → 64 → 6`, tanh nas camadas ocultas e saída linear, treinada com MSE sobre
alvos one-hot e Adam (taxa 0,001). A classe prevista é a maior saída.

**Implementação na GPU.**

- Dataset, pesos, ativações e gradientes são copiados para a GPU uma vez. Durante o treino, a CPU
  sincroniza uma vez por época, para ler a perda.
- A cada época, só os índices embaralhados vão para a GPU; o lote é montado lá.
- O GEMM usa tiles de 64×64 em memória compartilhada, e cada thread acumula 4×4 resultados em
  registradores. As variantes transpostas calculam `Aᵀ·dZ` e `dZ·Wᵀ` sem copiar matrizes.
- Epílogos fundidos: `f(X·W + b)` é um único lançamento no forward, e `(dZ·Wᵀ) ⊙ f'(A)` é um
  único lançamento no backward. O kernel da perda MSE já devolve o gradiente da saída.
- Os parâmetros ficam em um buffer contíguo, então um lançamento do otimizador (Adam ou SGD com
  momento) atualiza a rede inteira.
- O tempo medido cobre só o treino; o contexto CUDA é criado antes, em `inicializarCUDA()`.

**Código.**

| Arquivo | Responsabilidade |
| --- | --- |
| `main.cpp` | Argumentos, carga, treino, avaliação e medição de tempo |
| `avaliacao.*` | Argmax, acurácia, matriz de confusão e `saida.csv` |
| `processamento.h` | Interface CPU/GPU sem tipos CUDA, para `main.cpp` compilar com g++ |
| `processamento.cu` | `criarMLP`, `treinarMLP` e `preverMLP` |
| `dataset/zip_reader.*` | Leitura de entradas do zip (deflate, zip64) ou de uma pasta |
| `dataset/xml_pcb.*` | `<filename>` e `<bndbox>` dos XML Pascal VOC |
| `dataset/imagem.*` | Decodificação e recortes padronizados |
| `dataset/dataset_pcb.*` | Montagem do dataset e divisão treino/teste |
| `gpu/gemm.*` | Produto de matrizes com tiles e epílogo fundido |
| `gpu/kernels_aux.*` | Soma por coluna, perda MSE e montagem do lote |
| `gpu/otimizador.*` | SGD com momento e Adam |
| `gpu/rede.*` | Layout dos parâmetros, buffers de ativação, forward e validações |
| `gpu/cuda_util.h` | `verificarCUDA` e `MemoriaGPU<T>` (RAII) |

O `Makefile` compila `.cpp` com g++ e `.cu` com nvcc, sempre com `-I.`. Arquivos novos em
`dataset/` ou `gpu/` entram no build sem editar o `Makefile`.

### Detector com placa de referência (`mlp_cuda/deteccao/`)

O classificador só rotula recortes já centrados no defeito. O detector localiza os defeitos na
placa inteira e devolve caixa, classe e confiança:

1. **Candidatos (CUDA).** Diferença absoluta entre a placa e a referência sem defeito
   (`PCB_USED/NN.JPG`, alinhada pixel a pixel com `NN_*.jpg`), limiar 18 e dilatação 21×21.
   Componentes conectados viram caixas. CPU e GPU calculam a mesma máscara; o programa compara
   as duas e os tempos.
2. **MLP (CUDA).** Mesma rede do classificador (`1024 → 128 → 64`), com 11 saídas por candidato:
   `p` (existe defeito), 6 pontuações de classe e a caixa `(xc, yc, w, h)` relativa à janela.
3. **Pós-processamento.** Confiança = `p` × probabilidade da classe, filtro de confiança mínima
   (padrão 0,5), NMS com IoU 0,3, caixas desenhadas com OpenCV e `deteccoes.csv`.

```bash
make deteccao ARCH=sm_120
./gerar_amostras ../archive.zip dados     # só CPU: amostras_treino.bin, amostras_teste.bin, lista_teste.txt
./treinar_detector dados                  # GPU: modelo_detector.bin (30 épocas, 8 simetrias por amostra)
mkdir -p saida
./detectar dados/modelo_detector.bin dados/lista_teste.txt PCB_DATASET saida [confianca_minima]
```

A máquina com GPU só precisa das amostras (~18 MB) e das imagens a analisar. A divisão
treino/teste é a mesma do classificador. Cada linha da lista é `imagem referencia [anotacao.xml]`,
com caminhos relativos à pasta do dataset extraído; com a anotação, o `detectar` mede precisão e
revocação (IoU ≥ 0,5).

Resultados (RTX 5070): nas amostras de teste, `p` correto em 84%, classe correta em 75% e IoU
médio da caixa de 0,60. Em 12 das 138 placas de teste (2 por classe, todas da série 01),
precisão de 79% e revocação de 68%. Candidatos em 0,29 ms na GPU contra 58 ms na CPU (~200×;
~32× contando alocação e cópias).

### Testes sem GPU

```bash
make testes
```

`testes/emu/cuda_runtime.h` emula o runtime CUDA na CPU e executa os kernels reais. Cada thread
CUDA é uma corrotina interrompida em todo `__syncthreads()`, então uma barreira faltando ou um
`return` antes dela faz o teste falhar.

Os testes comparam cada kernel com uma versão em double, conferem o treino passo a passo contra
uma implementação de referência (SGD e Adam, lote final incompleto), validam entradas, verificam
a convergência em `sin²` e executam o `main.cpp` emulado com um zip sintético que exercita o
leitor de zip, o XML e os recortes. Também cobrem geometria da janela, pós-processamento, máscara
CPU × GPU e arquivos do detector. Verificam a correção, não o desempenho na GPU.
