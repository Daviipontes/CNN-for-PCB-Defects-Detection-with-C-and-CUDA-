# Detector CNN + MLP em C++/CUDA

Detector de multiplos defeitos por imagem, sem placa de referencia e sem recortes
centrados nas anotacoes durante a inferencia. Esta e uma implementacao pequena,
inspirada em deteccao densa multiescala, para estudar e evoluir os kernels proprios.
A implementação usa C++ e CUDA, com cuDNN opcional para convoluções e seus
gradientes. PyTorch e cuBLAS não são dependências do projeto.

## Arquitetura

```mermaid
flowchart TD
    A[Imagem em cinza] --> B[Tiles sobrepostos, pixels divididos por 255]
    B --> C[Backbone: 5 convolucoes 3x3, stride 2, ReLU]
    C --> D[FPN: laterais 1x1, upsampling 2x, soma e refinamento 3x3]
    D --> E[Features com strides 8, 16 e 32 e P2 opcional em stride 4]
    E --> F[MLP 1x1: 16 para 16 para 6 classes]
    E --> G[MLP 1x1: 16 para 16 para 4 parametros de caixa]
    F --> H[Sigmoid e filtro de confianca]
    G --> I[Decodificar centro e dimensoes]
    H --> J[NMS por classe e uniao dos tiles]
    I --> J
    J --> K[Lista de caixas, classes e escores]
```

Os canais do backbone sao `1 -> 8 -> 12 -> 16 -> 24 -> 32`. A FPN projeta as
tres ultimas escalas para 16 canais. Cada escala tem suas proprias duas MLPs;
dentro da escala, os pesos sao compartilhados por todas as posicoes. Cada MLP
tem ReLU na camada oculta e saida linear. Uma MLP por posicao e implementada
como duas convolucoes `1x1`, preservando a representacao espacial NCHW.

Para um tile `256x256`, os mapas sao `32x32`, `16x16` e `8x8`: **1.344 previsoes**,
cada uma com seis logits de classe e quatro logits de caixa. Para `640x640`,
sao 8.400 previsoes. O numero de deteccoes finais depende dos escores e do NMS.

Com `--p2`, a pirâmide combina as features do backbone em stride 4 com o
contexto de P3. Essa escala mantém mais detalhe espacial para defeitos pequenos
e aumenta o número de candidatos de 1.344 para 5.440 por tile de 256 × 256.

### Caixas e atribuicao dos alvos

Esta versao usa offsets de centro e dimensoes positivas:

```text
cx = ponto_x + stride * tx
cy = ponto_y + stride * ty
w  = stride * (softplus(tw) + 0.0001)
h  = stride * (softplus(th) + 0.0001)
```

O ponto de referencia e o centro da celula. Os offsets podem ser negativos.
Isso permite atribuir dois objetos de centros muito proximos a pontos diferentes,
inclusive quando um objeto e menor que o stride. Nao se exige que o ponto esteja
dentro da caixa. A regressao direta substitui as distribuicoes/DFL do YOLOv8.

Cada objeto reserva um ponto exclusivo. Objetos pequenos escolhem primeiro;
o custo combina distancia ao centro e compatibilidade entre tamanho e escala.
Esta atribuicao e estatica, baseada nas anotacoes, e nao implementa TAL.
Nao ha garantia de separar duas caixas quase identicas da mesma classe:
o NMS ainda pode suprimir uma delas.

A classificacao usa **sigmoid focal BCE** (`alpha=0.25`, `gamma=2`), incluindo o
fundo como seis alvos zero. A regressao usa **2 x (1 - GIoU)** somente nos pontos
positivos. As perdas sao normalizadas por `max(numero_positivos, tamanho_lote)`.
Nao ha saida separada de objectness: a confianca e o maior sigmoid de classe.

## Organizacao do codigo

| Arquivo | Responsabilidade |
| --- | --- |
| `main.cpp` | Argumentos e comandos `prepare`, `train`, `detect`, `evaluate` |
| `training.cpp` | Lotes, aumento de dados, ciclo de treino e selecao do checkpoint |
| `data.cpp` | XML, imagens, manifests por placa-base, tiles e inferencia |
| `model.cpp` | Backbone, FPN, MLPs, fita de retropropagacao e checkpoints |
| `loss.cpp` | Atribuicao de pontos, focal BCE, GIoU, decodificacao e NMS |
| `metrics.cpp` | Correspondencia um-para-um e AP por classe |
| `backend.cu` | Kernels proprios de convolucao, gradientes, ReLU, soma, upsampling e Adam |
| `tests.cpp` | Referencia numerica, gradientes e aprendizado de dois objetos |
| `test_cli.py` | Integracao dos comandos com imagens PNG/XML sinteticos |

O backend CUDA usa memoria unificada. Convolucoes, operacoes da FPN,
retropropagacao e Adam rodam na GPU. Leitura, atribuicao de alvos, calculo das
perdas, clipping global do gradiente e pos-processamento rodam na CPU, com
sincronizacoes explicitas. O backend CPU executa os mesmos corpos dos kernels
sequencialmente para verificacao funcional. Ele nao simula concorrencia CUDA.

Os gradientes de pesos e vieses usam uma reducao paralela em memoria
compartilhada, com um bloco por parametro. **O desempenho em GPU ainda
precisa ser medido**, incluindo o custo das sincronizacoes e alocacoes por lote.

## Dependências e compilação

| Uso | Requisitos |
| --- | --- |
| Compilação | GNU Make e g++ com suporte a C++17, compatível com o Toolkit usado |
| CUDA manual (`detector_cuda`) | CUDA Toolkit com `nvcc` e GPU NVIDIA com driver funcional |
| cuDNN (`detector_cudnn`) | Os mesmos requisitos CUDA, mais headers de desenvolvimento e biblioteca dinâmica do cuDNN 9 para CUDA 12 |
| Decodificação de imagens | `stb_image`, já incluído no repositório |
| Visualização lado a lado | Python 3 e Pillow |
| Testes de integração em CPU | Python 3 |

A configuração de referência do projeto foi compilada com **CUDA Toolkit 12.0
(`nvcc` 12.0.140)** e **cuDNN 9.28.1.4 para CUDA 12**. A versão do Toolkit
também precisa suportar a arquitetura da GPU. Por exemplo, para usar cuDNN
9.28.1 em uma GPU Blackwell com CUDA 12, a NVIDIA exige **Toolkit 12.8 ou
superior** e, no Linux, **driver 570.26 ou superior**. Consulte a
[matriz de compatibilidade do cuDNN 9.28.1](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.28.1/reference/support-matrix.html)
para a sua GPU. Use `nvcc --version` para conferir o Toolkit instalado e
`nvidia-smi` para conferir a GPU e o driver.

No Ubuntu com o [repositório NVIDIA configurado](https://docs.nvidia.com/deeplearning/cudnn/installation/latest/linux.html),
o pacote `cudnn9-cuda-12` fornece os componentes do cuDNN para CUDA 12.
Para compilar, confirme que `libcudnn9-dev-cuda-12` está instalado, pois
o alvo usa `cudnn.h` e vincula com `-lcudnn`.

A partir da raiz do repositório:

```bash
cd cnn_detector
make -j4 detector_cpu detector_cuda
make -j4 detector_cudnn  # Opcional, quando cuDNN estiver instalado
```

Se precisar selecionar a arquitetura explicitamente, passe `ARCH=sm_86`, por
exemplo para uma GPU de compute capability 8.6. Após trocar `ARCH`, use
`make clean` antes de recompilar para reconstruir os objetos CUDA.

Para executar as verificações em CPU, use `make test`.

Para executar os mesmos testes numericos na GPU:

```bash
make test_cuda
./test_cuda
```

`make test` verifica convolucao contra uma referencia em double; derivadas por
diferencas finitas; acumulacao nos ramos da FPN; focal/GIoU; dois alvos sobrepostos;
tile negativo; NMS por classe; AP; persistencia dos pesos e estado Adam. O teste
de aprendizado exige detectar **os dois objetos** de uma amostra sintetica com
classe correta e IoU acima de 0.5. Isso verifica implementacao, nao generalizacao.

## Dataset e divisao

Use a pasta **extraida** do dataset com `Annotations/<pasta>/*.xml` e
`images/<pasta>/<filename>`. O novo detector nao le ZIP diretamente, nao usa
`PCB_USED` e nao inclui a pasta `rotation`.

```bash
./detector_cpu prepare ../../PCB_DATASET splits
```

Os manifests `train.tsv`, `val.tsv` e `test.tsv` contem caminhos relativos de
imagem, XML e identificador da placa-base, separados por tabulacao. O identificador
e o trecho do nome anterior ao primeiro `_`, como `01` em `01_short_01.jpg`.
Essa convencao deve ser adaptada para outro dataset. Imagens da mesma placa-base
ficam no mesmo conjunto; a divisao usa semente 42, aproximadamente 70/15/15 por
grupo, com ao menos um grupo em validacao e teste. Nao ha estratificacao por classe.
No dataset local de dez placas-base, o arredondamento produz seis/dois/dois grupos.

Cada `<object>` fornece seu proprio `<name>` e `<bndbox>`, permitindo classes
diferentes na mesma imagem. Nomes de classe sao comparados sem diferenciar
maiusculas/minusculas. O parser suporta o XML VOC simples deste dataset, nao e
um parser XML geral. Coordenadas VOC sao interpretadas como 1-based inclusivas
e convertidas para 0-based com limite final exclusivo; o CSV usa esta ultima convencao.

Tiles preservam a resolucao original, recebem padding zero nas bordas e nunca
sao escolhidos usando caixas durante a inferencia. No treino, mantem-se todos os
tiles positivos e amostra-se ate um negativo por positivo, ao menos um quando
disponivel. Caixas que cruzam bordas sao recortadas para a parte visivel. Flip
horizontal/vertical transforma conjuntamente pixels e caixas.

## Treinar, detectar e avaliar

Execute os comandos dentro de `cnn_detector`. Os exemplos assumem que
`PCB_DATASET` está ao lado da pasta do repositório. Ajuste
`../../PCB_DATASET` se o dataset estiver em outro local.

```bash
./detector_cpu prepare ../../PCB_DATASET splits

# Referência com CUDA manual e escore por IoU
./detector_cuda train ../../PCB_DATASET splits runs/quality_iou_manual \
  5 256 32 64 0.001 --quality-score --cache-images

# Experimento com cuDNN e a escala P2
./detector_cudnn train ../../PCB_DATASET splits runs/quality_iou_p2 \
  5 256 32 64 0.001 --backend=cudnn --quality-score --cache-images --p2
```

O comando recebe `train ROOT SPLITS OUT [epochs] [tile] [batch] [overlap] [lr] [resume.bin]`.
Os três primeiros argumentos indicam o dataset, a pasta dos manifests e a pasta
de saída. Use uma pasta de saída nova para cada execução. Os números são
posicionais. Para mudar só o batch, informe também os argumentos anteriores,
por exemplo `30 256 16` após a pasta de saída.

| Parâmetro | Padrão | Como ajustar |
| --- | --- | --- |
| `epochs` | `30` | Número de épocas, no mínimo 1. Ao retomar, indica épocas adicionais. |
| `tile` | `256` | Lado do recorte em pixels, múltiplo de 32 entre 32 e 4096. Aumente para dar mais contexto, com maior custo de memória. |
| `batch` | `4` | Máximo de tiles da mesma imagem por atualização, de 1 a 128. Reduza se faltar memória na GPU. |
| `overlap` | `64` | Sobreposição em pixels, de 0 até `tile - 1`. Maior sobreposição ajuda nas bordas, mas gera mais tiles. |
| `lr` | `0.001` | Taxa de aprendizado do Adam. Informe um número positivo e finito. |
| `resume.bin` | Omitido | Caminho do checkpoint para retomar pesos e estado do Adam. Mantenha `tile` e `overlap` do checkpoint. |

As opções abaixo podem ser colocadas depois dos três argumentos obrigatórios.

| Opção | Efeito |
| --- | --- |
| `--backend=manual\|cudnn` | Seleciona o backend. O padrão é `manual`, inclusive no binário `detector_cudnn`. Para cuDNN, use o executável `detector_cudnn` e passe `--backend=cudnn` ao comando `train` ou `evaluate`. |
| `--cache-images` | Mantém imagens decodificadas de treino e validação na RAM. A primeira época preenche o cache. O treino continua selecionando e espelhando os tiles a cada época. |
| `--profile` | Registra tempos por etapa e custo de alocação e liberação de buffers. Compare o tempo a partir da segunda época. |
| `--quality-score` | Treina o escore da classe correta com a IoU da caixa prevista. Sem a opção, o alvo é binário. |
| `--p2` | Adiciona a escala de stride 4 para defeitos pequenos. Inicie um treino novo ou retome um checkpoint que já tenha P2. |

Para isolar o efeito de P2, repita o comando cuDNN **sem `--p2`**, em outra pasta
de saída. Mantenha o backend, as demais opções e os parâmetros iguais e compare
os dois arquivos `last.bin` na mesma época.

```bash
# Retomar o experimento com P2 por mais cinco épocas
./detector_cudnn train ../../PCB_DATASET splits runs/quality_iou_p2_cont \
  5 256 32 64 0.001 runs/quality_iou_p2/last.bin \
  --backend=cudnn --quality-score --cache-images --p2

# Diagnóstico no conjunto de validação
./detector_cudnn evaluate runs/quality_iou_p2/last.bin \
  ../../PCB_DATASET splits/val.tsv --backend=cudnn --proposal-recall

# Avaliação final no conjunto de teste reservado
./detector_cudnn evaluate runs/quality_iou_p2/best.bin \
  ../../PCB_DATASET splits/test.tsv --backend=cudnn

# Inferência e comparação visual com o XML da mesma placa
imagem="../../PCB_DATASET/images/Missing_hole/01_missing_hole_01.jpg"
anotacao="../../PCB_DATASET/Annotations/Missing_hole/01_missing_hole_01.xml"
./detector_cuda detect runs/quality_iou_p2/best.bin "$imagem" deteccoes.csv 0.10
python3 visualizar.py "$imagem" deteccoes.csv comparacao.png --ground-truth "$anotacao"
```

`evaluate --proposal-recall` mostra a cobertura sem classe com IoU ≥ 0,50 antes
e depois de cada filtro. O diagnóstico pode levar mais tempo que a avaliação
padrão, pois também executa o NMS sem os limites de saída. A inferência carrega
a arquitetura do checkpoint automaticamente. O último argumento de `detect`
é o limiar de confiança, entre 0 e 1, com padrão `0.25`.

O treino informa separadamente o tempo de treino e de validacao de cada epoca.
A validacao processa ate oito tiles por lote, conforme o tamanho do tile.
O treino salva `last.bin`, `best.bin`
(melhor AP50 da execucao) e `history.csv`. A retomada preserva pesos, momentos
Adam e contador de passos, mas reinicia o gerador de aumento e a contagem de
epocas do historico; nao e uma continuacao bit a bit. Use o mesmo tile/overlap.

NMS por classe usa IoU 0.5, primeiro por tile e depois na imagem completa, com
limite de 300 caixas. As coordenadas voltam ao sistema da imagem original.
Um defeito cortado em varios tiles pode produzir caixas parciais que o NMS nao
une; sobreposicao, tamanho do tile e limiar precisam ser avaliados no dataset real.

AP e calculada por classe com interpolacao em 101 pontos, em IoUs 0.50 a 0.95
(passo 0.05). Classes sem anotacoes no conjunto sao omitidas da media.
A avaliacao usa confianca minima 0.001 e maximo de 300 deteccoes por imagem.
Precisao e revocacao impressas correspondem a esse limiar baixo; nao ao limiar
0.25 do comando `detect`. Nao ha filtros de area ou objetos crowd; estas metricas
nao sao uma implementacao completa da API COCO.

Esta versao precisa de treino e avaliacao em placas reais antes de qualquer
afirmacao de acuracia. Os testes sinteticos e a compilacao CUDA nao substituem
a execucao dos testes CUDA com um driver funcional.
