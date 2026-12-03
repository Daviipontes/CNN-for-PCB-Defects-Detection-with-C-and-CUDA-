# Detector CNN + MLP em C++/CUDA

Detecta vários defeitos por imagem no PCB_DATASET, sem placa de referência e sem recortes guiados
por anotação na inferência. A imagem é dividida em tiles; uma CNN com FPN gera mapas em três
escalas, e duas MLPs por escala preveem classe e caixa em cada posição. Treino e inferência usam
kernels CUDA próprios; o cuDNN é opcional para as convoluções. PyTorch e cuBLAS não são usados.

## Compilação

| Alvo | Requisitos |
| --- | --- |
| Todos | GNU Make e g++ com C++17 |
| `detector_cuda`, `test_cuda` | CUDA Toolkit (`nvcc`) e GPU NVIDIA com driver funcional |
| `detector_cudnn` | Os mesmos, mais o cuDNN 9 para CUDA 12 com headers (`libcudnn9-dev-cuda-12`) |
| `make test` | Python 3 |
| `visualizar.py` | Python 3 e Pillow |

O build usa o `stb_image` de `../mlp_cuda/third_party` e compila `../mlp_cuda/dataset/imagem.cpp`:
clone o repositório inteiro.

```bash
cd cnn_detector
make -j4 detector_cpu detector_cuda
make -j4 detector_cudnn                # opcional
```

| Binário | Backend |
| --- | --- |
| `detector_cpu` | Os mesmos kernels executados em laço na CPU. Serve para verificação; é lento para treinar. |
| `detector_cuda` | Kernels CUDA próprios com memória unificada |
| `detector_cudnn` | Igual ao `detector_cuda`; com `--backend=cudnn`, convoluções e gradientes usam o cuDNN |

Para escolher a arquitetura da GPU, passe `ARCH=sm_86` (compute capability 8.6, por exemplo) e
rode `make clean` antes de recompilar com outro valor.

A configuração de referência usa CUDA Toolkit 12.0 (`nvcc` 12.0.140) e cuDNN 9.28.1.4 para
CUDA 12. O Toolkit também precisa suportar a GPU: com cuDNN 9.28.1 em uma GPU Blackwell, a NVIDIA
exige Toolkit 12.8 ou superior e, no Linux, driver 570.26 ou superior. Consulte a
[matriz de compatibilidade do cuDNN 9.28.1](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.28.1/reference/support-matrix.html)
e confira o ambiente com `nvcc --version` e `nvidia-smi`. No Ubuntu com o
[repositório da NVIDIA](https://docs.nvidia.com/deeplearning/cudnn/installation/latest/linux.html),
o pacote `cudnn9-cuda-12` instala o cuDNN.

## Dataset

Use a pasta **extraída**, com `Annotations/<classe>/*.xml` e `images/<classe>/<filename>`.
O detector não lê ZIP e não usa `PCB_USED` nem `rotation/`.

```bash
./detector_cpu prepare ../../PCB_DATASET splits      # [seed=42]
```

O comando gera `train.tsv`, `val.tsv` e `test.tsv`, com imagem, XML e placa-base separados por
tabulação e caminhos relativos à raiz do dataset.

- **Divisão por placa-base.** A placa-base é o prefixo do nome antes do primeiro `_` (`01` em
  `01_short_01.jpg`). Fotos da mesma placa compartilham o layout e ficam sempre no mesmo conjunto.
  A proporção é de aproximadamente 70/15/15 por grupo, com ao menos um grupo em validação e teste
  e sem estratificação por classe. As dez placas-base do PCB_DATASET ficam em 6/2/2. Adapte a
  convenção para outro dataset.
- **Anotações.** Cada `<object>` tem `<name>` e `<bndbox>` próprios, então uma imagem pode ter
  classes diferentes. Nomes de classe não diferenciam maiúsculas. O parser cobre o VOC simples
  deste dataset, não XML genérico.
- **Coordenadas.** As coordenadas VOC (1-based, inclusivas) viram 0-based com limite final
  exclusivo, a mesma convenção do CSV de saída.

## Treino

```bash
./detector_cuda train ../../PCB_DATASET splits runs/quality_iou \
  50 256 32 64 0.001 --quality-score --cache-images

./detector_cudnn train ../../PCB_DATASET splits runs/quality_iou_p2 \
  50 256 32 64 0.001 --backend=cudnn --quality-score --cache-images --p2
```

Assinatura: `train ROOT SPLITS OUT [epochs] [tile] [batch] [overlap] [lr] [resume.bin] [opções]`.
Os números são posicionais; para mudar só o batch, informe também os anteriores (`50 256 16`).
`OUT` precisa ser uma pasta nova. O treino recusa manifests com a mesma placa-base em treino e
validação.

| Parâmetro | Padrão | Faixa e efeito |
| --- | --- | --- |
| `epochs` | `50` | ≥ 1. Ao retomar, conta épocas adicionais. |
| `tile` | `256` | Múltiplo de 32 entre 32 e 4096. Mais contexto, mais memória. |
| `batch` | `4` | 1 a 128 tiles da mesma imagem por atualização. Reduza se faltar memória. |
| `overlap` | `64` | 0 a `tile - 1` px. Ajuda nas bordas dos tiles, mas gera mais tiles. |
| `lr` | `0.001` | Taxa base do Adam. Sobe de 10% a 100% na primeira época e cai em cosseno até 5% na última. |
| `resume.bin` | — | Checkpoint para retomar. Exige o mesmo `tile` e `overlap`. |

| Opção | Efeito |
| --- | --- |
| `--backend=manual\|cudnn` | Backend das convoluções. O padrão é `manual`, inclusive no `detector_cudnn`. |
| `--cache-images` | Mantém as imagens decodificadas de treino e validação na RAM. A primeira época preenche o cache; tiles e aumento continuam sorteados a cada época. |
| `--profile` | Tempo por etapa e custo de alocação e liberação de buffers. Compare a partir da segunda época. |
| `--quality-score` | O alvo da classe correta passa a ser a IoU da caixa prevista (Quality Focal Loss). Sem a opção, o alvo é binário. |
| `--p2` | Adiciona a escala de stride 4 para defeitos pequenos. Exige treino novo ou checkpoint com P2. |

Saídas em `OUT`:

- `last.bin`: estado da última época.
- `best.bin`: maior AP50 de validação.
- `history.csv`: perdas e AP de validação por época.

O progresso mostra a taxa efetiva (`lr=`) e os tempos de treino e de validação de cada época.
Para medir o efeito de P2, repita o treino sem `--p2` em outra pasta, com os demais parâmetros
iguais, e avalie os dois `last.bin`.

**Retomada.**

```bash
./detector_cudnn train ../../PCB_DATASET splits runs/quality_iou_p2_cont \
  5 256 32 64 0.001 runs/quality_iou_p2/last.bin \
  --backend=cudnn --quality-score --cache-images --p2
```

A retomada preserva pesos, momentos do Adam e contador de passos. O gerador do aumento, a contagem
de épocas do histórico e o agendamento da taxa recomeçam, então não é uma continuação bit a bit.

**Amostragem e aumento.** Os tiles mantêm a resolução original e recebem padding zero nas bordas.
Por imagem, entram todos os tiles com defeito e até um tile só de fundo por tile positivo (ao menos
um, se houver), sorteados de novo a cada época. Caixas que cruzam a borda são recortadas à parte
visível. Flip horizontal, flip vertical e transposição (probabilidade 0,5 cada) geram as 8
orientações múltiplas de 90° e se aplicam a pixels e caixas. Contraste (0,75 a 1,25, em torno do
cinza médio) e brilho (−0,1 a 0,1) alteram só os pixels da placa; o padding continua zero, como
na inferência.

## Avaliação e inferência

```bash
# Cobertura dos candidatos por etapa, na validação
./detector_cudnn evaluate runs/quality_iou_p2/last.bin ../../PCB_DATASET splits/val.tsv \
  --backend=cudnn --proposal-recall

# Avaliação final, no teste reservado
./detector_cudnn evaluate runs/quality_iou_p2/best.bin ../../PCB_DATASET splits/test.tsv --backend=cudnn

# Inferência e comparação visual com a anotação
imagem=../../PCB_DATASET/images/Missing_hole/01_missing_hole_01.jpg
anotacao=../../PCB_DATASET/Annotations/Missing_hole/01_missing_hole_01.xml
./detector_cuda detect runs/quality_iou_p2/best.bin "$imagem" deteccoes.csv 0.10
python3 visualizar.py "$imagem" deteccoes.csv comparacao.png --ground-truth "$anotacao"
```

- `detect MODEL IMAGE CSV [confidence=0.25]` grava `classe,confianca,xmin,ymin,xmax,ymax` em
  pixels da imagem original. Arquitetura, tile e overlap vêm do checkpoint. Usa sempre os
  kernels próprios.
- `evaluate MODEL ROOT MANIFEST [--backend=manual|cudnn] [--proposal-recall]` imprime AP50,
  mAP50:95, precisão, revocação, revocação de localização sem classe e acerto de classe entre as
  caixas localizadas.
- `--proposal-recall` conta os defeitos ainda cobertos (IoU ≥ 0,50, sem classe) depois de cada
  filtro: confiança, NMS e limite por tile, NMS e limite por imagem. Roda o NMS sem limite, por
  isso é mais lento.

**Pós-processamento.** NMS por classe com IoU 0,5, primeiro em cada tile e depois na imagem
inteira, com no máximo 300 caixas. As coordenadas voltam ao sistema da imagem original.

**Métricas.** AP por classe com interpolação em 101 pontos e IoU de 0,50 a 0,95 (passo 0,05).
Classes sem anotação no conjunto ficam fora da média. A avaliação usa confiança mínima de 0,001 e
até 300 detecções por imagem, então precisão e revocação refletem esse limiar, não o 0,25 do
`detect`. Não há filtro de área nem objetos crowd: não é a API COCO completa.

## Arquitetura

```mermaid
flowchart TD
    A[Imagem em cinza] --> B[Tiles sobrepostos, pixels divididos por 255]
    B --> C[Backbone: 5 convoluções 3x3 com stride 2 e ReLU; blocos residuais nos strides 8, 16 e 32]
    C --> D[FPN: laterais 1x1, upsampling 2x, soma e refinamento 3x3]
    D --> E[Mapas com strides 8, 16 e 32; P2 opcional em stride 4]
    E --> F[MLP 1x1: 16 → 16 → 6 classes]
    E --> G[MLP 1x1: 16 → 16 → 4 parâmetros de caixa]
    F --> H[Sigmoid e filtro de confiança]
    G --> I[Decodificação de centro e dimensões]
    H --> J[NMS por classe e união dos tiles]
    I --> J
    J --> K[Caixas, classes e escores]
```

**Backbone.** Canais `1 → 8 → 12 → 16 → 24 → 32`. Depois de cada convolução de stride 8, 16 e 32
há um bloco residual `relu(x + conv3x3(relu(conv3x3(x))))`, que mantém resolução e canais. A
segunda convolução do bloco começa com pesos zero, então a rede inicial é idêntica à versão sem
blocos, o que estabiliza o treino sem BatchNorm. Os blocos ampliam o campo receptivo teórico de
15, 31 e 63 px para 47, 127 e 287 px, com cerca de 33 mil parâmetros a mais.

**FPN.** Projeta as três últimas escalas para 16 canais e soma o contexto das escalas grossas aos
detalhes das finas. Com `--p2`, combina o backbone em stride 4 com o contexto de P3.

**Cabeças.** Cada escala tem duas MLPs próprias, com ReLU na camada oculta e saída linear,
implementadas como convoluções 1×1: os pesos são compartilhados entre as posições da escala e o
layout NCHW se mantém.

| Tile | Previsões sem P2 | Previsões com P2 |
| --- | --- | --- |
| 256 × 256 | 1.344 | 5.440 |
| 640 × 640 | 8.400 | 34.000 |

Cada previsão tem seis logits de classe e quatro de caixa. O número de detecções finais depende
dos escores e do NMS.

### Caixas

```text
cx = ponto_x + stride * tx
cy = ponto_y + stride * ty
w  = stride * (softplus(tw) + 0.0001)
h  = stride * (softplus(th) + 0.0001)
```

O ponto de referência é o centro da célula. Os offsets podem ser negativos e o ponto não precisa
estar dentro da caixa, o que permite atribuir objetos de centros próximos a pontos diferentes,
mesmo quando são menores que o stride. A regressão direta substitui as distribuições/DFL do YOLOv8.

### Atribuição dos alvos

Estática, baseada nas anotações, sem TAL:

1. Cada objeto reserva um ponto exclusivo. Objetos menores escolhem primeiro, pois têm menos
   posições adequadas. O custo combina a distância ao centro e o erro de escala; a escala ideal
   tem lado de 4 strides.
2. Como na amostragem de centro do FCOS, os pontos livres da vizinhança 3×3 desse ponto, na mesma
   escala, também viram positivos. Cada objeto tem até nove positivos, e vizinhos que veem o mesmo
   defeito deixam de ser treinados como fundo.

### Perdas e otimização

- **Classificação:** sigmoid focal BCE (α = 0,25, γ = 2), com o fundo como seis alvos zero. Não há
  saída de objectness; a confiança é o maior sigmoid de classe.
- **Regressão:** `2 × (1 − GIoU)`, só nos pontos positivos.
- **Normalização:** `max(pontos_positivos, tamanho_do_lote)`.
- **Otimização:** Adam com clipping da norma global do gradiente em 10. O viés de classe começa
  com prior de 1%, e as caixas iniciais têm lado de 4 strides.

### Checkpoints

O cabeçalho registra a arquitetura: versão 1 (base), 2 (P2), 3 (blocos residuais) e 4 (blocos
residuais e P2). Treinos novos usam blocos residuais. Checkpoints das versões 1 e 2 continuam
funcionando em `detect`, `evaluate` e na retomada.

## Código

| Arquivo | Responsabilidade |
| --- | --- |
| `main.cpp` | Comandos `prepare`, `train`, `detect` e `evaluate` |
| `training.cpp` | Lotes, aumento de dados, ciclo de treino e checkpoints por época |
| `data.cpp` | XML, imagens, manifests, tiles e inferência |
| `model.cpp` | Backbone, FPN, MLPs, fita de autodiferenciação e checkpoints |
| `loss.cpp` | Atribuição de alvos, focal BCE, GIoU, decodificação e NMS |
| `metrics.cpp` | Correspondência um-para-um e AP por classe |
| `backend.cu` | Convolução e gradientes, ReLU, soma, upsampling e Adam; caminho cuDNN opcional |
| `tests.cpp` | Referências numéricas, gradientes e aprendizado de dois objetos |
| `test_cli.py` | Integração dos comandos com PNG/XML sintéticos |
| `visualizar.py` | Desenha as detecções e, opcionalmente, a anotação lado a lado |

No CUDA, a memória é unificada. Convoluções, operações da FPN, retropropagação e Adam rodam na
GPU. Leitura, atribuição de alvos, perdas, clipping e pós-processamento rodam na CPU, com
sincronizações explícitas. Os gradientes de pesos e vieses usam um bloco por parâmetro e redução
em memória compartilhada, sem atômicas.

## Testes

```bash
make test                       # test_cpu + test_cli.py
make test_cuda && ./test_cuda   # mesmos testes numéricos na GPU
```

`tests.cpp` cobre:

- convolução contra uma referência em double e derivadas por diferenças finitas;
- acúmulo de gradientes nos ramos da FPN;
- focal BCE e GIoU, dois alvos sobrepostos, vizinhança 3×3 e tile só de fundo;
- coerência entre pixels e caixas nas 8 orientações, contraste e brilho;
- agendamento da taxa de aprendizado;
- blocos residuais idênticos à rede sem blocos na inicialização;
- checkpoints antigos e persistência de pesos e estado do Adam;
- NMS por classe e AP.

O teste de aprendizado exige detectar os dois objetos de uma amostra sintética com a classe
correta e IoU acima de 0,5. Isso verifica a implementação, não a generalização. `test_cli.py`
executa `prepare`, `train`, retomada, `detect` e `evaluate`. Também confere que o treino recusa
pasta de saída reutilizada e vazamento entre treino e validação, e que o `detect` recusa
checkpoint corrompido.

## Limitações

- Antes de qualquer afirmação de acurácia, é preciso treinar e avaliar em placas reais. Os testes
  sintéticos e a compilação CUDA não substituem os testes CUDA com driver funcional.
- O desempenho na GPU não foi medido, incluindo o custo das sincronizações e alocações por lote.
  Use `--profile`.
- Um defeito cortado por vários tiles pode gerar caixas parciais que o NMS não une. Overlap,
  tamanho do tile e limiar precisam ser ajustados no dataset real.
- A atribuição não garante separar duas caixas quase idênticas da mesma classe, e o NMS pode
  suprimir uma delas.
- O backend CPU executa os kernels em sequência: verifica a lógica, não a concorrência CUDA.
