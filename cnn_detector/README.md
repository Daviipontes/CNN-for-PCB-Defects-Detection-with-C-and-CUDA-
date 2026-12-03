# Detector CNN + MLP em C++/CUDA

## Objetivo

Localizar e classificar **vários defeitos por imagem** de placa de circuito impresso (PCB_DATASET:
`Missing_hole`, `Mouse_bite`, `Open_circuit`, `Short`, `Spur`, `Spurious_copper`), devolvendo para
cada defeito uma caixa, uma classe e uma confiança.

Restrições do projeto:

- **Sem placa de referência.** Ao contrário da baseline em [`../mlp_cuda`](../README.md#baseline-mlp-mlp_cuda),
  a rede olha só a foto da placa, sem comparar com a versão sem defeito.
- **Sem recortes guiados por anotação na inferência.** A imagem inteira é varrida em tiles.
- **Tudo escrito do zero.** Convolução, retropropagação, Adam, perdas, NMS e métricas são C++ e
  kernels CUDA próprios. PyTorch e cuBLAS não são usados; o cuDNN é opcional, só para as
  convoluções.

## Metodologia

### Dados e divisão

O detector lê a pasta **extraída** do PCB_DATASET (`Annotations/<classe>/*.xml` e
`images/<classe>/*.jpg`). Não usa `PCB_USED` nem `rotation/`.

- **Divisão por placa-base.** O nome `01_short_01.jpg` pertence à placa-base `01`. Fotos da mesma
  placa compartilham o layout, então ficam sempre no mesmo conjunto; dividir por imagem vazaria o
  fundo entre treino e teste. A proporção é ~70/15/15 por grupo: as 10 placas-base ficam em 6/2/2.

  | Conjunto | Placas-base | Imagens |
  | --- | --- | --- |
  | treino | 05, 06, 07, 08, 11, 12 | 361 |
  | validação | 01, 10 | 152 |
  | teste | 04, 09 | 180 |

- **Anotações.** Cada `<object>` tem classe própria, então uma imagem pode ter classes diferentes.
  As coordenadas VOC (1-based, inclusivas) viram 0-based com fim exclusivo, a mesma convenção do
  CSV de saída.

### Amostragem dos tiles de treino

As fotos têm de ~2200 a ~3000 px de lado e o maior lado dos defeitos vai de 26 a 284 px (mediana
79 px), então a rede trabalha em tiles na resolução original (256×256 por padrão), sem
redimensionar: reduzir a foto inteira apagaria os defeitos pequenos.

- **Recortes com defeito.** A cada época, cada defeito ganha um recorte em posição sorteada que o
  contém inteiro (duas passadas; um defeito que já caiu inteiro em outro recorte da mesma passada
  não gera um novo).
- **Recortes de fundo.** Para cada recorte com defeito entram `--negatives` (padrão 3) recortes que
  não tocam nenhuma caixa. Com **mineração de negativos difíceis**, sorteia-se o dobro de
  candidatos, entra a metade em que o modelo dá o maior escore e o resto é completado ao acaso.
- **Caixas cortadas.** Uma caixa que cruza a borda do tile é recortada à parte visível; se sobrar
  menos de 50% da área, vira **região ignorada** (nem alvo, nem fundo).
- **Aumento.** Flip horizontal, flip vertical e transposição (p = 0,5 cada) geram as 8 orientações
  múltiplas de 90°, aplicadas a pixels e caixas. Contraste (0,75–1,25) e brilho (−0,1–0,1) alteram
  só os pixels da placa; o padding continua zero, como na inferência.

### Atribuição de alvos

Estática, baseada nas anotações (sem TAL):

1. Cada objeto reserva um ponto exclusivo em alguma escala. Objetos menores escolhem primeiro, pois
   têm menos posições adequadas. O custo combina distância ao centro e erro de escala; a escala
   ideal é a que deixa o objeto com lado de 4 strides.
2. Como na amostragem de centro do FCOS, os pontos livres da vizinhança 3×3 desse ponto também
   viram positivos (até 9 positivos por objeto).
3. Regiões ignoradas escolhem por último e seus pontos ficam sem perda.

### Perdas e otimização

- **Classificação:** focal BCE sigmoide (α = 0,25, γ = 2), com o fundo como seis alvos zero. Não há
  saída de objectness; a confiança é o maior sigmoide de classe. Com `--quality-score`, o alvo da
  classe correta passa a ser a IoU da caixa prevista (Quality Focal Loss), então o escore também
  mede a qualidade da localização.
- **Regressão:** `2 × (1 − GIoU)`, só nos pontos positivos. A derivada da GIoU sai por números
  duais, sem gradiente escrito à mão.
- **Normalização:** `max(pontos_positivos, tamanho_do_lote)`.
- **Otimização:** Adam com clipping da norma global em 10. A taxa sobe de 10% a 100% na primeira
  época e cai em cosseno até 5% na última. O viés de classe começa com prior de 1% e as caixas
  iniciais têm lado de 4 strides.

### Inferência e avaliação

- **Grade de tiles.** A imagem é varrida numa grade fixa com sobreposição `overlap` (o último tile
  encosta na borda). Tile e overlap ficam gravados no checkpoint.
- **Pós-processamento.** Filtro de confiança, NMS por classe com IoU 0,5 em cada tile e depois na
  imagem inteira, no máximo 300 caixas. As coordenadas voltam ao sistema da imagem original.
- **Métricas.** AP por classe com interpolação em 101 pontos (estilo COCO), AP50 e mAP50:95 (IoU de
  0,50 a 0,95, passo 0,05). A avaliação usa confiança mínima 0,001 e até 300 detecções por imagem;
  por isso a precisão reportada é baixa por construção e a métrica principal é o AP. Também mede a
  revocação de localização sem classe e o acerto de classe entre as caixas localizadas, para
  separar erro de caixa de erro de classificação. Não é a API COCO completa (sem filtro de área nem
  objetos crowd).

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

- **Backbone.** Canais `1 → 8 → 12 → 16 → 24 → 32`, cada convolução com stride 2. Depois das
  convoluções de stride 8, 16 e 32 há um bloco residual `relu(x + conv3x3(relu(conv3x3(x))))`. A
  segunda convolução do bloco começa com pesos zero, então a rede inicial é idêntica à versão sem
  blocos, o que estabiliza o treino sem BatchNorm. Os blocos ampliam o campo receptivo teórico de
  15, 31 e 63 px para 47, 127 e 287 px.
- **FPN.** Projeta as três últimas escalas para 16 canais e soma o contexto das escalas grossas aos
  detalhes das finas. Com `--p2`, também combina o backbone em stride 4 com o contexto de P3.
- **Cabeças.** Cada escala tem duas MLPs (classe e caixa), com ReLU na camada oculta e saída
  linear, implementadas como convoluções 1×1: os pesos são compartilhados entre as posições da
  escala. Um tile 256×256 gera 1.344 previsões sem P2 (5.440 com P2).
- **Caixas.** O ponto de referência é o centro da célula:

  ```text
  cx = ponto_x + stride * tx        w = stride * (softplus(tw) + 0.0001)
  cy = ponto_y + stride * ty        h = stride * (softplus(th) + 0.0001)
  ```

  Os offsets podem ser negativos e o ponto não precisa estar dentro da caixa, o que permite que
  objetos de centros próximos usem pontos diferentes.
- **Tamanho.** O modelo inteiro tem ~57 mil parâmetros (checkpoint de ~670 KB, com o estado do Adam).
- **Checkpoints.** O cabeçalho registra a arquitetura: versão 1 (base), 2 (P2), 3 (blocos
  residuais) e 4 (residuais e P2). Treinos novos usam blocos residuais; as versões 1 e 2 continuam
  funcionando em `detect`, `evaluate` e na retomada.

### Implementação

No CUDA, a memória é unificada. Convoluções, operações da FPN, retropropagação e Adam rodam na
GPU; leitura, atribuição de alvos, perdas, clipping e pós-processamento rodam na CPU, com
sincronizações explícitas. Os gradientes de pesos e vieses usam um bloco por parâmetro com redução
em memória compartilhada, sem atômicas. O mesmo `backend.cu` compila com `g++` como backend CPU
(os kernels em laço), usado para verificar a lógica sem GPU.

| Arquivo | Responsabilidade |
| --- | --- |
| `main.cpp` | Comandos `prepare`, `train`, `detect` e `evaluate` |
| `training.cpp` | Recortes aleatórios, mineração de fundo, aumento, ciclo de treino e checkpoints |
| `data.cpp` | XML, imagens, manifests, tiles e inferência |
| `model.cpp` | Backbone, FPN, MLPs, fita de autodiferenciação e checkpoints |
| `loss.cpp` | Atribuição de alvos, focal BCE, GIoU, decodificação e NMS |
| `metrics.cpp` | Correspondência um-para-um e AP por classe |
| `backend.cu` | Convolução e gradientes, ReLU, soma, upsampling e Adam; caminho cuDNN opcional |
| `tests.cpp` | Referências numéricas, gradientes e aprendizado de dois objetos |
| `test_cli.py` | Integração dos comandos com PNG/XML sintéticos |
| `visualizar.py` | Desenha as detecções e, opcionalmente, a anotação lado a lado |

## Resultados

Os números abaixo vêm de `runs/*/history.csv`, `runs/*.log` e de `evaluate` no **teste
reservado** (placas 04 e 09: 180 imagens, 663 defeitos), rodado só depois do treino.

### Experimentos

| Treino | Amostragem | Overlap | Épocas | Tempo por época (treino + validação) |
| --- | --- | --- | --- | --- |
| `runs/quality_iou` | versão anterior, sem recortes centrados nos defeitos e sem mineração de fundo | 64 | 33 de 50 (interrompido) | ~40 s + ~43 s |
| `runs/crops_hardneg` | recortes aleatórios com defeito inteiro + mineração de negativos difíceis | 128 | 50, validando a cada 5 | ~86 s + ~95 s |

Os dois usam tile 256, blocos residuais, sem P2, Quality Focal Loss (`--quality-score`) e Adam
com taxa base 0,001. O comando do `crops_hardneg` está em [Treinar](#2-treinar).

### Validação durante o treino (`crops_hardneg`)

| Época | 5 | 10 | 15 | 20 | 25 | 30 | **35** | 40 | 45 | 50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AP50 | 0,088 | 0,163 | 0,207 | 0,236 | 0,273 | 0,289 | **0,333** | 0,304 | 0,296 | 0,277 |
| mAP50:95 | 0,028 | 0,062 | 0,085 | 0,094 | 0,112 | 0,129 | **0,149** | 0,141 | 0,132 | 0,128 |

A perda de treino cai de 1,61 para 0,72 (classificação 0,43 → 0,22; localização 1,18 → 0,50). O
`best.bin` é o da época 35. No `quality_iou`, o melhor AP50 de validação foi 0,200 (época 24).

### Teste reservado

| Checkpoint | AP50 | mAP50:95 | Revocação | Revocação de localização (sem classe) | Acerto de classe entre localizadas |
| --- | --- | --- | --- | --- | --- |
| `quality_iou/best.bin` (época 24) | 0,344 | 0,136 | 78,0% | 85,7% | 71,3% |
| **`crops_hardneg/best.bin` (época 35)** | **0,662** | **0,292** | **91,1%** | **95,5%** | **87,7%** |
| `crops_hardneg/last.bin` (época 50) | 0,750 | 0,326 | 93,8% | 96,4% | 92,0% |

O modelo final é o `crops_hardneg/best.bin`, escolhido pela validação. O `last.bin` foi melhor no
teste, mas trocar de checkpoint por causa do teste seria usar o teste para seleção; a linha fica
só como referência. A precisão (~1%) não aparece na tabela porque a avaliação aceita até 300
caixas por imagem com confiança 0,001: ela mede o ranking (AP), não o limiar de uso.

### Exemplos

Gerados com `crops_hardneg/best.bin`, limiar 0,5 e `visualizar.py` (anotação à esquerda,
previsões à direita).

**Teste, placa 04:** os 3 furos ausentes encontrados, sem falso positivo.

![04_missing_hole_01](resultados/04_missing_hole_01.jpg)

**Teste, placa 09:** 2 dos 5 curtos encontrados; 3 caixas erradas (uma delas como `Mouse_bite`).

![09_short_01](resultados/09_short_01.jpg)

**Validação, placa 01:** os 3 furos encontrados, mas com 17 falsos `Short` nas trilhas.

![01_missing_hole_01](resultados/01_missing_hole_01.jpg)

### Análise

- **Localizar funciona melhor que classificar.** No teste, 95,5% dos defeitos têm alguma caixa com
  IoU ≥ 0,5; o que falta para o AP vem sobretudo de classe trocada e de falsos positivos com
  escore alto.
- **A amostragem fez a maior diferença.** Recortes centrados nos defeitos com mineração de fundo
  quase dobraram o AP50 de teste (0,344 → 0,662) e subiram o acerto de classe de 71% para 88%. Não
  é uma ablação isolada: o `quality_iou` também tinha overlap menor (64, que deixa 88,4% dos
  defeitos inteiros em algum tile, contra 98,8% com 128) e parou na época 33.
- **Validação e teste divergem.** Com só duas placas-base em cada conjunto, o resultado depende de
  quais placas caem em cada lado: a placa 01 da validação gera muitos falsos `Short`, e o AP50 de
  validação (0,33) fica bem abaixo do de teste (0,66). O número do teste deve ser lido com essa
  variância em mente.
- **Limiar.** Para uso, 0,5 funcionou melhor que o padrão 0,25 do `detect` nas placas de teste:
  com 0,25 a placa 01 chega ao teto de 300 caixas.

## Como executar

### Compilação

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
make -j4 detector_cpu detector_cuda    # ARCH=sm_75 para escolher a GPU (make clean ao trocar)
make -j4 detector_cudnn                # opcional
```

| Binário | Backend |
| --- | --- |
| `detector_cpu` | Os mesmos kernels em laço na CPU. Serve para verificação; é lento para treinar. |
| `detector_cuda` | Kernels CUDA próprios com memória unificada |
| `detector_cudnn` | Igual ao `detector_cuda`; com `--backend=cudnn`, as convoluções usam o cuDNN |

A configuração de referência usa CUDA Toolkit 12.x e cuDNN 9 para CUDA 12. O Toolkit precisa
suportar a GPU (Blackwell exige Toolkit 12.8+ e driver 570.26+); veja a
[matriz de compatibilidade do cuDNN](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.28.1/reference/support-matrix.html)
e confira o ambiente com `nvcc --version` e `nvidia-smi`.

### 1. Preparar a divisão

```bash
./detector_cpu prepare ../../PCB_DATASET splits      # [seed=42]
```

Gera `splits/train.tsv`, `val.tsv` e `test.tsv` (imagem, XML e placa-base por linha, caminhos
relativos à raiz do dataset).

### 2. Treinar

```bash
# configuração do melhor resultado (runs/crops_hardneg)
./detector_cuda train ../../PCB_DATASET splits runs/crops_hardneg \
  50 256 32 128 0.001 --quality-score --cache-images --val-every=5 | tee runs/crops_hardneg.log
```

Assinatura: `train ROOT SPLITS OUT [epochs] [tile] [batch] [overlap] [lr] [resume.bin] [opções]`.
Os números são posicionais; para mudar só o batch, informe também os anteriores (`50 256 16`).
`OUT` precisa ser uma pasta nova. O treino recusa manifests com a mesma placa-base em treino e
validação.

| Parâmetro | Padrão | Efeito |
| --- | --- | --- |
| `epochs` | `50` | Épocas. Ao retomar, conta épocas adicionais. |
| `tile` | `256` | Múltiplo de 32 entre 32 e 4096. Mais contexto, mais memória. |
| `batch` | `4` | 1 a 128 tiles por atualização. Reduza se faltar memória. |
| `overlap` | `64` | Sobreposição da grade na validação e na inferência. Com tile 256, `128` deixa 98,8% dos defeitos inteiros em algum tile, contra 88,4% com `64`. |
| `lr` | `0.001` | Taxa base do Adam |
| `resume.bin` | — | Checkpoint para retomar. Exige o mesmo `tile` e `overlap`. |

| Opção | Efeito |
| --- | --- |
| `--quality-score` | Alvo da classe correta = IoU da caixa (Quality Focal Loss) |
| `--cache-images` | Mantém as imagens decodificadas na RAM depois da primeira época |
| `--val-every=N` | Valida a cada `N` épocas e sempre na última (padrão 1) |
| `--negatives=N` | Recortes de fundo por recorte com defeito, de 0 a 16 (padrão 3) |
| `--no-hard-negatives` | Sorteia todo o fundo ao acaso, sem mineração |
| `--p2` | Adiciona a escala de stride 4. No PCB_DATASET não ajuda: o menor defeito tem 26 px e nenhum é atribuído a ela. |
| `--backend=manual\|cudnn` | Backend das convoluções (padrão `manual`) |
| `--profile` | Tempo por etapa e custo de alocação dos buffers |

Saídas em `OUT`: `last.bin` (última época), `best.bin` (maior AP50 de validação) e
`history.csv` (perdas e AP de validação por época). O terminal mostra a perda e a taxa (`lr=`) a
cada 10 imagens e os tempos de treino e validação de cada época.

**Retomada.** Passe o checkpoint como sexto posicional, com o mesmo tile e overlap:

```bash
./detector_cuda train ../../PCB_DATASET splits runs/crops_hardneg_cont \
  10 256 32 128 0.001 runs/crops_hardneg/last.bin --quality-score --cache-images
```

Pesos, momentos do Adam e contador de passos são preservados; o agendamento da taxa e o gerador do
aumento recomeçam.

### 3. Avaliar

```bash
# avaliação final, no teste reservado
./detector_cuda evaluate runs/crops_hardneg/best.bin ../../PCB_DATASET splits/test.tsv

# quantos defeitos sobrevivem a cada filtro (confiança, NMS por tile, NMS por imagem)
./detector_cuda evaluate runs/crops_hardneg/best.bin ../../PCB_DATASET splits/val.tsv --proposal-recall
```

`evaluate MODEL ROOT MANIFEST [--backend=manual|cudnn] [--proposal-recall]` imprime AP50,
mAP50:95, precisão, revocação, revocação de localização sem classe e acerto de classe entre as
caixas localizadas.

### 4. Detectar e visualizar

```bash
imagem=../../PCB_DATASET/images/Missing_hole/01_missing_hole_01.jpg
anotacao=../../PCB_DATASET/Annotations/Missing_hole/01_missing_hole_01.xml

./detector_cuda detect runs/crops_hardneg/best.bin "$imagem" deteccoes.csv 0.5
python3 visualizar.py "$imagem" deteccoes.csv comparacao.png --ground-truth "$anotacao"
```

- `detect MODEL IMAGE CSV [confidence=0.25]` grava `classe,confianca,xmin,ymin,xmax,ymax` em pixels
  da imagem original. Arquitetura, tile e overlap vêm do checkpoint. Com o `crops_hardneg`, 0,5
  funcionou melhor que o padrão 0,25 (ver [Análise](#análise)).
- `visualizar.py IMAGEM CSV SAIDA [--ground-truth XML]` desenha as caixas com uma cor por classe e
  a confiança em %. Com `--ground-truth`, salva um painel lado a lado: anotação à esquerda,
  previsões à direita. Sem a opção, desenha só as previsões.
- Para acompanhar o treino, `history.csv` pode ser aberto em qualquer planilha; o log
  (`runs/*.log`) tem a perda a cada 10 imagens e o AP de cada validação.

### Testes

```bash
make test                       # test_cpu + test_cli.py, sem GPU
make test_cuda && ./test_cuda   # mesmos testes numéricos na GPU
```

`tests.cpp` compara a convolução com uma referência em double, confere derivadas por diferenças
finitas, acúmulo de gradientes na FPN, focal BCE, GIoU, atribuição 3×3, regiões ignoradas,
coerência pixels × caixas nas 8 orientações, recortes de treino, agendamento da taxa, blocos
residuais como identidade, checkpoints antigos e AP/NMS. O teste de aprendizado exige detectar os
dois objetos de uma amostra sintética com classe certa e IoU > 0,5 (verifica a implementação, não a
generalização). `test_cli.py` roda `prepare`, `train`, retomada, `detect` e `evaluate` com PNG/XML
sintéticos e confere que o treino recusa pasta reutilizada, vazamento entre conjuntos e checkpoint
corrompido.

## Limitações

- O dataset é pequeno (6 placas-base de treino, 2 de validação e 2 de teste) e o modelo, com ~57
  mil parâmetros, é muito menor que detectores usuais; os números medem esta implementação, não o
  limite do método, e variam bastante com as placas escolhidas para cada conjunto.
- Falsos positivos em trilhas (`Short`) e confusão entre classes parecidas são os erros mais
  comuns.
- Um defeito cortado por vários tiles pode gerar caixas parciais que o NMS não une.
- A atribuição não garante separar duas caixas quase idênticas da mesma classe, e o NMS pode
  suprimir uma delas.
- O backend CPU executa os kernels em sequência: verifica a lógica, não a concorrência CUDA.
